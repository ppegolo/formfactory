"""Distance restraints: parsing SHELX cards and the residual/Jacobian they contribute."""

import logging
import re
import textwrap

import pytest

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints, parse_simu
from formfactory.refine.engine.refinement.restraints import (
    DistanceRestraint,
    EqualDistanceRestraint,
)
from formfactory.structure.shelx import read_shelx

INS = """TITL restraint-test
CELL 0.71073 6.0 7.0 8.0 90 90 90
LATT -1
SFAC C O
UNIT 2 2
DFIX 1.40 0.01 C1 O1
DANG 2.35 0.02 C1 O2
SADI 0.03 C1 O1 C1 O2
ISOR 0.1 O1
FVAR 1.0
C1    1    0.100000  0.100000  0.100000  11.00000  0.02
O1    2    0.300000  0.100000  0.100000  11.00000  0.02
O2    2    0.100000  0.400000  0.100000  11.00000  0.02
HKLF 4
END
"""


def _structure(tmp_path, text=INS):
    path = tmp_path / "r.ins"
    path.write_text(text)
    return read_shelx(path)


def _with(cards):
    """``INS`` with ``cards`` in place of its ``DFIX``, ``DANG`` and ``SADI`` cards."""
    kept = [line for line in INS.splitlines() if line[:4] not in ("DFIX", "DANG", "SADI")]
    return "\n".join(kept).replace("HKLF", cards + "\nHKLF") + "\n"


def test_parses_distance_cards_and_skips_adp(tmp_path):
    structure = _structure(tmp_path)
    restraints = parse_restraints(structure)
    dfix = [r for r in restraints if isinstance(r, DistanceRestraint)]
    sadi = [r for r in restraints if isinstance(r, EqualDistanceRestraint)]
    assert len(dfix) == 2 and len(sadi) == 1  # DFIX + DANG are pairwise; ISOR skipped here
    assert {r.target for r in dfix} == {1.40, 2.35}
    assert len(sadi[0].pairs) == 2


def test_sadi_cards_of_one_esd_that_share_a_pair_are_one_set(tmp_path):
    """SHELXL 2025/1 lists ``SADI 0.02 C1 N1 N1 S1 S1 C5`` and ``SADI 0.02 O1 C1 C1 N1`` as one set
    of four distances, as two sets when the second has the esd 0.03, and a card that names one
    pair twice as none."""

    def sets(cards):
        return [
            r.pairs
            for r in parse_restraints(_structure(tmp_path, _with(cards)))
            if isinstance(r, EqualDistanceRestraint)
        ]

    assert sets("SADI 0.02 C1 O1 C1 O2\nSADI 0.02 O2 C1 O1 O2") == [[(0, 1), (0, 2), (1, 2)]]
    assert sets("SADI 0.02 C1 O1 C1 O2\nSADI 0.03 O2 C1 O1 O2") == [
        [(0, 1), (0, 2)],
        [(2, 0), (1, 2)],
    ]
    assert sets("SADI 0.02 C1 O1 O1 C1") == []


def test_a_name_that_matches_no_atom_is_refused_and_a_symmetry_equivalent_logged(tmp_path, caplog):
    with pytest.raises(InputError, match=f"^{re.escape('DFIX: no atom named X9')}$"):
        parse_restraints(_structure(tmp_path, INS.replace("HKLF", "DFIX 1.5 0.01 C1 X9\nHKLF")))
    simu = _structure(tmp_path, INS.replace("ISOR 0.1 O1", "SIMU 0.04 C1 O9"))
    with pytest.raises(InputError, match=f"^{re.escape('SIMU: no atom named O9')}$"):
        parse_simu(simu)
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        assert (
            len(
                parse_restraints(
                    _structure(tmp_path, INS.replace("HKLF", "DFIX 1.5 0.01 C1 O1_$1\nHKLF"))
                )
            )
            == 3
        )
    assert [r.getMessage() for r in caplog.records] == [
        "1 atom name(s) in DFIX/DANG/SADI/FLAT cards match no atom: O1_$1; their restraints "
        "are dropped"
    ]


def test_restraints_after_hklf_are_ignored_as_shelxl_ignores_them(tmp_path):
    """SHELXL 2025/1 applies no restraint for a DFIX after HKLF or END."""
    expected = parse_restraints(_structure(tmp_path))
    for card in ("HKLF 4\n", "END\n"):
        text = INS.replace(card, card + "DFIX 1.5 0.01 C1 O2\n")
        assert parse_restraints(_structure(tmp_path, text)) == expected


def test_a_zero_esd_is_raised_to_the_smallest_one_of_shelxl_for_sadi_and_flat(tmp_path):
    """SHELXL lists ``SADI 0`` and ``FLAT 0`` with the esd 0.0001; ``DFIX 0`` keeps its zero."""
    text = INS.replace("SADI 0.03", "SADI 0").replace("DFIX 1.40 0.01", "DFIX 1.40 0")
    text = text.replace("HKLF", "FLAT 0 C1 O1 O2 C1\nHKLF")
    restraints = parse_restraints(_structure(tmp_path, text))
    sigma = {type(r).__name__: [] for r in restraints}
    for r in restraints:
        sigma[type(r).__name__].append(r.sigma)
    assert sigma == {
        "DistanceRestraint": [0.0, 0.02],
        "EqualDistanceRestraint": [1e-4],
        "PlanarityRestraint": [1e-4],
    }


def test_a_free_variable_distance_target_is_refused(tmp_path):
    for card in ("DFIX 21", "DANG -31"):
        text = INS.replace("DFIX 1.40", card)
        with pytest.raises(UnsupportedModel, match=f"^{card}: a free-variable target"):
            parse_restraints(_structure(tmp_path, text))
    text = INS.replace("DFIX 1.40", "DFIX 11.43")
    assert {
        r.target
        for r in parse_restraints(_structure(tmp_path, text))
        if isinstance(r, DistanceRestraint)
    } == {11.43, 2.35}


def test_atom_names_are_matched_ignoring_case_as_shelxl_does(tmp_path, caplog):
    expected = parse_restraints(_structure(tmp_path))
    text = INS.replace("DFIX 1.40 0.01 C1 O1", "DFIX 1.40 0.01 c1 O1").replace(
        "SADI 0.03 C1 O1 C1 O2", "SADI 0.03 c1 o1 C1 o2"
    )
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        restraints = parse_restraints(_structure(tmp_path, text))
    assert restraints == expected
    assert len(restraints) == 3 and not caplog.records
    simu = _structure(tmp_path, INS.replace("ISOR 0.1 O1", "SIMU 0.04 0.08 o1 c1"))
    assert parse_simu(simu) == [(0.04, 0.08, 2.0, [0, 1])]


def test_residue_qualified_cards_apply_within_the_residue(tmp_path):
    ins = textwrap.dedent("""\
        TITL t
        CELL 0.71073 10 10 10 90 90 90
        ZERR 1 0 0 0 0 0 0
        LATT -1
        SFAC C N
        UNIT 4 2
        FVAR 1
        RESI 1 GLY
        N 2 0.1 0.1 0.1 11 0.02
        CA 1 0.2 0.1 0.1 11 0.02
        RESI 2 GLY
        N 2 0.3 0.1 0.1 11 0.02
        CA 1 0.4 0.1 0.1 11 0.02
        HKLF 4
        END
    """)

    def parse(cards):
        (tmp_path / "t.ins").write_text(ins.replace("FVAR", cards + "\nFVAR"))
        return parse_restraints(read_shelx(tmp_path / "t.ins"))

    one = parse("DFIX_2 1.45 0.01 N CA")
    assert [(r.i, r.j, r.target) for r in one] == [(2, 3, 1.45)]
    with pytest.raises(
        InputError,
        match=r"^DANG_2: a residue suffix \(CA_-\) on a card "
        r"qualified by a residue number .* \(C_9 N_10\)$",
    ):
        parse("DANG_2 2.4 0.02 N CA_-")
    both = parse("DFIX_GLY 1.45 0.01 N CA\nSADI_* 0.01 N CA CA N_+")
    dfix = [r for r in both if isinstance(r, DistanceRestraint)]
    sadi = [r for r in both if isinstance(r, EqualDistanceRestraint)]
    assert [(r.i, r.j) for r in dfix] == [(0, 1), (2, 3)]  # never across residues
    # one set over both residues; residue 2 has no N_+
    assert [s.pairs for s in sadi] == [[(0, 1), (1, 2), (2, 3)]]
    with pytest.raises(InputError, match="^DFIX_GLY: no atom named CB$"):
        parse("DFIX_GLY 1.53 0.01 CA CB")


def _two_residues(tmp_path, first, cards):
    """Two GLY residues numbered ``first`` and ``first + 1`` with ``cards``, as read."""
    text = textwrap.dedent(f"""\
        TITL t
        CELL 0.71073 10 10 10 90 90 90
        ZERR 1 0 0 0 0 0 0
        LATT -1
        SFAC C N
        UNIT 4 2
        FVAR 1
        RESI {first} GLY
        N 2 0.1 0.1 0.1 11 0.02
        CA 1 0.2 0.1 0.1 11 0.02
        RESI {first + 1} GLY
        N 2 0.3 0.1 0.1 11 0.02
        CA 1 0.4 0.1 0.1 11 0.02
        HKLF 4
        END
    """)
    (tmp_path / "t.ins").write_text(text.replace("FVAR", cards + "\nFVAR"))
    return read_shelx(tmp_path / "t.ins")


def test_a_link_to_a_residue_below_10_is_made_with_a_warning(tmp_path, caplog):
    """SHELXL 2025/1 makes no restraint of ``DFIX_* CA N_+`` on residues 1 and 2 and makes
    ``CA_11 N_12`` on residues 11 and 12; the engine makes both, as the manual describes."""
    cards = "DFIX_* 2.43 0.02 CA N_+\nDANG_GLY 2.4 0.02 CA_- N"
    made = {}
    for first in (1, 11):
        caplog.clear()
        with caplog.at_level(logging.WARNING, logger="formfactory"):
            made[first] = [
                (r.i, r.j, r.target)
                for r in parse_restraints(_two_residues(tmp_path, first, cards))
            ]
        messages = [r.getMessage() for r in caplog.records if "below 10" in r.getMessage()]
        if first == 1:
            assert messages == [
                f"{card}: SHELXL 2025/1 makes no restraint for a _+/_- reference to a residue "
                f"numbered below 10 ({label}); formfactory makes it, as the SHELXL manual "
                "describes"
                for card, label in (("DFIX_*", "N_2"), ("DANG_GLY", "CA_1"))
            ]
        else:
            assert messages == []
    assert made[1] == made[11] == [(1, 2, 2.43), (1, 2, 2.4)]


def test_a_residue_suffix_on_a_numbered_card_is_refused(tmp_path):
    """SHELXL 2025/1 stops on ``DFIX_11 CA N_+`` and makes nothing of ``DFIX_11 CA_- N``."""
    for card in (
        "DFIX_11 2.43 0.02 CA N_+",
        "DFIX_12 2.43 0.02 CA_- N",
        "SADI_11 0.02 N CA CA N_+",
    ):
        with pytest.raises(InputError, match=rf"^{re.escape(card.split()[0])}: a residue suffix"):
            parse_restraints(_two_residues(tmp_path, 11, card))


def test_simu_with_a_wildcard_residue_covers_every_residue(tmp_path):
    """One restraint per residue: SHELXL pairs N_1 CA_1 and N_2 CA_2, never CA_1 N_2."""
    ins = textwrap.dedent("""\
        TITL t
        CELL 0.71073 10 10 10 90 90 90
        ZERR 1 0 0 0 0 0 0
        LATT -1
        SFAC C N
        UNIT 4 2
        SIMU_* 0.04 0.08 N CA
        SIMU_1 0.05 0.10 CA
        FVAR 1
        RESI 1 GLY
        N 2 0.1 0.1 0.1 11 0.02
        CA 1 0.2 0.1 0.1 11 0.02
        RESI 2 GLY
        N 2 0.3 0.1 0.1 11 0.02
        CA 1 0.4 0.1 0.1 11 0.02
        HKLF 4
        END
    """)
    (tmp_path / "t.ins").write_text(ins)
    cards = parse_simu(read_shelx(tmp_path / "t.ins"))
    assert cards == [(0.04, 0.08, 2.0, [0, 1]), (0.04, 0.08, 2.0, [2, 3]), (0.05, 0.10, 2.0, [1])]
