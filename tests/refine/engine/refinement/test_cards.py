"""The cards the engine reads and its refusal of the ones it does not implement."""

from __future__ import annotations

import re

import pytest
from _alanine import INS

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.refine.cards import NO_EFFECT
from formfactory.refine.dynamical.problem import DynamicalProblem
from formfactory.refine.engine.refinement import instructions
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.refusals import IMPLEMENTED
from formfactory.structure.cards import twin_laws
from formfactory.structure.scan import SHELX_CARDS
from formfactory.structure.shelx import read_shelx


def test_the_audit_vocabularies_are_known_cards():
    assert IMPLEMENTED | NO_EFFECT <= SHELX_CARDS


def test_problem_refuses_cards_the_engine_would_ignore(tmp_path):
    path = tmp_path / "ok.ins"
    path.write_text(INS.replace("HKLF 4", "RIGU 0.005 0.005\nISOR\nOMIT 1 0 0\nHKLF 4"))
    RefinementProblem.of(read_shelx(path))
    for card, message in [
        ("CHIV 0 O1", "CHIV (1x)"),
        ("RIGU O1 N1", "RIGU on named atoms (1x)"),
        ("EADP O1 N1", "EADP (1x)"),
        ("OMIT -2 50", "OMIT s 2theta (1x)"),
    ]:
        path.write_text(INS.replace("HKLF 4", f"{card}\nHKLF 4"))
        with pytest.raises(
            UnsupportedModel, match=f"^{re.escape('the engine does not implement: ' + message)}$"
        ):
            RefinementProblem.of(read_shelx(path))


def test_problem_refuses_data_instructions_it_would_ignore(tmp_path):
    path = tmp_path / "data.ins"
    for card in ("HKLF 4 1 1 0 0 0 1 0 0 0 1 1", "SPEC 0.2", "HKLF 4 1.0"):
        path.write_text(INS.replace("HKLF 4", card))
        RefinementProblem.of(read_shelx(path))
    for card, replacement, message in [
        ("HKLF 4", "HKLF 5", "HKLF other than HKLF 4 with the default scale and matrix (1x)"),
        ("HKLF 4", "HKLF 4 0.5", "HKLF other than HKLF 4 with the default scale and matrix (1x)"),
        (
            "HKLF 4",
            "HKLF 4 1 0 1 0 1 0 0 0 1 0 1",
            "HKLF other than HKLF 4 with the default scale and matrix (1x)",
        ),
        ("HKLF 4", "NEUT\nHKLF 4", "NEUT (1x)"),
        ("HKLF 4", "SPEC 0.1\nHKLF 4", "SPEC other than 0.2 (1x)"),
        ("HKLF 4", "BASF 0.3\nHKLF 4", "BASF without TWIN (batch scale factors) (1x)"),
    ]:
        path.write_text(INS.replace(card, replacement))
        with pytest.raises(
            UnsupportedModel, match=f"^{re.escape('the engine does not implement: ' + message)}$"
        ):
            RefinementProblem.of(read_shelx(path))


@pytest.mark.parametrize("card", ["SPEC x", "DEFS 0.02 x"])
def test_a_spec_or_defs_card_with_a_field_that_is_not_a_number_is_unreadable(tmp_path, card):
    path = tmp_path / "bad.ins"
    path.write_text(INS.replace("HKLF 4", f"{card}\nHKLF 4"))
    with pytest.raises(InputError, match=f"^cannot read the instruction {card!r}$"):
        RefinementProblem.of(read_shelx(path))


@pytest.mark.parametrize(
    ("card", "field"),
    [
        ("WGHT abc", "weight a abc"),
        ("WGHT 0.1 b", "weight b b"),
        ("WGHT 0.1 0 0 x", "weight d x"),
        ("EXTI x", "extinction parameter x"),
        ("SWAT a b", "g a"),
        ("XNPD u", "Umin u"),
        ("SHEL x y", "resolution limit x"),
    ],
)
def test_a_field_of_a_card_read_as_a_number_that_is_not_one_is_unreadable(tmp_path, card, field):
    path = tmp_path / "bad.ins"
    path.write_text(INS.replace("HKLF 4", f"{card}\nHKLF 4"))
    message = f"cannot read the instruction {card!r}: the {field} is not a number"
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        RefinementProblem.of(read_shelx(path), swat=True)


def test_problem_accepts_each_card_without_effect(tmp_path):
    path = tmp_path / "bookkeeping.ins"
    for card in ("MOLE 1", "GRID", "EQIV $1 x+1, y, z", "EQIV $1 x+1, y, z\nHTAB O1 O1_$1"):
        path.write_text(INS.replace("HKLF 4", f"{card}\nHKLF 4"))
        RefinementProblem.of(read_shelx(path))


def test_problem_refuses_a_restraint_on_the_atom_of_an_eqiv_symmetry_operation(tmp_path):
    path = tmp_path / "eqiv.ins"
    for card in ("DFIX", "DANG", "SADI", "FLAT"):
        values = " 5.0 0.01" if card in ("DFIX", "DANG") else ""
        path.write_text(
            INS.replace("HKLF 4", f"EQIV $1 x+1, y, z\n{card}{values} O1 N1 O1_$1\nHKLF 4")
        )
        message = f"{card} on symmetry-equivalent atoms (EQIV _$n) (1x)"
        with pytest.raises(
            UnsupportedModel, match=f"^{re.escape('the engine does not implement: ' + message)}$"
        ):
            RefinementProblem.of(read_shelx(path))
    path.write_text(INS.replace("HKLF 4", "EQIV $1 x+1, y, z\nDFIX 1.4 0.01 O1 N1\nHKLF 4"))
    RefinementProblem.of(read_shelx(path))


def test_problem_judges_only_the_wght_card_that_is_read(tmp_path):
    path = tmp_path / "wght.ins"
    path.write_text(INS.replace("HKLF 4", "WGHT 0.1 0 0 0 0 0.5\nWGHT 0.1 0\nHKLF 4"))
    RefinementProblem.of(read_shelx(path))
    path.write_text(INS.replace("HKLF 4", "WGHT 0.1 0\nWGHT 0.1 0 0 0 0 0.5\nHKLF 4"))
    with pytest.raises(UnsupportedModel, match=re.escape("WGHT c, d, e, f (1x)")):
        RefinementProblem.of(read_shelx(path))


def test_a_repeated_card_is_read_as_shelxl_reads_it(tmp_path):
    """SHELXL takes the last of two ``EXTI``, ``SWAT``, ``XNPD`` or ``MERG`` cards."""
    path = tmp_path / "dup.ins"

    def read(cards):
        path.write_text(INS.replace("FVAR", cards + "\nFVAR", 1))
        return read_shelx(path)

    assert instructions.shelx_exti(read("EXTI 0.01\nEXTI 0.5")) == 0.5
    assert instructions.shelx_swat(read("SWAT 0.4 2.0\nSWAT 0.9 4.0")) == (0.9, 4.0)
    assert instructions.xnpd_minimum(read("XNPD 0.001\nXNPD 0.02")) == 0.02
    assert instructions.friedel_merged(read("MERG 2\nMERG 3"))
    assert not instructions.friedel_merged(read("MERG 3\nMERG 2"))
    RefinementProblem.of(read("MERG 4\nMERG 2"))


def test_cards_in_an_include_file_are_read_as_shelxl_reads_them(tmp_path):
    """SHELXL 2025/1 reads XNPD, MERG and ABIN from a +name file and refuses EXTI and WGHT there."""
    path = tmp_path / "inc.ins"
    moved = "XNPD 0.02\nMERG 3\nABIN"
    (tmp_path / "c.inc").write_text(moved + "\n")

    def read(cards):
        path.write_text(INS.replace("FVAR", cards + "\nFVAR", 1))
        return read_shelx(path)

    inline, included = read(moved), read("+c.inc")
    assert instructions.xnpd_minimum(included) == instructions.xnpd_minimum(inline) == 0.02
    assert instructions.friedel_merged(included) and instructions.friedel_merged(inline)
    assert RefinementProblem.of(included).abin and RefinementProblem.of(inline).abin
    for card in ("EXTI 0.01", "WGHT 0.05 1.2"):
        (tmp_path / "c.inc").write_text(card + "\n")
        with pytest.raises(
            InputError, match=f"^inc.ins: c.inc holds {card[:4]}, which SHELXL refuses"
        ):
            read("+c.inc")


def test_a_repeated_twin_card_is_refused_as_shelxl_does(tmp_path):
    path = tmp_path / "twin.ins"
    path.write_text(
        INS.replace(
            "FVAR", "TWIN -1 0 0 0 -1 0 0 0 -1 2\nTWIN 1 0 0 0 -1 0 0 0 -1 2\nBASF 0.3\nFVAR", 1
        )
    )
    with pytest.raises(UnsupportedModel, match="^TWIN is repeated, which SHELXL refuses$"):
        twin_laws(read_shelx(path))


def test_problem_skips_lines_shelxl_ignores(tmp_path):
    path = tmp_path / "title.ins"
    lines = INS.splitlines()
    lines.insert(1, "    title.res")
    lines.insert(2, "    created by SHELXL-2025/1 at 17:40:08 on 23-Sep-2026")
    path.write_text("\n".join(lines) + "\n")
    RefinementProblem.of(read_shelx(path))


def test_engine_refusal_of_hfix_says_where_the_hydrogens_come_from(tmp_path):
    path = tmp_path / "h.ins"
    path.write_text(INS.replace("FVAR", "HFIX 43 N1\nFVAR", 1))
    message = (
        "the engine does not implement: HFIX (1x); HFIX needs its hydrogens as atoms: "
        "run SHELXL with L.S. 0 and take the .res"
    )
    with pytest.raises(UnsupportedModel, match=f"^{re.escape(message)}$"):
        RefinementProblem.of(read_shelx(path))


def test_the_last_wght_card_before_hkl_is_the_weight(tmp_path):
    """The weights SHELXL reports for two WGHT cards before FVAR and for one after the atoms."""
    path = tmp_path / "w.ins"
    path.write_text(INS.replace("FVAR", "WGHT 0.0433\nWGHT 0.1\nFVAR", 1))
    assert instructions.shelx_weight(read_shelx(path)) == (0.1, 0.0)
    path.write_text(
        INS.replace("FVAR", "WGHT 0.0433\nFVAR", 1)
        .replace("HKLF", "WGHT 0.1 0.5\nHKLF")
        .replace("END", "END\nWGHT 0.3")
    )
    assert instructions.shelx_weight(read_shelx(path)) == (0.1, 0.5)


@pytest.mark.parametrize(
    ("cards", "message"),
    [
        (
            "AFIX 1\nH9 2 0.4 0.3 0.3 11.0 -1.2\n",
            "AFIX n = 1, 2, 4 or 8 (held coordinates, sof and U, or a refined X-H distance) (1x)",
        ),
        (
            "AFIX 44\nH9 2 0.4 0.3 0.3 11.0 -1.2\n",
            "AFIX n = 1, 2, 4 or 8 (held coordinates, sof and U, or a refined X-H distance) (1x)",
        ),
        ("AFIX 43 0.95 21.0\nH9 2 0.4 0.3 0.3 11.0 -1.2\n", "AFIX with sof or U (1x)"),
        (
            "AFIX 106\nC9 1 0.4 0.3 0.3 11.0 0.02\n",
            "AFIX m = 10, 11 or 17 and above (Cp*, naphthalene and FRAG groups) (1x)",
        ),
        (
            "AFIX 63\nH9 2 0.4 0.3 0.3 11.0 -1.2\n",
            "AFIX m = 5 or 6 other than with n = 5, 6 or 9 (1x)",
        ),
        (
            "AFIX 6\nC9 1 0.4 0.3 0.3 11.0 0.02\nC8 1 10.45 10.3 10.3 11.0 0.02\n",
            "coordinates held or on a free variable for an atom of a rigid group other than its "
            "first (1x)",
        ),
        (
            "AFIX 9\nC9 1 0.4 0.3 0.3 11.0 0.02\nC8 1 0.45 0.3 0.3 11.0 0.02\nAFIX 43\n"
            "H8 2 0.47 0.33 0.3 11.0 -1.2\n",
            "riding atoms in a rigid group of variable size (AFIX n = 9) (1x)",
        ),
    ],
)
def test_problem_refuses_afix_codes_the_engine_does_not_implement(tmp_path, cards, message):
    path = tmp_path / "afix.ins"
    path.write_text(INS.replace("HKLF 4", f"{cards}AFIX 0\nHKLF 4"))
    with pytest.raises(
        UnsupportedModel, match=f"^{re.escape('the engine does not implement: ' + message)}$"
    ):
        RefinementProblem.of(read_shelx(path))


def test_rigid_groups_are_implemented_by_the_engine_only(tmp_path):
    path = tmp_path / "group.ins"
    path.write_text(
        INS.replace(
            "HKLF 4",
            "AFIX 6\nC9 1 0.4 0.3 0.3 11.0 0.02\nC8 1 0.45 0.3 0.3 11.0 0.02\nAFIX 0\nHKLF 4",
        )
    )
    RefinementProblem.of(read_shelx(path))
    with pytest.raises(
        UnsupportedModel,
        match=re.escape(
            "the dynamical route does not implement: AFIX n = 5, 6 or 9 (rigid groups) (1x)"
        ),
    ):
        DynamicalProblem.of(read_shelx(path))


def test_abin_with_arguments_is_refused_in_the_instruction_file_only(tmp_path):
    """The engine reads ``ABIN k U`` of the instruction file, not of a ``+name`` file."""
    path = tmp_path / "a.ins"
    (tmp_path / "c.inc").write_text("ABIN 1 2\n")
    path.write_text(INS.replace("FVAR", "ABIN 1 2\nFVAR", 1))
    with pytest.raises(InputError, match="^ABIN with free variables would scale the ML term"):
        RefinementProblem.of(read_shelx(path))
    path.write_text(INS.replace("FVAR", "+c.inc\nFVAR", 1))
    assert RefinementProblem.of(read_shelx(path)).abin


def test_the_card_tables_of_the_routes_name_only_cards_the_reader_leaves_undecoded():
    from formfactory.refine.cards import NO_EFFECT
    from formfactory.refine.dynamical import problem as dynamical
    from formfactory.refine.engine.refinement.refusals import IMPLEMENTED
    from formfactory.structure.shelx import DECODED

    assert not (IMPLEMENTED | dynamical.IMPLEMENTED | dynamical.IGNORED | NO_EFFECT) & DECODED
