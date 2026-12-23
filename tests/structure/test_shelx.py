"""SHELX reader details: RESI keys, AFIX groups, residue-qualified restraint cards."""

import re

import numpy as np
import pytest
from _alanine import INS

from formfactory.core.errors import InputError
from formfactory.structure.scan import check_includes, resolve_includes
from formfactory.structure.shelx import parse_shelx, rescale_for_hkl
from formfactory.structure.source import included_files
from formfactory.structure.structure import occupancies


def test_residue_class_is_the_upper_case_class_of_the_residue_key():
    from formfactory.structure.structure import residue_class

    assert residue_class("GLN_201") == "GLN"
    assert residue_class("") == ""


def test_fvar_is_read_with_the_model():
    from formfactory.structure.shelx import parse_shelx

    text = (
        "TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSFAC C\nUNIT 1\nFVAR 1.5 0.6 =\n  0.4\n"
        "C1 1 0.1 0.2 0.3 21.0 0.05\nHKLF 4\nEND\n"
    )
    structure = parse_shelx(text)
    assert structure.fvar == (1.5, 0.6, 0.4)
    assert occupancies(structure, {})[0] == 0.6


def test_a_long_form_sfac_with_coefficients_written_without_a_leading_zero_is_one_element():
    from formfactory.structure.shelx import parse_shelx

    text = (
        "TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSFAC H\n"
        "SFAC C 2.31 20.84 1.02 10.21 1.59 .57 .87 51.65 .22 .0 .0 .0 .77 12.01\n"
        "UNIT 1 1\nC1 2 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    assert parse_shelx(text).sfac == ("H", "C")


def test_an_afix_group_ends_after_the_hydrogens_it_places(tmp_path):
    from formfactory.structure.shelx import read_shelx

    head = "CELL 0.71073 6 7 8 90 90 90\nLATT 1\nSFAC C H O\nUNIT 4 8 4\nFVAR 1.0\n"
    group = (
        "C1 1 0.1 0.2 0.3 11.0 0.02\nAFIX 23\nH1A 2 0.15 0.25 0.3 11.0 -1.2\n"
        "H1B 2 0.05 0.25 0.3 11.0 -1.2\n"
    )
    after = "O1 3 0.2 0.3 0.4 11.0 0.02\nHKLF 4\nEND\n"
    (tmp_path / "ok.ins").write_text(head + group + "AFIX 0\n" + after)
    o1 = read_shelx(tmp_path / "ok.ins").atoms[-1]
    assert (o1.label, o1.afix_m, o1.afix_n, o1.pivot) == ("O1", 0, 0, None)
    (tmp_path / "bad.ins").write_text(head + group + "PART 0\n" + after)
    message = (
        "bad.ins: missing AFIX 0 (or other AFIX) before atom O1: AFIX 23 places 2 "
        "hydrogens (SHELXL stops too)"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        read_shelx(tmp_path / "bad.ins")
    borane = (
        head.replace("SFAC C H O", "SFAC B H O") + "B1 1 0.1 0.2 0.3 11.0 0.02\nAFIX 153\n"
        "H1 2 0.15 0.25 0.3 11.0 -1.2\n" + after
    )
    (tmp_path / "bh.ins").write_text(borane)
    with pytest.raises(InputError, match="AFIX 153 places 1 hydrogens"):
        read_shelx(tmp_path / "bh.ins")


@pytest.mark.parametrize("card", ["LONE", "ANSC", "BEDE", "EGEN", "TWST"])
def test_integer_instruction_cards_are_not_atoms(tmp_path, card):
    from formfactory.structure.shelx import read_shelx

    (tmp_path / "c.ins").write_text(
        "CELL 0.71073 6 7 8 90 90 90\nLATT 1\nSFAC C H O\nUNIT 4 8 4\nFVAR 1.0\n"
        f"{card} 1 2 3 4 5 6\nC1 1 0.1 0.2 0.3 11.0 0.02\nHKLF 4\nEND\n"
    )
    assert [a.label for a in read_shelx(tmp_path / "c.ins").atoms] == ["C1"]


def test_frag_fragments_deuterium_and_atoms_without_sof_or_u(tmp_path):
    from formfactory.structure.shelx import read_shelx

    (tmp_path / "f.ins").write_text(
        "CELL 0.71073 6 7 8 90 90 90\nLATT 1\nSFAC C D O\nUNIT 4 8 4\nFVAR 1.0\n"
        "FRAG 17 1 1 1 90 90 90\nC1 1 1.2 0 0\nC2 1 -1.2 0 0\nFEND\nC1 1 0.1 0.2 0.3\nD1 2 0.15 "
        "0.25 0.3 11.0\nO1 3 0.2 0.3 0.4 11.0 0.03\nHKLF 4\nEND\n"
    )
    fragment = read_shelx(tmp_path / "f.ins")
    assert [
        (a.label, a.atomic_number, o, a.uiso)
        for a, o in zip(fragment.atoms, occupancies(fragment, {}), strict=True)
    ] == [("C1", 6, 1.0, 0.05), ("D1", 1, 1.0, 0.05), ("O1", 8, 1.0, 0.03)]


def test_deuterium_is_hydrogen_beyond_the_parser():
    from formfactory.refine.engine.outputs.report import npd_hydrogens, xh_distances
    from formfactory.refine.engine.workflow import well_ordered
    from formfactory.structure.geometry import heavy_neighbours
    from formfactory.structure.shelx import parse_shelx

    # methanol and a water in a 10 A cubic P1 cell; H5 has a non-positive-definite U
    text = "\n".join(
        [
            "TITL t",
            "CELL 0.71073 10 10 10 90 90 90",
            "ZERR 1 0 0 0 0 0 0",
            "LATT -1",
            "SFAC C H O",
            "UNIT 1 5 2",
            "FVAR 1",
            "H1 2 0.036 0.100 0.000 11.0 0.05",
            "C1 1 0.000 0.100 0.000 11.0 0.02",
            "H2 2 -0.036 0.100 0.000 11.0 0.05",
            "H3 2 0.000 0.100 0.109 11.0 0.05",
            "O1 3 0.000 0.243 0.000 11.0 0.02",
            "H4 2 0.000 0.300 0.070 11.0 0.05",
            "O2 3 0.500 0.500 0.500 11.0 0.03",
            "H5 2 0.500 0.500 0.596 11.0 0.05 -0.01 0.03 0 0 0",
            "HKLF 4",
            "END",
        ]
    )
    deuterated = text.replace("SFAC C H O", "SFAC C D O")
    h, d = parse_shelx(text), parse_shelx(deuterated)
    assert len(xh_distances(h)) == 5
    assert xh_distances(d) == xh_distances(h)
    assert npd_hydrogens(d) == npd_hydrogens(h) == ["H5"]
    assert [sorted(j for j, _ in n) for n in heavy_neighbours(d)] == [
        sorted(j for j, _ in n) for n in heavy_neighbours(h)
    ]
    assert well_ordered(d, 0.1) == well_ordered(h, 0.1) == [1, 4, 6]


def test_consecutive_afix_groups_ride_on_the_same_parent(tmp_path):
    from formfactory.structure.shelx import read_shelx

    # SHELXL rides H9 of the second AFIX group on H1's parent, not on H1
    ins = INS.replace(
        "AFIX 0\nHKLF 4",
        "AFIX 43\nH9    2    0.480000  0.270000  0.380000  11.00000 -1.20000\nAFIX 0\nHKLF 4",
    )
    path = tmp_path / "chain.ins"
    path.write_text(ins)
    atoms = {a.label: a for a in read_shelx(path).atoms}
    assert atoms["H9"].pivot == atoms["H1"].pivot is not None


def test_the_largest_intensity_is_scaled_into_the_hkl_field():
    intensity, sigma = rescale_for_hkl(np.array([1.0, -198000.0]), np.array([0.5, 2.0]))
    np.testing.assert_allclose(intensity, [0.5, -99000.0])
    np.testing.assert_allclose(sigma, [0.25, 1.0])
    unchanged = rescale_for_hkl(np.array([5.0, 99000.0]), np.array([1.0, 1.0]))
    np.testing.assert_array_equal(unchanged[0], [5.0, 99000.0])


def test_an_uncertainty_beyond_the_hkl_field_is_scaled_into_it(tmp_path):
    from formfactory.structure.shelx import read_hkl, write_hkl

    intensity, sigma = rescale_for_hkl(np.array([1000.0, 2000.0]), np.array([100.0, 250000.0]))
    write_hkl(tmp_path / "m.hkl", np.array([[1, 0, 0], [0, 1, 0]]), intensity, sigma)
    data = read_hkl(tmp_path / "m.hkl")
    np.testing.assert_allclose(data.sigma / data.fo2, [0.1, 125.0], rtol=1e-3)


def test_included_files_follow_plus_lines_and_refuse_outside_files(tmp_path):
    (tmp_path / "a.ins").write_text("TITL\n+one.inc\n +ignored\n+missing.inc\n")
    (tmp_path / "one.inc").write_text("+two.inc extra\n")
    (tmp_path / "two.inc").write_text("REM\n")
    assert included_files(tmp_path / "a.ins") == ["one.inc", "two.inc"]
    (tmp_path / "a.ins").write_text("+../up.inc\n")
    with pytest.raises(InputError):
        included_files(tmp_path / "a.ins")


def test_included_files_try_the_rests_extension_like_resolve_includes(tmp_path):
    (tmp_path / "a.ins").write_text("TITL\n+prot\n")
    (tmp_path / "prot.rests").write_text("REM\n")
    assert included_files(tmp_path / "a.ins") == ["prot.rests"]
    assert resolve_includes("+prot\n", tmp_path / "a.ins") == "REM"


def test_includes_nest_as_in_shelxl(tmp_path):
    """SHELXL 2025/1 follows +c.inc from an include file and ++b.inc from the .ins, and refuses
    ++c.inc in an include file and WGHT, EXTI, FVAR, PART or an atom in one."""
    (tmp_path / "a.ins").write_text("TITL\n++b.inc\nHKLF 4\n")
    (tmp_path / "b.inc").write_text("DFIX 1.5 C1 C2\n+c.inc\n")
    (tmp_path / "c.inc").write_text("DANG 2.5 C1 C3\n")
    assert resolve_includes("TITL\n++b.inc\n", tmp_path / "a.ins") == (
        "TITL\nDFIX 1.5 C1 C2\nDANG 2.5 C1 C3"
    )
    assert included_files(tmp_path / "a.ins") == ["b.inc", "c.inc"]
    for held in (
        "++c.inc",
        "WGHT 0.1",
        "EXTI 0.01",
        "FVAR 1 0.5",
        "PART 1",
        "C4 1 0.1 0.2 0.3 11 0.02",
    ):
        (tmp_path / "b.inc").write_text(f"DFIX 1.5 C1 C2\n{held}\n")
        with pytest.raises(InputError, match="SHELXL refuses"):
            resolve_includes("TITL\n+b.inc\n", tmp_path / "a.ins")


def test_indented_lines_are_comments_and_a_comment_continues_only_into_indented_lines():
    text = INS.replace(
        "C1    1 ",
        " C2 1 0.1 0.2 0.3 11.0 0.02 =\n PART 1 21\n"
        " CELL 0.71 9 9 9 90 90 90\nREM ends with =\nC1    1 ",
    )
    s = parse_shelx(text)
    assert [a.label for a in s.atoms] == ["O1", "N1", "C1", "H1"]
    assert [a.part for a in s.atoms] == [0] * 4
    assert occupancies(s, {}).tolist() == [1.0] * 4
    np.testing.assert_array_equal(np.asarray(s.cell), np.asarray(parse_shelx(INS).cell))


def test_only_a_plus_line_in_column_one_includes_and_a_missing_include_is_refused(tmp_path):
    from formfactory.structure.experiment import load

    (tmp_path / "prot.rests").write_text("REM\n")
    assert resolve_includes(" +prot\n", tmp_path / "a.ins") == " +prot"
    with pytest.raises(InputError, match="missing.inc"):
        check_includes("+prot\n+missing.inc\n", tmp_path / "a.ins")
    (tmp_path / "a.ins").write_text(INS.replace("HKLF 4", "+missing.inc\nHKLF 4"))
    with pytest.raises(InputError, match="missing.inc"):
        load(tmp_path / "a.ins")


def test_small_uncertainties_are_scaled_up_within_the_hkl_field():
    intensity, sigma = rescale_for_hkl(np.array([2.0, 50.0]), np.array([0.002, 0.5]))
    np.testing.assert_allclose(sigma[0], 1.0)
    np.testing.assert_allclose(intensity / sigma, [1000.0, 100.0])


CELL = "CELL 0.71073 6 7 8 90 90 90\nLATT 1\n"


@pytest.mark.parametrize(
    ("cards", "message"),
    [
        (
            "CELL 0.71073 6 7 8 90\nLATT 1\nSFAC C\n",
            "cannot read the instruction 'CELL 0.71073 6 7 8 90': no beta",
        ),
        (
            CELL + "SFAC C\nC1 3 0.1 0.2 0.3 11.0 0.02\n",
            "cannot read the instruction 'C1 3 0.1 0.2 0.3 11.0 0.02': scattering factor 3 is not "
            "one of the 1 that SFAC lists before it (C)",
        ),
        (
            CELL + "SFAC C N\nC1 0 0.1 0.2 0.3 11.0 0.02\n",
            "cannot read the instruction 'C1 0 0.1 0.2 0.3 11.0 0.02': scattering factor 0 is not "
            "one of the 2 that SFAC lists before it (C N)",
        ),
        (
            CELL + "C1 1 0.1 0.2 0.3 11.0 0.02\nSFAC C\n",
            "cannot read the instruction 'C1 1 0.1 0.2 0.3 11.0 0.02': an atom before any SFAC "
            "card",
        ),
        (
            CELL + "SFAC C\nC1 1 0.1 x.xx 0.3 11.0 0.02\n",
            "cannot read the instruction 'C1 1 0.1 x.xx 0.3 11.0 0.02': the y x.xx is not a number",
        ),
        (
            CELL + "SFAC C\nC1 1 0.1 0.2 0.3 11.0 0.02\nC10 1\n",
            "cannot read the instruction 'C10 1': C10 is not an instruction, and an atom has a "
            "scattering factor number and then 3 to 6 numbers or 10, not 0",
        ),
        (
            CELL + "SFAC C\nC1 1 0.1 0.2 0.3 11.0 0.02\nWGTH 0.1 0.2\n",
            "cannot read the instruction 'WGTH 0.1 0.2': WGTH is not an instruction, and an atom "
            "has a scattering factor number and then 3 to 6 numbers or 10, not 1",
        ),
        (
            CELL + "SFAC C\nPART one\n",
            "cannot read the instruction 'PART one': the part number one is not a number",
        ),
        (
            CELL + "SFAC C\nC1 1 0.1 0.2 0.3 -0.5 0.02\n",
            "atom C1: occupancy code -0.5 is a negative occupancy (-0.5), which SHELXL refuses",
        ),
        (
            CELL.replace("1\n", "9\n") + "SFAC C\nC1 1 0.1 0.2 0.3 11.0 0.02\n",
            "LATT 9 is not a lattice type (1 to 7, or negative)",
        ),
        (CELL + "SYMM X, Y\nSFAC C\n", "cannot read the instruction 'SYMM X,Y'"),
        (
            CELL + "SFAC C\nEXTI 5.8e-05\n",
            "EXTI has 5.8e-05 in exponent notation, which SHELXL does not read as that number; "
            "write it in fixed notation",
        ),
        (
            CELL + "SFAC C\nC1 1 1.0E-1 0.2 0.3 11.0 0.02\n",
            "C1 has 1.0E-1 in exponent notation, which SHELXL does not read as that number; write "
            "it in fixed notation",
        ),
    ],
)
def test_an_instruction_that_cannot_be_read_is_refused_naming_the_file_and_the_rule(
    tmp_path, cards, message
):
    from formfactory.structure.shelx import read_shelx

    path = tmp_path / "bad.ins"
    path.write_text(cards + "HKLF 4\nEND\n")
    with pytest.raises(InputError, match=f"^{re.escape(f'bad.ins: {message}')}$"):
        read_shelx(path)


RIGID_HEAD = (
    "CELL 0.71073 20 20 20 90 90 90\nLATT -1\nSFAC C H O\nUNIT 8 8 2\nFVAR 1.0\n"
    "RESI TYR 1\nCB 1 0.30 0.30 0.30 11.0 0.02\n"
)
# a tyrosine ring and two waters written as SHELXL writes the ones of a protein
RING = """AFIX 66
CG 1 0.36 0.30 0.30 11.0 0.02
CD1 1 0.39 0.35 0.30 11.0 0.02
AFIX 43
HD1 2 0.37 0.39 0.30 11.0 -1.2
AFIX 65
CE1 1 0.45 0.35 0.30 11.0 0.02
AFIX 43
HE1 2 0.47 0.39 0.30 11.0 -1.2
AFIX 65
CZ 1 0.48 0.30 0.30 11.0 0.02
CE2 1 0.45 0.25 0.30 11.0 0.02
CD2 1 0.39 0.25 0.30 11.0 0.02
"""
WATERS = """AFIX 6

RESI HOH 2
O 3 0.10 0.10 0.10 11.0 0.03
HA 2 0.14 0.10 0.10 11.0 -1.5
HB 2 0.09 0.14 0.10 11.0 -1.5
AFIX 6

RESI HOH 3
O 3 0.20 0.70 0.10 11.0 0.03
HA 2 0.24 0.70 0.10 11.0 -1.5
HB 2 0.19 0.74 0.10 11.0 -1.5
"""


def test_a_rigid_group_continues_into_the_next_residue_as_in_shelxl():
    atoms = parse_shelx(
        RIGID_HEAD
        + WATERS.replace("AFIX 6\n\nRESI HOH 3", "\nRESI HOH 3")
        + "AFIX 0\nHKLF 4\nEND\n"
    ).atoms
    waters = [i for i, a in enumerate(atoms) if a.residue.startswith("HOH")]
    assert [atoms[i].group for i in waters] == [waters[0]] * 6


def test_rigid_groups_are_read_as_shelxl_writes_them():
    from formfactory.structure.shelx import parse_shelx

    atoms = parse_shelx(RIGID_HEAD + RING + WATERS + "AFIX 0\nHKLF 4\nEND\n").atoms
    labels = [a.label for a in atoms]
    ring = [labels.index(k) for k in ("CG", "CD1", "CE1", "CZ", "CE2", "CD2")]
    assert [atoms[i].group for i in ring] == [ring[0]] * 6
    assert [atoms[i].pivot for i in ring] == [None] * 6
    assert atoms[labels.index("HD1")].pivot == labels.index("CD1")
    assert atoms[labels.index("HE1")].pivot == labels.index("CE1")
    assert atoms[labels.index("HD1")].group is None
    assert atoms[0].group is None
    waters = [i for i, a in enumerate(atoms) if a.residue.startswith("HOH")]
    assert [atoms[i].group for i in waters] == [waters[0]] * 3 + [waters[3]] * 3
    assert all(atoms[i].pivot is None for i in waters)


@pytest.mark.parametrize(
    ("text", "message"),
    [
        (
            RIGID_HEAD + RING + "C9 1 0.5 0.5 0.5 11.0 0.02\nAFIX 0\n",
            "AFIX 66 on CG fits 6 atoms other than hydrogen, the group has 7 (CG CD1 CE1 CZ CE2 "
            "CD2 C9); is an AFIX 0 missing or misplaced?",
        ),
        (
            RIGID_HEAD + RING.replace("CD2 1 0.39 0.25 0.30 11.0 0.02\n", "") + "AFIX 0\n",
            "AFIX 66 on CG fits 6 atoms other than hydrogen, the group has 5 (CG CD1 CE1 CZ CE2); "
            "is an AFIX 0 missing or misplaced?",
        ),
        (
            RIGID_HEAD + WATERS[: WATERS.index("AFIX 6\n\nRESI HOH 3")] + "AFIX 0\nAFIX 5\n"
            "C9 1 0.5 0.5 0.5 11.0 0.02\n",
            "AFIX 5 continues no rigid group (an AFIX 0, or no AFIX with n = 6 or 9, before it)",
        ),
    ],
)
def test_a_rigid_group_with_a_missing_or_misplaced_afix_is_refused(text, message):
    from formfactory.structure.shelx import parse_shelx

    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        parse_shelx(text + "HKLF 4\nEND\n")


@pytest.mark.parametrize(
    ("old", "new", "field"),
    [
        ("TWIN -1 0 0 0 -1 0 0 0 1", "TWIN 1 0 0 0 -1 0 0.5 0 -1", "twin"),
        ("TWIN -1 0 0 0 -1 0 0 0 1", "TWIN -1 0 0 0 -1 0 0 0 1 1", "twin"),
        ("TWIN -1 0 0 0 -1 0 0 0 1", "TWIN -1 0 0 0 -1 0 0 0 1 0", "twin"),
        ("TWIN -1 0 0 0 -1 0 0 0 1", "TWIN 1 0 0 0 -1\nTWIN 1 0 0 0 -1", "twin"),
        ("TWIN -1 0 0 0 -1 0 0 0 1", "TWIN -1 0 0 0 -1 0 0 0 a", "twin"),
        ("BASF 0.3", "BASF x", "basf"),
        ("HKLF 4", "HKLF 4 1 a 0 0 0 1 0 0 0 1", "hklf"),
        ("HKLF 4", "HKLF", "hklf"),
        ("HKLF 4", "HKLF x", "hklf"),
        ("DISP $C 0.0033 0.0016 0", "DISP $C x 0.0016 0", "disp_cards"),
        ("UNIT", "SFAC Cl 11.46 0.0104 7.196 1.166 6.256 18.52 1.645 47.78 x\nUNIT", "sfac_cards"),
    ],
)
def test_a_card_a_route_may_not_use_is_read_as_written(old, new, field):
    from helpers import DATA

    structure = parse_shelx((DATA / "twin.ins").read_text().replace(old, new, 1))
    written = [tuple(line.split()) for line in new.splitlines() if line.split()[0] != "UNIT"]
    if field == "hklf":
        assert structure.hklf == written[0]
    else:
        assert set(written) <= set(getattr(structure, field))


@pytest.mark.parametrize(
    "symm, message",
    [
        ("X, Y", "cannot read the instruction 'SYMM X,Y'"),
        ("X+Q, Y, Z", "cannot read the instruction 'SYMM X+Q,Y,Z'"),
        ("2X, Y, Z", "cannot read the instruction 'SYMM 2X,Y,Z'"),
        ("X, X, Z", "the instruction 'SYMM X,X,Z' is not a symmetry operation"),
    ],
)
def test_a_malformed_symm_card_is_refused(symm, message):
    text = (
        f"TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSYMM {symm}\nSFAC C\nUNIT 1\n"
        "C1 1 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    with pytest.raises(InputError, match=re.escape(message)):
        parse_shelx(text)


def test_symm_cards_written_with_decimals_read_as_fractions():
    text = (
        "TITL t\nCELL 0.71073 5 6 7 90 90 120\nLATT -1\nSYMM -Y, X-Y, Z+0.33333\n"
        "SYMM X+.5, Y, Z\nSFAC C\nUNIT 1\nC1 1 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    np.testing.assert_array_equal(
        parse_shelx(text).operations.trans[1:], [[0, 0, 1 / 3], [0.5, 0, 0]]
    )


@pytest.mark.parametrize(
    "line", ["O1 2 0.2 0.2 0.3 11 0.02 0.03 0.025", "O1 2 0.2 0.2 0.3 11 0.02 0.03 0.025 0 0 0 0.5"]
)
def test_an_atom_line_with_a_number_of_fields_shelxl_refuses_is_refused(line):
    text = f"TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSFAC C O\nUNIT 1 1\n{line}\nHKLF 4\nEND\n"
    with pytest.raises(InputError, match=re.escape(f"cannot read the instruction {line!r}")):
        parse_shelx(text)


def test_an_atom_line_with_one_number_beyond_u_and_a_q_peak_read_as_shelxl_reads_them():
    text = (
        "TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSFAC C O\nUNIT 1 1\nFVAR 1.0\n"
        "O1 2 0.2 0.2 0.3 11 0.02 31.5\nQ1 1 0.5 0.1 0.6 11 0.05 15.3\nHKLF 4\nEND\n"
    )
    atoms = parse_shelx(text).atoms
    assert [(a.uiso, a.adp_code) for a in atoms] == [(0.02, (0,)), (0.05, (0,))]


def test_a_name_is_refused_twice_in_one_residue_and_part_as_in_shelxl():
    head = "TITL t\nCELL 0.71073 5 6 7 90 90 90\nLATT 1\nSFAC C O\nUNIT 1 1\n"
    o1, o2 = "O1 2 0.2 0.2 0.3 11 0.02\n", "o1 2 0.4 0.2 0.3 11 0.02\n"
    allowed = (f"PART 1\n{o1}PART 2\n{o2}PART 0\n", f"RESI HOH 1\n{o1}RESI HOH 2\n{o2}")
    assert all(len(parse_shelx(head + atoms + "HKLF 4\nEND\n").atoms) == 2 for atoms in allowed)
    for atoms, message in [
        (o1 + o2, "two atoms named o1 in PART 0, which SHELXL refuses"),
        (
            f"RESI HOH 1\n{o1}{o2}",
            "two atoms named o1 in PART 0 of residue HOH_1, which SHELXL refuses",
        ),
    ]:
        with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
            parse_shelx(head + atoms + "HKLF 4\nEND\n")


def test_a_reflection_that_is_not_a_finite_number_is_refused(tmp_path):
    from formfactory.structure.shelx import read_hkl, write_hkl

    (tmp_path / "n.hkl").write_text(
        "   1   0   0  100.00    2.00\n   1   1   0     nan    2.00\n   0   0   0    0.00    0.00\n"
    )
    with pytest.raises(
        InputError,
        match=r"^n.hkl: .* line 2, '1   1   0     nan    2.00', is "
        r"not a reflection$",
    ):
        read_hkl(tmp_path / "n.hkl")
    for value in (np.nan, 1e9):
        with pytest.raises(InputError, match="hkl"):
            write_hkl(tmp_path / "w.hkl", np.array([[1, 0, 0]]), np.array([value]), np.array([1.0]))
