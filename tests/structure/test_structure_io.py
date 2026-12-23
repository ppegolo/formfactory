"""SHELX, symmetry and CIF input/output."""

from __future__ import annotations

import itertools
import re
import textwrap

import gemmi
import numpy as np
import pytest
from helpers import DATA

from formfactory.core.device import Precision
from formfactory.core.errors import InputError
from formfactory.refine.parameters import Constraints, StructureParameters
from formfactory.structure.cards import twin_laws
from formfactory.structure.cif import cif_field, refln_reflections
from formfactory.structure.shelx import (
    parse_shelx,
    read_hkl,
    read_shelx,
    write_hkl,
)
from formfactory.structure.structure import occupancies
from formfactory.structure.symmetry import (
    SymOps,
    equivalent_hkl,
    parse_symop,
)
from formfactory.structure.values import model_values

INS = textwrap.dedent("""\
    TITL test P21/m
    CELL 0.71073 8.2688 6.3458 12.8427 90 106.785 90
    ZERR 4 0.0003 0.0002 0.0004 0 0.0007 0
    LATT 1
    SYMM -X,0.5+Y,-Z
    SFAC C H N O
    UNIT 24 30 14 4
    L.S. 10
    FVAR 1.051123 0.65
    O2    4     0.60834  0.75000  0.39288  10.50000  0.01126  0.02000 =
     0.01500  0.00000  0.00300  0.00000
    C1    1     0.10000  0.20000  0.30000  11.00000  0.02000  0.02000 =
     0.02000  0.00000  0.00500  0.00000
    PART 1
    C2    1     0.40000  0.10000  0.60000  21.00000  0.02000
    PART 2
    C2B   1     0.42000  0.12000  0.62000 -21.00000  0.02000
    PART 0
    H1A   2     0.15000  0.25000  0.35000  11.00000  0.03000
    REM <HklSrc "%.\\x.hkl">
    HKLF 4
    END
""")


def test_occupancy_codes(tmp_path):
    atoms = "".join(
        f"C{i} 1 0.{i}0000 0.20000 0.30000 {code} 0.02000\n"
        for i, code in enumerate([11.0, 10.5, 21.0, -21.0, 0.25], 1)
    )
    text = INS.replace("FVAR 1.051123 0.65", "FVAR 1.0 0.65")
    text = text[: text.index("O2 ")] + atoms + text[text.index("REM <Hkl") :]
    assert occupancies(parse_shelx(text), {}) == pytest.approx([1.0, 0.5, 0.65, 0.35, 0.25])


@pytest.mark.parametrize(
    ("code", "occupancy"),
    [(35.5, 0.45), (-9.6, 0.0), (-11.0, 0.0), (9.6, None), (-0.5, None), (-35.5, None)],
)
def test_occupancy_codes_follow_shelxl_beyond_the_usual_ones(code, occupancy):
    """m is the integer nearest code / 10: 35.5 is -4.5 fv(4); -9.6 and -11 are p (fv(1) - 1)
    with fv(1) = 1; a negative occupancy is refused, as SHELXL 2025/1 refuses it."""
    text = INS.replace("FVAR 1.051123 0.65", "FVAR 1.0 0.65 0.16 -0.1").replace(
        "10.50000  0.01126", f"{code:.5f}  0.01126"
    )
    if occupancy is None:
        with pytest.raises(InputError, match="negative occupancy"):
            parse_shelx(text)
    else:
        assert occupancies(parse_shelx(text), {})[0] == pytest.approx(occupancy)


@pytest.mark.parametrize("code", [10.5, 21.0, -21.0, 0.25, 35.5, -9.6, -11.0, -10.5])
def test_structure_parameters_take_the_occupancies_the_parser_reads(code):
    text = INS.replace("FVAR 1.051123 0.65", "FVAR 1.0 0.65 0.16 -0.1").replace(
        "10.50000  0.01126", f"{code:.5f}  0.01126"
    )
    structure = parse_shelx(text)
    params = StructureParameters(
        Constraints.of(structure, riding="translate"), device="cpu", precision=Precision.DOUBLE
    )
    occupancy = float(params.occupancies().detach()[0])
    assert occupancy == pytest.approx(model_values(structure).occupancy[0])


def test_a_part_sof_replaces_the_sof_of_the_atoms_up_to_the_next_part():
    text = (
        INS.replace("PART 1\n", "PART 1 21\n")
        .replace("PART 2\n", "PART 2 -21\n")
        .replace("-21.00000  0.02000", "10.50000  0.02000")
        .replace("21.00000  0.02000", "11.00000  0.02000")
    )
    structure = parse_shelx(text)
    atoms = {
        a.label: (a, o) for a, o in zip(structure.atoms, occupancies(structure, {}), strict=True)
    }
    assert [atoms[x][1] for x in ("C2", "C2B", "H1A")] == pytest.approx([0.65, 0.35, 1.0])
    assert [atoms[x][0].occupancy_code for x in ("C2", "C2B", "H1A")] == [21.0, -21.0, 11.0]
    assert occupancies(parse_shelx(text.replace("PART 2 -21\n", "PART 2\n")), {})[3] == 0.5


def test_read_shelx_and_prepare(tmp_path):
    path = tmp_path / "t.ins"
    path.write_text(INS)
    s = read_shelx(path)
    assert s.wavelength == 0.71073
    assert [a.label for a in s.atoms] == ["O2", "C1", "C2", "C2B", "H1A"]
    assert [a.part for a in s.atoms] == [0, 0, 1, 2, 0]
    assert occupancies(s, {}) == pytest.approx([0.5, 1.0, 0.65, 0.35, 1.0])
    assert s.atoms[0].aniso is not None and s.atoms[2].uiso == pytest.approx(0.02)
    # P21/m: identity, 2_1, inversion, mirror
    assert len(s.operations) == 4
    assert s.atoms[3].atomic_number == 6


def test_parse_symop_forms():
    r, t = parse_symop("-X,0.5+Y,-Z")
    np.testing.assert_array_equal(r, np.diag([-1, 1, -1]))
    np.testing.assert_allclose(t, [0, 0.5, 0])
    _, t2 = parse_symop("x+1/2,-y+1/2,-z")
    np.testing.assert_allclose(t2, [0.5, 0.5, 0])


def test_equivalent_hkl_laue_2m():
    ops = SymOps.from_shelx(1, ["-X,0.5+Y,-Z"])
    out = equivalent_hkl(np.array([[1, 2, 3]]), ops)
    assert len(out) == 4
    assert {tuple(x) for x in out} == {(1, 2, 3), (-1, 2, -3), (-1, -2, -3), (1, -2, 3)}


def test_cif_extraction():
    cif = textwrap.dedent("""\
        data_x
        _iucr_refine_instructions_details
        ;
        TITL x
        CELL 0.71073 5 6 7 90 90 90
        ;
        loop_
          _refln_index_h
          _refln_index_k
          _refln_index_l
          _refln_intensity_net
          _refln_intensity_u
        1 0 0 10.5 0.5
        0 1 0 3.0 0.3
        _refine_ls_R_factor_gt 0.03
    """)
    block = gemmi.cif.read_string(cif)[0]
    assert "CELL 0.71073" in cif_field(block, "_iucr_refine_instructions_details")
    assert cif_field(block, "_shelx_fab_file") is None
    data = refln_reflections(gemmi.hkl_cif_as_refln_block(block))
    np.testing.assert_array_equal(data.hkl, [[1, 0, 0], [0, 1, 0]])
    np.testing.assert_allclose(data.fo2, [10.5, 3.0])
    np.testing.assert_allclose(data.sigma, [0.5, 0.3])
    assert data.fc2 is None


def test_olex2_cif_reflections_carry_the_calculated_intensities():
    cif = (
        "data_x\nloop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n"
        "_refln_F_squared_calc\n_refln_F_squared_meas\n_refln_F_squared_sigma\n"
        "1 0 0 9.5 10.5 0.5\n0 1 0 3.5 ? 0.3\n0 0 1 4.5 5.0 0.2\n"
    )
    data = refln_reflections(gemmi.hkl_cif_as_refln_block(gemmi.cif.read_string(cif)[0]))
    np.testing.assert_array_equal(data.hkl, [[1, 0, 0], [0, 0, 1]])
    np.testing.assert_allclose(data.fo2, [10.5, 5.0])
    np.testing.assert_allclose(data.fc2, [9.5, 4.5])


def test_plus_includes_are_read_next_to_the_file_and_in_place(tmp_path):
    (tmp_path / "restraints.inc").write_text("SIMU 0.04\nDELU\n")
    path = tmp_path / "t.ins"
    path.write_text(INS.replace("HKLF 4", "+restraints.inc\nHKLF 4"))
    s = read_shelx(path)
    keys = [card.key for card in s.undecoded]
    assert keys[keys.index("SIMU") : keys.index("SIMU") + 2] == ["SIMU", "DELU"]
    assert [card.key for card in s.undecoded if card.included] == ["SIMU", "DELU"]


def test_held_adps_decode_both_conventions(tmp_path):
    shelx_style = INS.replace(
        "0.01126  0.02000 =\n 0.01500  0.00000  0.00300  0.00000",
        "10.01126 10.02000 =\n 10.01500 9.60000 10.00300 10.00000",
    )
    olex2_style = shelx_style.replace("9.60000", "-10.40000")
    for text in (shelx_style, olex2_style):
        (tmp_path / "x.ins").write_text(text)
        o2 = [a for a in read_shelx(tmp_path / "x.ins").atoms if a.label == "O2"][0]
        assert o2.adp_fixed and o2.aniso[1, 2] == pytest.approx(-0.4)  # U23
        assert o2.aniso[0, 0] == pytest.approx(0.01126)


def test_free_variable_codes_scale_coordinates_and_displacement_parameters():
    s = parse_shelx(
        INS.replace(
            "0.40000  0.10000  0.60000  21.00000  0.02000",
            "20.50000  0.10000  0.60000  21.00000  20.04000",
        )
    )
    c2 = [a for a in s.atoms if a.label == "C2"][0]
    assert c2.frac[0] == pytest.approx(0.5 * 0.65)
    assert c2.uiso == pytest.approx(0.04 * 0.65)


def test_free_variable_beyond_fvar_is_an_error():
    with pytest.raises(InputError, match="free variable 3 is used but FVAR lists 2"):
        parse_shelx(INS.replace("0.40000  0.10000  0.60000", "30.50000  0.10000  0.60000"))
    with pytest.raises(InputError, match="free variable 3 is used but FVAR lists 2"):
        parse_shelx(INS.replace("21.00000  0.02000\nPART 2", "31.00000  0.02000\nPART 2"))


def test_configurations_keep_independent_part_blocks():
    """A PART that only shares a free variable (a water shell) is not an alternate conformer."""
    from formfactory.structure.symmetry import configurations

    text = "\n".join(
        [
            "TITL t",
            "CELL 0.71073 20.0 20.0 20.0 90 90 90",
            "ZERR 1 0 0 0 0 0 0",
            "LATT -1",
            "SFAC C O",
            "UNIT 4 2",
            "FVAR 1.0 0.6 0.8",
            "C1 1 0.100000 0.100000 0.100000 11.00000 0.05000",
            "PART 1",
            "C2 1 0.160000 0.100000 0.100000 21.00000 0.05000",
            "PART 2",
            "C3 1 0.165000 0.105000 0.100000 -21.00000 0.05000",  # 0.14 Å from C2: alternate
            "PART 0",
            "PART 3",
            "O1 2 0.600000 0.600000 0.600000 31.00000 0.05000",  # 17 Å away: independent block
            "PART 0",
            "HKLF 4",
            "END",
            "",
        ]
    )
    s = parse_shelx(text)
    conf = configurations(s)
    labels = {k: [s.atoms[i].label for i in v] for k, v in conf.items()}
    assert labels == {"1+3": ["C1", "C2", "O1"], "2+3": ["C1", "C3", "O1"]}
    # every atom is covered exactly by the configurations that may contain it
    assert sorted(i for v in conf.values() for i in v) == [0, 0, 1, 2, 3, 3]

    ordered = parse_shelx(
        text.replace("PART 1\n", "")
        .replace("PART 2\n", "")
        .replace("PART 3\n", "")
        .replace("PART 0\n", "")
    )
    assert configurations(ordered) == {"0": [0, 1, 2, 3]}


@pytest.mark.parametrize("x", [(0.998, 0.028), (0.498, 0.528)])
def test_configurations_separate_alternates_across_a_cell_face(x):
    """Alternates 0.3 Å apart conflict whether or not a cell face lies between them."""
    from formfactory.structure.symmetry import configurations

    s = parse_shelx(
        "\n".join(
            [
                "TITL t",
                "CELL 0.71073 10.0 10.0 10.0 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC C",
                "UNIT 3",
                "FVAR 1.0 0.5",
                "C1 1 0.700000 0.500000 0.500000 11.00000 0.05000",
                "PART 1",
                f"C2 1 {x[0]:.6f} 0.500000 0.500000 21.00000 0.05000",
                "PART 2",
                f"C3 1 {x[1]:.6f} 0.500000 0.500000 -21.00000 0.05000",
                "PART 0",
                "HKLF 4",
                "END",
                "",
            ]
        )
    )
    assert configurations(s) == {"1": [0, 1], "2": [0, 2]}


def test_configurations_pair_rotor_alternates_by_covalent_radii():
    """Two methyl sets 60 degrees apart (1.44 Å between neighbours) are alternates; an oxygen
    block 2.5 Å from them (beyond the radii sum plus 0.4 Å) is independent."""
    from formfactory.structure.symmetry import configurations

    rho, lines = 1.44, []
    for part, offset in ((1, 0.0), (2, 60.0)):
        lines.append(f"PART {part}")
        for k in range(3):
            angle = np.radians(offset + 120.0 * k)
            lines.append(
                f"C{part}{k} 1 {0.5 + rho * np.cos(angle) / 20:.6f} "
                f"{0.5 + rho * np.sin(angle) / 20:.6f} 0.500000 "
                f"{10 * (part + 1) + 1}.00000 0.05000"
            )
    lines += [
        "PART 3",
        "O1 2 0.500000 0.500000 0.600000 31.00000 0.05000",  # 2.46 Å from the C
        "PART 0",
    ]
    text = "\n".join(
        [
            "TITL t",
            "CELL 0.71073 20.0 20.0 20.0 90 90 90",
            "ZERR 1 0 0 0 0 0 0",
            "LATT -1",
            "SFAC C O",
            "UNIT 7 1",
            "FVAR 1.0 0.5 0.5 0.5",
            "C0 1 0.500000 0.500000 0.500000 11.00000 0.05000",
            *lines,
            "HKLF 4",
            "END",
            "",
        ]
    )
    s = parse_shelx(text)
    conf = configurations(s)
    assert set(conf) == {"1+3", "2+3"}
    assert all(len({s.atoms[i].part for i in v} - {0, 3}) == 1 for v in conf.values())


def test_free_format_hkl_is_refused_not_read_as_empty(tmp_path):
    path = tmp_path / "free.hkl"
    path.write_text("1 2 3 10.5 0.3\n2 2 3 11.5 0.3\n0 0 0 0 0\n")
    with pytest.raises(InputError, match="not a fixed-format HKLF 4 file"):
        read_hkl(path)


def test_an_hkl_file_with_text_for_reflections_is_refused_with_its_line(tmp_path):
    path = tmp_path / "cif.hkl"
    path.write_text(
        "   1   2   3  100.00   10.00\n   2   2   3  101.00   10.00\n"
        "_computing_structure_solution     'SHELXT 2014/4 (Sheldrick, 2014)'\n"
    )
    message = (
        "cif.hkl: not a fixed-format HKLF 4 file (3I4, 2F8): line 3, "
        "\"_computing_structure_solution     'SHELXT 2014/4 (Sheldrick, 2014)'\", "
        "is not a reflection"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        read_hkl(path)
    path.write_text("   1   2   3  100.00   10.00\n   2   2   3  1.0.0.0   10.00\n")
    with pytest.raises(InputError, match="line 2, '2   2   3  1.0.0.0   10.00', is not a refl"):
        read_hkl(path)


def test_unknown_element_is_an_input_error():
    with pytest.raises(InputError, match="atom C1: unknown element 'Xx'"):
        parse_shelx(INS.replace("SFAC C H N O", "SFAC Xx H N O"))


def test_configurations_are_maximal_compatible_sets_covering_every_part():
    """PARTs 1, 2 and 3 conflict pairwise and PART 2 also conflicts with PART 4 (as in crambin
    9EWK); PARTs 1 and 4, 1 and 3 and 3 and 4 are compatible."""
    from formfactory.structure.symmetry import configurations

    sites = {1: (1.0, 0.0), 2: (0.0, 0.0), 3: (0.5, 0.8), 4: (-1.8, 0.0)}
    lines = []
    for part, (x, y) in sites.items():
        lines += [
            f"PART {part}",
            f"C{part} 1 {0.5 + x / 20:.6f} {0.5 + y / 20:.6f} 0.500000 "
            f"{10 * (part + 1) + 1}.00000 0.05000",
        ]
    s = parse_shelx(
        "\n".join(
            [
                "TITL t",
                "CELL 0.71073 20.0 20.0 20.0 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC C",
                "UNIT 4",
                "FVAR 1.0 0.5 0.5 0.5 0.5",
                *lines,
                "HKLF 4",
                "END",
                "",
            ]
        )
    )
    conflicts = {frozenset(p) for p in [(1, 2), (1, 3), (2, 3), (2, 4)]}
    conf = configurations(s)
    assert set(conf) == {"1+4", "2", "3+4"}
    sets = [set(map(int, key.split("+"))) for key in conf]
    for chosen in sets:
        assert not any(frozenset(pair) in conflicts for pair in itertools.combinations(chosen, 2))
        assert all(any(frozenset((g, c)) in conflicts for c in chosen) for g in set(sites) - chosen)
    assert set().union(*sets) == set(sites)


def test_write_hkl_keeps_large_intensities_in_their_fields(tmp_path):
    hkl = np.array([[-20, 0, 2], [1, 2, 3]])
    intensity, sigma = np.array([4447876.0, 12.34]), np.array([284216.3, 0.5])
    path = tmp_path / "big.hkl"
    write_hkl(path, hkl, intensity, sigma)
    lines = path.read_text().splitlines()
    assert all(len(line) == 28 for line in lines)
    got = read_hkl(path)
    np.testing.assert_array_equal(got.hkl, hkl)
    np.testing.assert_allclose(got.fo2, intensity, rtol=1e-6)
    np.testing.assert_allclose(got.sigma, sigma, rtol=1e-6)


def test_hkl_batch_numbers_round_trip_and_are_absent_without_the_column(tmp_path):
    hkl = np.array([[1, 2, 3], [4, 5, 6], [7, 8, 9]])
    intensity, sigma = np.array([10.0, 20.0, 30.0]), np.array([1.0, 2.0, 3.0])
    path = tmp_path / "b.hkl"
    write_hkl(path, hkl, intensity, sigma, np.array([1, -1, 1]))
    assert path.read_text().splitlines() == [
        "   1   2   3   10.00    1.00   1",
        "   4   5   6   20.00    2.00  -1",
        "   7   8   9   30.00    3.00   1",
        "   0   0   0    0.00    0.00   0",
    ]
    got = read_hkl(path)
    np.testing.assert_array_equal(got.hkl, hkl)
    np.testing.assert_array_equal(got.batch, [1, -1, 1])
    write_hkl(path, hkl, intensity, sigma)
    assert read_hkl(path).batch is None
    path.write_bytes(b"   1   2   3   10.00    1.00\n   4   5   6   20.00    2.00  -1\n")
    np.testing.assert_array_equal(read_hkl(path).batch, [1, -1])


def test_read_hkl_reads_fixed_fields_of_irregular_lines_up_to_the_zero_line(tmp_path):
    path = tmp_path / "irregular.hkl"
    path.write_bytes(
        b"   1   2   3  100.00   10.00\r\n"
        b" -12 -34  56-1234.56    0.50   1\n"
        b"\n"
        b"1100  -2   0    3.14    0.01\n"
        b"   0   0   0    0.00    0.00\n"
        b"   5   5   5 trailing text after the terminator\n"
    )
    data = read_hkl(path)
    np.testing.assert_array_equal(data.hkl, [[1, 2, 3], [-12, -34, 56], [1100, -2, 0]])
    np.testing.assert_array_equal(data.fo2, [100.0, -1234.56, 3.14])
    np.testing.assert_array_equal(data.sigma, [10.0, 0.5, 0.01])
    path.write_bytes(b"   7   8   9    1.00    2.00")
    assert read_hkl(path).hkl.tolist() == [[7, 8, 9]]


def test_coordinate_codes_decode_both_conventions_and_free_variables():
    for written, frac, code in [
        ("0.60834  0.75000  0.39288", [0.60834, 0.75, 0.39288], (0, 0, 0)),
        ("10.60834 10.75000 10.39288", [0.60834, 0.75, 0.39288], (1, 1, 1)),
        ("9.60834 -10.25000 10.39288", [-0.39166, -0.25, 0.39288], (1, -1, 1)),
        ("7.30000  0.75000  0.39288", [-2.7, 0.75, 0.39288], (1, 0, 0)),
        ("20.60834 0.75000  0.39288", [0.60834 * 0.65, 0.75, 0.39288], (2, 0, 0)),
    ]:
        atom = parse_shelx(INS.replace("0.60834  0.75000  0.39288", written)).atoms[0]
        np.testing.assert_allclose(atom.frac, frac, atol=1e-12)
        assert atom.frac_code == code


def _twin_structure(tmp_path, card, basf=True):
    text = (DATA / "twin.ins").read_text().replace("TWIN -1 0 0 0 -1 0 0 0 1", card)
    if not basf:
        text = text.replace("BASF 0.3\n", "")
    (tmp_path / "t.ins").write_text(text)
    return read_shelx(tmp_path / "t.ins")


def test_the_components_of_a_three_fold_twin_are_the_powers_of_its_law(tmp_path):
    from formfactory.tables.tsc import expand_hkl

    st = _twin_structure(tmp_path, "TWIN 0 1 0 0 0 1 1 0 0 3", basf=False)
    m = np.array([[0, 1, 0], [0, 0, 1], [1, 0, 0]])
    laws, count = twin_laws(st)
    assert count == 3
    assert [law.tolist() for law in laws] == [m.tolist(), (m @ m).tolist()]
    h = np.array([[1, 2, 3]])
    partners = np.vstack([h, h @ m.T, h @ (m @ m).T])
    assert partners.tolist() == [[1, 2, 3], [2, 3, 1], [3, 1, 2]]
    np.testing.assert_array_equal(expand_hkl(st, h), equivalent_hkl(partners, st.operations))


def test_a_negative_number_of_components_adds_the_inverted_ones(tmp_path):
    st = _twin_structure(tmp_path, "TWIN 1 0 0 0 -1 0 0 0 1 -2", basf=False)
    laws = [law.tolist() for law in twin_laws(st)[0]]
    m = np.diag([1, -1, 1])
    assert laws == [m.tolist(), (-np.eye(3, dtype=int)).tolist(), (-m).tolist()]


@pytest.mark.parametrize(
    ("card", "message"),
    [
        ("TWIN 1 0 0 0 -1 0 -0.5 0 -1 2", "^TWIN with a matrix that is not integer$"),
        ("TWIN 1 0 0 0 -1 0 0 0 -1 1", "^TWIN with 1 components$"),
        ("TWIN 1 0 0 0 -1 0 0 0 -1 0", "^TWIN with 0 components$"),
        ("TWIN 1 0 0 0 -1\nTWIN 1 0 0 0 -1", "^TWIN is repeated, which SHELXL refuses$"),
    ],
)
def test_a_twin_the_laws_cannot_be_read_from_is_read_as_written_and_refused_by_twin_laws(
    tmp_path, card, message
):
    from formfactory.core.errors import UnsupportedModel
    from formfactory.tables.tsc import expand_hkl

    st = _twin_structure(tmp_path, card)
    assert st.twin == tuple(tuple(line.split()) for line in card.split("\n"))
    with pytest.raises(UnsupportedModel, match=message):
        twin_laws(st)
    with pytest.raises(UnsupportedModel, match=message):
        expand_hkl(st, np.array([[1, 2, 3]]))


def test_write_hkl_never_writes_a_positive_sigma_as_zero(tmp_path):
    hkl = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]])
    path = tmp_path / "s.hkl"
    write_hkl(path, hkl, np.array([5.0, 5.0, 5.0]), np.array([0.001, 0.0, 0.3]))
    np.testing.assert_allclose(read_hkl(path).sigma, [0.01, 0.0, 0.3])


def test_small_uncertainties_keep_their_relative_precision_through_the_hkl_file(tmp_path):
    from formfactory.structure.shelx import rescale_for_hkl

    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    intensity, sigma = np.array([0.5, 0.02]), np.array([0.0013, 0.0042])
    path = tmp_path / "s.hkl"
    write_hkl(path, hkl, *rescale_for_hkl(intensity, sigma))
    got = read_hkl(path)
    scale = got.sigma[0] / sigma[0]
    np.testing.assert_allclose(got.sigma, sigma * scale, rtol=1e-2)
    np.testing.assert_allclose(got.fo2, intensity * scale, rtol=1e-2)
