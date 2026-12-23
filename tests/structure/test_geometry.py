"""The neighbour search behind riding hydrogens, restraint connectivity and the bond list.

The expected values of ``bonded_pairs``, ``close_pairs`` and ``bond_list`` are stored lists for
glycine and a small cell; those of ``heavy_neighbours`` are the nearest image of each partner,
checked against a brute-force search.
"""

import re

import numpy as np
import pytest
from _alanine import with_atom
from helpers import DATA

from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.fragment import bond_shell, capped_fragment, find_atom
from formfactory.refine.engine.outputs.geometry import bond_list
from formfactory.refine.engine.refinement.terms import close_pairs
from formfactory.structure.constants import COVALENT_RADII
from formfactory.structure.geometry import bonded_pairs, heavy_neighbours, molecule_components
from formfactory.structure.shelx import parse_shelx, read_shelx

GLYCINE = DATA / "m.ins"

# 3.2 x 3.4 x 3.6 A cell: bonds across the cell faces, two PARTs, a water with an H of its own
SMALL_CELL = "\n".join(
    [
        "TITL s",
        "CELL 0.71073 3.2 3.4 3.6 90 95 100",
        "ZERR 1 0 0 0 0 0 0",
        "LATT -1",
        "SFAC C N O S H",
        "UNIT 1 1 2 1 1",
        "FVAR 1",
        "C1 1 0.10 0.20 0.30 11.0 0.02",
        "N1 2 0.35 0.45 0.38 11.0 0.02",
        "S1 4 0.62 0.25 0.62 11.0 0.02",
        "PART 1",
        "O1 3 0.90 0.55 0.10 11.0 0.02",
        "PART 2",
        "O2 3 0.88 0.58 0.12 11.0 0.02",
        "PART 0",
        "RESI 5 HOH",
        "O3 3 0.50 0.90 0.80 11.0 0.02",
        "H1 5 0.10 0.30 0.35 11.0 0.05",
        "HKLF 4",
        "END",
    ]
)

EXPECTED = {
    "glycine": {
        "heavy": [
            [(9, (0, 0, 0))],
            [(9, (0, 0, 0))],
            [(6, (0, 0, 0))],
            [(2, (0, 0, 0))],
            [(2, (0, 0, 0))],
            [(2, (0, 0, 0))],
            [(2, (0, 0, 0)), (9, (0, 0, 0))],
            [(6, (0, 0, 0))],
            [(6, (0, 0, 0))],
            [(0, (0, 0, 0)), (1, (0, 0, 0)), (6, (0, 0, 0))],
        ],
        "one_two": [[0, 9], [1, 9], [2, 3], [2, 4], [2, 5], [2, 6], [6, 7], [6, 8], [6, 9]],
        "one_three": [
            [0, 1],
            [0, 6],
            [1, 6],
            [2, 7],
            [2, 8],
            [2, 9],
            [3, 4],
            [3, 5],
            [3, 6],
            [4, 5],
            [4, 6],
            [5, 6],
            [7, 8],
            [7, 9],
            [8, 9],
        ],
        "n_bonds": [1, 1, 4, 1, 1, 1, 4, 1, 1, 3],
        "close": 43,
        "bonds": [
            (0, 9, 0, (0, 0, 0)),
            (1, 9, 0, (0, 0, 0)),
            (2, 5, 0, (0, 0, 0)),
            (2, 4, 0, (0, 0, 0)),
            (2, 3, 0, (0, 0, 0)),
            (2, 6, 0, (0, 0, 0)),
            (6, 8, 0, (0, 0, 0)),
            (6, 7, 0, (0, 0, 0)),
            (6, 9, 0, (0, 0, 0)),
        ],
        "all_bonds": 18,
    },
    "small cell": {
        "heavy": [
            [(1, (0, 0, 0)), (2, (0, 0, 0)), (3, (-1, 0, 0)), (4, (-1, 0, 0))],
            [(0, (0, 0, 0)), (2, (0, 0, 0)), (3, (-1, 0, 0)), (4, (-1, 0, 0))],
            [(0, (0, 0, 0)), (1, (0, 0, 0)), (3, (0, 0, 1)), (4, (0, 0, 1)), (5, (0, -1, 0))],
            [(0, (1, 0, 0)), (1, (1, 0, 0)), (2, (0, 0, -1))],
            [(0, (1, 0, 0)), (1, (1, 0, 0)), (2, (0, 0, -1))],
            [(2, (0, 1, 0))],
            [(0, (0, 0, 0)), (1, (0, 0, 0)), (3, (-1, 0, 0))],
        ],
        "one_two": [[0, 1], [0, 2], [0, 3], [0, 4], [1, 2], [1, 3], [1, 4], [2, 3], [2, 4]],
        "one_three": [],
        "n_bonds": [4, 4, 4, 3, 3, 0, 0],
        "close": 10,
        "bonds": [
            (0, 6, 0, (0, 0, 0)),
            (0, 1, 0, (0, 0, 0)),
            (0, 3, 0, (-1, 0, 0)),
            (0, 4, 0, (-1, 0, 0)),
            (0, 2, 0, (0, 0, 0)),
            (0, 2, 0, (-1, 0, 0)),
            (1, 6, 0, (0, 0, 0)),
            (1, 2, 0, (0, 0, 0)),
            (1, 3, 0, (-1, 0, 0)),
            (2, 5, 0, (0, -1, 0)),
            (2, 3, 0, (0, 0, 1)),
        ],
        "all_bonds": 22,
    },
}


@pytest.mark.parametrize("name", EXPECTED)
def test_the_neighbour_finders_give_the_listed_neighbours(name):
    structure = read_shelx(GLYCINE) if name == "glycine" else parse_shelx(SMALL_CELL)
    expected = EXPECTED[name]
    atoms = np.arange(len(structure.atoms))
    to_lattice = np.linalg.inv(structure.cell)

    heavy = [
        sorted((j, tuple(int(x) for x in np.round(shift @ to_lattice))) for j, shift in found)
        for found in heavy_neighbours(structure)
    ]
    assert heavy == expected["heavy"]

    one_two, one_three, n_bonds = bonded_pairs(structure, atoms)
    assert one_two.tolist() == expected["one_two"]
    assert one_three.tolist() == expected["one_three"]
    assert n_bonds.tolist() == expected["n_bonds"]

    assert len(close_pairs(structure, atoms, 3.0)) == expected["close"]

    bonds = [(i, j, s, tuple(n.tolist())) for i, j, s, n, _ in bond_list(structure)]
    assert bonds == expected["bonds"]
    assert len(bond_list(structure, unique=False)) == expected["all_bonds"]


def test_heavy_neighbours_picks_the_nearest_image_in_a_skewed_cell():
    # b = (4.5, 2, 0) A: C2 lies 0.6 a + 0.52 b from C1, so rounding the fractional difference
    # gives the image 4.3 A away, while the image 1.09 A away is C2 - a
    structure = parse_shelx(
        "\n".join(
            [
                "TITL t",
                "CELL 0.71073 5 4.92443 5 90 90 23.9625",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC C",
                "UNIT 2",
                "FVAR 1",
                "C1 1 0.10 0.10 0.50 11.0 0.02",
                "C2 1 0.70 0.62 0.50 11.0 0.02",
                "HKLF 4",
                "END",
            ]
        )
    )
    to_lattice = np.linalg.inv(structure.cell)
    found = heavy_neighbours(structure)
    assert [
        [(j, tuple(np.round(shift @ to_lattice).astype(int))) for j, shift in atom]
        for atom in found
    ] == [[(1, (-1, 0, 0))], [(0, (1, 0, 0))]]
    x = np.array([a.frac for a in structure.atoms]) @ structure.cell
    assert np.linalg.norm(x[1] + found[0][0][1] - x[0]) == pytest.approx(1.09, abs=1e-2)


def test_bonds_to_two_images_of_one_atom_are_both_listed(tmp_path):
    # a metal on the inversion centre bonded to O and to its inversion image, P-1
    ins = (
        "TITL m\nCELL 0.71073 6 6 6 90 90 90\nLATT 1\nSFAC O CU\nUNIT 2 1\n"
        "CU1 2 0.0 0.0 0.0 10.5 0.02\nO1 1 0.33 0.0 0.0 11.0 0.02\nHKLF 4\nEND\n"
    )
    (tmp_path / "m.ins").write_text(ins)
    bonds = bond_list(read_shelx(tmp_path / "m.ins"))
    cu_o = [b for b in bonds if {b[0], b[1]} == {0, 1}]
    assert len(cu_o) == 2 and abs(cu_o[0][4] - cu_o[1][4]) < 1e-9


def test_bond_list_has_every_pair_within_the_covalent_cutoff():
    structure = read_shelx(GLYCINE)
    cell = np.asarray(structure.cell)
    frac = np.array([a.frac for a in structure.atoms])
    radius = np.array([COVALENT_RADII.get(a.element.upper(), 0.8) for a in structure.atoms])
    expected = set()
    for s, (rot, trans) in enumerate(structure.operations):
        images = frac @ np.asarray(rot, dtype=float).T + np.asarray(trans, dtype=float)
        for n in np.ndindex(3, 3, 3):
            shift = np.array(n) - 1
            d = np.linalg.norm((images[None] + shift - frac[:, None]) @ cell, axis=2)
            for i, j in zip(
                *np.nonzero((d < radius[:, None] + radius + 0.4) & (d >= 0.1)), strict=True
            ):
                expected.add((int(i), int(j), s, tuple(shift)))
    bonds = bond_list(structure, unique=False)
    assert {(i, j, s, tuple(n)) for i, j, s, n, _ in bonds} == expected
    assert len(bonds) == len(expected) > 0


def test_bond_list_does_not_depend_on_the_cell_of_each_atom():
    structure = read_shelx(GLYCINE)
    cell = np.asarray(structure.cell)
    frac = np.array([a.frac for a in structure.atoms])
    moved = frac + np.random.default_rng(0).integers(-2, 3, frac.shape)
    reference = sorted((i, j, round(d, 4)) for i, j, _, _, d in bond_list(structure))
    bonds = bond_list(structure, moved)
    assert sorted((i, j, round(d, 4)) for i, j, _, _, d in bonds) == reference
    for i, j, s, n, d in bonds:
        rot, trans = structure.operations[s]
        image = np.asarray(rot, dtype=float) @ moved[j] + trans + n
        assert np.linalg.norm((image - moved[i]) @ cell) == pytest.approx(d)


def _molecules_text(*atoms):
    return "\n".join(
        [
            "TITL m",
            "CELL 0.71073 20 20 20 90 90 90",
            "ZERR 1 0 0 0 0 0 0",
            "LATT -1",
            "SFAC C O",
            "UNIT 4 2",
            "FVAR 1 0.5",
            *atoms,
            "HKLF 4",
            "END",
        ]
    )


def test_molecules_are_joined_across_the_cell_faces_with_contiguous_positions():
    structure = parse_shelx(
        _molecules_text(
            "C1 1 0.960 0.500 0.500 11.0 0.02",
            "C2 1 0.035 0.500 0.500 11.0 0.02",
            "C3 1 0.110 0.500 0.500 11.0 0.02",
            "O1 2 0.500 0.100 0.100 11.0 0.02",
        )
    )
    (chain, chain_xyz), (water, water_xyz) = molecule_components(structure)
    assert chain == [0, 1, 2] and water == [3]
    np.testing.assert_allclose(np.linalg.norm(np.diff(chain_xyz, axis=0), axis=1), 1.5, atol=1e-9)
    np.testing.assert_allclose(chain_xyz[0], structure.frac[0] @ structure.cell.matrix)
    np.testing.assert_allclose(water_xyz, structure.frac[3:] @ structure.cell.matrix)


def test_alternate_conformers_of_different_parts_do_not_join_one_molecule():
    structure = parse_shelx(
        _molecules_text(
            "PART 1",
            "O1 2 0.500 0.100 0.100 21.0 0.02",
            "PART 2",
            "O2 2 0.500 0.120 0.100 -21.0 0.02",
            "PART 0",
            "C1 1 0.200 0.200 0.200 11.0 0.02",
            "O3 2 0.275 0.200 0.200 11.0 0.02",
        )
    )
    assert [indices for indices, _ in molecule_components(structure)] == [[0], [1], [2, 3]]


def test_special_positions_list_the_operations_that_fix_an_atom():
    from formfactory.structure.geometry import special_positions

    # P2_1/m: the mirror y -> 1/2 - y fixes the atom at y = 1/4
    structure = parse_shelx(
        "\n".join(
            [
                "TITL s",
                "CELL 0.71073 8.2 6.3 12.8 90 106.8 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT 1",
                "SYMM -X,0.5+Y,-Z",
                "SFAC C",
                "UNIT 2",
                "FVAR 1",
                "C1 1 0.300 0.250 0.600 11.0 0.02",
                "C2 1 0.100 0.200 0.300 11.0 0.02",
                "HKLF 4",
                "END",
            ]
        )
    )
    found = special_positions(structure)
    assert list(found) == [0]
    cell = structure.cell.matrix
    for (rot_cart, trans_cart), op in zip(found[0], [0, 3], strict=True):
        rot, trans = structure.operations[op]
        np.testing.assert_allclose(rot_cart, cell.T @ rot @ np.linalg.inv(cell.T), atol=1e-12)
        image = np.linalg.solve(cell.T, rot_cart @ (structure.frac[0] @ cell) + trans_cart)
        np.testing.assert_allclose(image, structure.frac[0], atol=1e-12)


def test_special_positions_of_a_negative_part_atom_need_an_exact_fit():
    from formfactory.structure.geometry import special_positions

    def found(part, y):
        return special_positions(
            parse_shelx(
                "\n".join(
                    [
                        "TITL s",
                        "CELL 0.71073 8.2 6.3 12.8 90 106.8 90",
                        "ZERR 1 0 0 0 0 0 0",
                        "LATT 1",
                        "SYMM -X,0.5+Y,-Z",
                        "SFAC C",
                        "UNIT 2",
                        "FVAR 1",
                        f"PART {part}",
                        f"C1 1 0.300 {y} 0.600 11.0 0.02",
                        "PART 0",
                        "HKLF 4",
                        "END",
                    ]
                )
            )
        )

    assert list(found(-1, 0.25)) == [0]
    assert found(-1, 0.25 + 0.05 / 6.3) == {}
    assert list(found(1, 0.25 + 0.05 / 6.3)) == [0]
    assert list(found(0, 0.25 + 0.05 / 6.3)) == [0]


def test_special_positions_use_the_shelxl_tolerance_of_0_2_angstrom_to_the_image():
    from formfactory.structure.geometry import special_positions

    def found(gap):
        # the mirror y -> 1/2 - y puts the image 2 gap away from the atom
        return special_positions(
            parse_shelx(
                "\n".join(
                    [
                        "TITL s",
                        "CELL 0.71073 8.2 6.3 12.8 90 106.8 90",
                        "ZERR 1 0 0 0 0 0 0",
                        "LATT 1",
                        "SYMM -X,0.5+Y,-Z",
                        "SFAC C",
                        "UNIT 2",
                        "FVAR 1",
                        f"C1 1 0.300 {0.25 + gap / 6.3} 0.600 11.0 0.02",
                        "HKLF 4",
                        "END",
                    ]
                )
            )
        )

    assert list(found(0.095)) == [0]
    assert found(0.105) == {}


@pytest.mark.parametrize(
    ("symm", "cell", "xyz", "u_shelxl"),
    [
        (
            ["-Y,X-Y,Z", "-X+Y,-X,Z"],
            "6 6 8 90 90 120",
            "0 0 0.3",
            [0.021, 0.021, 0.027, 0, 0, 0.0105],
        ),
        (
            ["-Y,X-Y,Z", "-X+Y,-X,Z", "Y,X,-Z", "X-Y,-Y,-Z", "-X,-X+Y,-Z"],
            "6 6 8 90 90 120",
            "0.3 0 0",
            [0.021, 0.023, 0.027, 0.0031, 0.00155, 0.0115],
        ),
        (
            ["-X,-Y,Z", "-Y,X,Z", "Y,-X,Z", "-X,Y,-Z", "X,-Y,-Z", "Y,X,-Z", "-Y,-X,-Z"],
            "6 6 8 90 90 90",
            "0.2 0.2 0",
            [0.021, 0.021, 0.027, 0.0031, -0.0031, 0.0053],
        ),
        (
            [
                "-X,-Y,Z",
                "-X,Y,-Z",
                "X,-Y,-Z",
                "Z,X,Y",
                "Z,-X,-Y",
                "-Z,-X,Y",
                "-Z,X,-Y",
                "Y,Z,X",
                "-Y,Z,-X",
                "Y,-Z,-X",
                "-Y,-Z,X",
            ],
            "7 7 7 90 90 90",
            "0.2 -0.2 -0.2",
            [0.021, 0.021, 0.021, 0.0031, -0.0031, -0.0031],
        ),
    ],
)
def test_u_on_a_special_position_keeps_the_components_shelxl_keeps(symm, cell, xyz, u_shelxl):
    """SHELXL 2025/1 lists U11 U22 U33 U23 U13 U12 of an atom on a three-fold axis (P3), a
    two-fold axis along a (P321), along [110] (P422) and a three-fold axis along [1-1-1] (P23),
    given 0.021 0.023 0.027 0.0031 0.0047 0.0053, as ``u_shelxl``."""
    from formfactory.structure.cell import adp_cartesian_to_cif, adp_cif_to_cartesian
    from formfactory.structure.geometry import site_u_projection, special_positions

    structure = parse_shelx(
        "\n".join(
            [
                "TITL s",
                f"CELL 0.71073 {cell}",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                *[f"SYMM {s}" for s in symm],
                "SFAC C",
                "UNIT 1",
                "FVAR 1",
                f"C1 1 {xyz} 11 0.021 0.023 0.027 0.0031 0.0047 0.0053",
                "HKLF 4",
                "END",
            ]
        )
    )
    u = adp_cif_to_cartesian(structure.atoms[0].aniso, structure.cell)
    six = (
        site_u_projection(structure, special_positions(structure)[0])
        @ u[[0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    )
    pairs = [(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]
    tensor = np.zeros((3, 3))
    for value, (i, j) in zip(six, pairs, strict=True):
        tensor[i, j] = tensor[j, i] = value
    cif = adp_cartesian_to_cif(tensor, structure.cell)
    np.testing.assert_allclose(cif[[0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]], u_shelxl, atol=1e-12)


def test_bare_oxygens_finds_unbonded_o_across_the_cell_face():
    from formfactory.structure.geometry import bare_oxygens

    cell = 6.0 * np.eye(3)
    numbers = np.array([8, 1, 1, 8, 6, 8])
    # water 0 straddles the x face (its H one image away), O 3 is bare, O 5 is a carbonyl O
    positions = np.array(
        [
            [0.1, 1.0, 1.0],
            [5.4, 1.0, 1.0],
            [5.5, 1.6, 1.0],
            [3.0, 3.0, 3.0],
            [3.0, 5.0, 1.0],
            [3.0, 5.0, 2.23],
        ]
    )
    np.testing.assert_array_equal(
        bare_oxygens(numbers, positions, cell), [False, False, False, True, False, False]
    )
    np.testing.assert_array_equal(
        bare_oxygens(numbers, positions, None), [True, False, False, True, False, False]
    )


def test_a_cut_bond_gets_one_hydrogen_cap_at_the_scaled_bond_length():
    """The carboxyl of glycine cut from C7: its own atoms, then one H on C10 along the C10-C7 bond,
    at ``d(C10, C7) (r_C + r_H) / (r_C + r_C)``."""
    st = read_shelx(GLYCINE)
    atoms = [find_atom(st, label) for label in ("O1", "O2", "C10")]
    fragment = capped_fragment(st, atoms)
    assert fragment.indices == sorted(atoms)
    assert fragment.numbers.tolist() == [8, 8, 6, 1]
    c10, c7 = (st.atoms[find_atom(st, label)].frac for label in ("C10", "C7"))
    d = c7 - c10
    bond = (d - np.round(d)) @ st.cell.matrix
    cap = fragment.positions[3] - fragment.positions[fragment.indices.index(find_atom(st, "C10"))]
    scale = (COVALENT_RADII["C"] + COVALENT_RADII["H"]) / (2 * COVALENT_RADII["C"])
    np.testing.assert_allclose(cap, bond * scale, atol=1e-12)
    assert 1.0 < np.linalg.norm(cap) < 1.2


def test_the_fragment_keeps_the_bond_lengths_of_the_structure():
    st = read_shelx(GLYCINE)
    fragment = capped_fragment(st, [find_atom(st, label) for label in ("O1", "O2", "C10")])
    c10 = fragment.indices.index(find_atom(st, "C10"))
    for label in ("O1", "O2"):
        k = fragment.indices.index(find_atom(st, label))
        d = st.atoms[find_atom(st, label)].frac - st.atoms[find_atom(st, "C10")].frac
        expected = np.linalg.norm((d - np.round(d)) @ st.cell.matrix)
        np.testing.assert_allclose(
            np.linalg.norm(fragment.positions[k] - fragment.positions[c10]), expected, atol=1e-12
        )


def test_every_atom_of_a_one_molecule_crystal_is_a_fragment_without_caps():
    st = read_shelx(GLYCINE)
    heavy = [i for i, a in enumerate(st.atoms) if a.atomic_number > 1]
    fragment = capped_fragment(st, heavy)
    assert fragment.indices == list(range(len(st.atoms)))
    assert fragment.numbers.tolist() == st.numbers.tolist()
    [(_, positions)] = molecule_components(st)
    np.testing.assert_allclose(fragment.positions, positions, atol=1e-12)


def test_a_bond_shell_adds_the_heavy_atoms_within_that_many_bonds():
    st = read_shelx(GLYCINE)
    c7 = find_atom(st, "C7")
    assert bond_shell(st, c7, 0) == [c7]
    assert bond_shell(st, c7, 1) == sorted(find_atom(st, x) for x in ("C7", "N3", "C10"))
    second = ("C7", "N3", "C10", "O1", "O2")
    assert bond_shell(st, c7, 2) == sorted(find_atom(st, x) for x in second)


def test_atoms_are_named_by_label_or_label_and_residue_number():
    waters = (
        "RESI HOH 7\nO1 1 0.50 0.50 0.50 11.0 0.02\nRESI HOH 8\nO1 1 0.60 0.60 0.60 11.0 0.02\n"
    )
    text = GLYCINE.read_text().replace("HKLF", waters + "HKLF", 1)
    st = parse_shelx(text)
    assert st.atoms[find_atom(st, "o1_7")].residue == "HOH_7"
    assert st.atoms[find_atom(st, "O1_8")].residue == "HOH_8"
    assert find_atom(st, "C7") == [a.label for a in st.atoms].index("C7")
    with pytest.raises(
        InputError,
        match=re.escape("fragment: 3 atoms are called O1; name the residue as LABEL_RESNUMBER"),
    ):
        find_atom(st, "O1")
    with pytest.raises(InputError, match=re.escape("fragment: no atom O1_9")):
        find_atom(st, "O1_9")


def test_a_fragment_refuses_disordered_atoms_and_pieces_that_are_not_bonded():
    st = read_shelx(GLYCINE)
    o1, n3 = find_atom(st, "O1"), find_atom(st, "N3")
    with pytest.raises(InputError, match=re.escape("the fragment is not one bonded molecule")):
        capped_fragment(st, [o1, n3])
    with pytest.raises(
        InputError, match=re.escape("fragment atoms must not be disordered (PART 0)")
    ):
        capped_fragment(with_atom(st, o1, part=1), [o1])


def test_hydrogen_of_the_second_conformer_neither_joins_nor_is_capped():
    st = read_shelx(GLYCINE)
    h8 = find_atom(st, "H8")
    base = capped_fragment(st, [find_atom(st, "C7")])
    other = capped_fragment(with_atom(st, h8, part=2), [find_atom(st, "C7")])
    assert h8 in base.indices and h8 not in other.indices
    assert len(other.indices) == len(base.indices) - 1
    assert len(other.numbers) - len(other.indices) == len(base.numbers) - len(base.indices)


def test_bare_oxygen_follows_the_covalent_radius_sum_plus_a_margin():
    from formfactory.structure.geometry import bare_oxygens

    numbers = np.array([8, 30, 8, 8, 8])
    # O0 is 2.0 Å from Zn, O2 isolated, O3 and O4 hydrogen-bonded waters 2.8 Å apart
    positions = np.array(
        [[0.0, 0.0, 0.0], [2.0, 0.0, 0.0], [20.0, 0.0, 0.0], [0.0, 20.0, 0.0], [2.8, 20.0, 0.0]]
    )
    np.testing.assert_array_equal(
        bare_oxygens(numbers, positions, None), [False, False, True, True, True]
    )


def _negative_part_text(cell, symm, *atoms):
    return "\n".join(
        [
            "TITL n",
            f"CELL 0.71073 {cell}",
            "ZERR 1 0 0 0 0 0 0",
            *symm,
            "SFAC C H O S",
            "UNIT 4 4 4 4",
            "FVAR 1",
            *atoms,
            "PART 0",
            "HKLF 4",
            "END",
        ]
    )


def _closest(structure, cell, pairs):
    """Shortest periodic distance among the cell images ``pairs`` of ``(image, image)``, Å."""
    lattice = structure.cell.matrix
    gap = (cell.positions[pairs[:, 0]] - cell.positions[pairs[:, 1]]) @ structure.cell.inverse
    return np.linalg.norm((gap - np.round(gap)) @ lattice, axis=1).min()


def test_the_image_of_a_negative_part_group_across_an_inversion_centre_leaves_its_cell():
    from formfactory.structure.geometry import cell_system

    # P-1, an ethane-like C1-C2 group of PART -1 next to the centre: C1' is 1.19 Å from C1
    structure = parse_shelx(
        _negative_part_text(
            "8 9 10 90 90 90",
            ["LATT 1"],
            "O1 3 0.30 0.30 0.30 11.0 0.02",
            "PART -1",
            "C1 1 0.07 0.02 0.01 10.5 0.03",
            "C2 1 0.13 0.12 0.09 10.5 0.03",
        )
    )
    cell = cell_system(structure, [0, 1, 2])
    assert [structure.atoms[i].label for i in cell.owner] == ["O1", "O1", "C1", "C2"]
    np.testing.assert_allclose(cell.positions[cell.first], structure.frac @ structure.cell.matrix)
    others = np.array([(i, j) for i in range(4) for j in range(i) if {i, j} != {2, 3}])
    assert _closest(structure, cell, others) > 2 * COVALENT_RADII["C"] + 0.4
    assert not [b for b in bond_list(structure) if b[2]]


def test_a_negative_part_group_on_a_twofold_axis_keeps_its_identity_image_only():
    from formfactory.structure.geometry import cell_system

    # P2: C0 on the axis, C1 and C2 off it; the image of C1 is 1.44 Å from C1
    structure = parse_shelx(
        _negative_part_text(
            "8 9 10 90 90 90",
            ["LATT -1", "SYMM -X,Y,-Z"],
            "O1 3 0.30 0.30 0.30 11.0 0.02",
            "PART -1",
            "C0 1 0.00 0.25 0.00 10.5 0.03",
            "C1 1 0.05 0.30 0.06 10.5 0.03",
            "C2 1 0.15 0.35 0.14 10.5 0.03",
        )
    )
    cell = cell_system(structure, [0, 1, 2, 3])
    assert [structure.atoms[i].label for i in cell.owner] == ["O1", "O1", "C0", "C1", "C2"]
    np.testing.assert_array_equal(cell.first, [0, 2, 3, 4])


def test_a_split_proton_across_a_symmetric_hydrogen_bond_is_once_in_the_cell():
    from formfactory.structure.geometry import cell_system

    # P-1, O1...O1' 2.4 Å through the centre, a half H of PART -1 on either side of it
    structure = parse_shelx(
        _negative_part_text(
            "10 10 10 90 90 90",
            ["LATT 1"],
            "O1 3 0.12 0.00 0.00 11.0 0.02",
            "PART -1",
            "H1 2 0.025 0.01 0.00 10.5 0.03",
        )
    )
    cell = cell_system(structure, [0, 1])
    assert (cell.numbers == 1).sum() == 1
    assert len(cell.owner) == 3


def test_a_full_occupancy_neighbour_of_a_negative_part_atom_keeps_its_image():
    from formfactory.structure.geometry import cell_system

    # P2: S1 (half) sits 0.8 Å off the axis, its image is its alternate; C1 (full) bonds to both
    structure = parse_shelx(
        _negative_part_text(
            "8 9 10 90 90 90",
            ["LATT -1", "SYMM -X,Y,-Z"],
            "PART -1",
            "S1 4 0.05 0.30 0.00 10.5 0.03",
            "C1 1 0.00 0.30 0.17 11.0 0.03",
        )
    )
    cell = cell_system(structure, [0, 1])
    assert [structure.atoms[i].label for i in cell.owner] == ["S1", "C1", "C1"]


def test_a_negative_part_that_only_suppresses_bonds_leaves_the_cell_as_it_is():
    from formfactory.structure.geometry import cell_system

    def cell(part):
        return cell_system(
            parse_shelx(
                _negative_part_text(
                    "8 9 10 90 90 90",
                    ["LATT 1"],
                    "O1 3 0.30 0.30 0.30 11.0 0.02",
                    f"PART {part}",
                    "C1 1 0.20 0.22 0.11 10.5 0.03",
                    "C2 1 0.26 0.32 0.19 10.5 0.03",
                )
            ),
            [0, 1, 2],
        )

    for want, got in zip(cell(0), cell(-1), strict=True):
        np.testing.assert_array_equal(got, want)
    assert len(cell(-1).owner) == 6


def _inversion_centre_text(*atoms):
    # P2_1/c, the inversion centre at the origin
    return _negative_part_text("7 8 9 90 105 90", ["LATT 1", "SYMM -X,1/2+Y,1/2-Z"], *atoms)


def test_an_atom_near_an_inversion_centre_is_in_the_cell_as_on_it():
    from formfactory.structure.geometry import cell_system

    # O1 0.06 Å off the centre, its image 0.12 Å from it: on the site, as SHELXL has it
    near, on = (
        cell_system(
            parse_shelx(
                _inversion_centre_text(f"O1 3 {x:.6f} 0 0 11.0 0.02", "C1 1 0.3 0.3 0.3 11.0 0.02")
            ),
            [0, 1],
        )
        for x in (0.06 / 7, 0.0)
    )
    assert list(near.owner).count(0) == 2
    for got, want in zip(near, on, strict=True):
        np.testing.assert_allclose(got, want, atol=1e-12)


def test_a_negative_part_atom_near_an_inversion_centre_keeps_one_image_of_two_halves():
    from formfactory.structure.geometry import cell_system

    # a half O1 of PART -1 0.06 Å off the centre: its image is its alternate
    structure = parse_shelx(
        _inversion_centre_text(
            "C1 1 0.3 0.3 0.3 11.0 0.02", "PART -1", f"O1 3 {0.06 / 7:.6f} 0 0 10.5 0.02"
        )
    )
    cell = cell_system(structure, [0, 1])
    assert list(cell.owner).count(1) == 2
    np.testing.assert_allclose(
        cell.positions[cell.first[1]], structure.frac[1] @ structure.cell.matrix
    )
