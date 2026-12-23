"""Space-group operations and the integer code of a Miller index."""

import numpy as np
import pytest

from formfactory.structure.cell import Cell
from formfactory.structure.symmetry import SymOps, hkl_code, hkl_from_code, parse_symop


def _indices():
    edge = np.array(
        [
            -(2**20),
            -(2**20) + 1,
            -2049,
            -1025,
            -1024,
            -513,
            -1,
            0,
            1,
            512,
            1023,
            1024,
            2048,
            2**20 - 1,
        ]
    )
    grid = np.stack(np.meshgrid(edge, edge, edge, indexing="ij"), axis=-1).reshape(-1, 3)
    random = np.random.default_rng(0).integers(-(2**20), 2**20, size=(20000, 3))
    return np.unique(np.concatenate([grid, random]), axis=0)


def test_the_code_is_injective_and_ordered_like_the_index():
    hkl = _indices()
    codes = hkl_code(hkl)
    assert codes.dtype == np.int64
    assert np.array_equal(np.argsort(codes), np.lexsort(hkl.T[::-1]))
    assert len(np.unique(codes)) == len(hkl)


def test_the_code_round_trips_and_does_not_overflow_32_bit_input():
    hkl = _indices()
    assert np.array_equal(hkl_from_code(hkl_code(hkl)), hkl)
    corner = np.full((1, 3), 2**20 - 1, dtype=np.int32)
    assert hkl_code(corner)[0] == np.iinfo(np.int64).max
    assert np.array_equal(hkl_from_code(hkl_code(corner)), corner)


def test_symops_iterate_as_rotation_translation_pairs():
    pairs = [(np.eye(3), np.zeros(3)), parse_symop("-X,0.5+Y,-Z")]
    ops = SymOps.from_pairs(pairs)
    assert len(ops) == 2 and ops.rot.dtype.kind == "i"
    for (rot, trans), (rot0, trans0) in zip(ops, pairs, strict=True):
        np.testing.assert_array_equal(rot, rot0)
        np.testing.assert_array_equal(trans, trans0)


def test_from_shelx_adds_inversion_then_centring():
    ops = SymOps.from_shelx(-4, ["-X,0.5+Y,-Z"])
    assert len(ops) == 8
    assert {tuple(t) for t in ops.trans[:4]} == {
        (0, 0, 0),
        (0, 0.5, 0.5),
        (0.5, 0, 0.5),
        (0.5, 0.5, 0),
    }
    assert len(SymOps.from_shelx(1, ["-X,0.5+Y,-Z"])) == 4


def test_the_orbit_key_follows_h_times_the_rotation_for_a_non_symmetric_matrix():
    # 3-fold about c in the hexagonal basis: R^T is not in the group, so a transposed
    # action would give another orbit
    three = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    ops = SymOps.from_pairs([(np.linalg.matrix_power(three, k), np.zeros(3)) for k in range(3)])
    h = np.array([[2, 1, 3], [1, 0, 1]])
    orbit = [h @ np.linalg.matrix_power(three, k) for k in range(3)]
    assert (ops.orbit_key(h) == np.max([hkl_code(o) for o in orbit], axis=0)).all()
    assert np.array_equal(
        ops.orbit_key(np.array([[2, 1, 3]])), ops.orbit_key(np.array([orbit[1][0]]))
    )
    assert ops.orbit_key(h[:1]) != ops.orbit_key(h[:1] @ three.T)


def test_the_orbit_key_uses_the_point_group_and_the_inversion_only_in_the_laue_group():
    """In 2/m, (h k l) is equivalent to (-h k -l) and the Friedel pairs, not to (h k -l)."""
    ops = SymOps.from_pairs([(np.eye(3), np.zeros(3)), parse_symop("-X,0.5+Y,-Z")])
    h = np.array([[1, 2, 3], [-1, 2, -3], [-1, -2, -3], [1, -2, 3], [1, 2, -3]])
    laue = ops.laue.orbit_key(h)
    assert len(set(laue[:4])) == 1 and laue[4] != laue[0]
    point = ops.orbit_key(h[:3])
    assert point[0] == point[1] != point[2]


def _expand_cell_loop(cell, ops, fractional, tolerance=1e-3):
    """Each site against the images kept so far, one at a time."""
    inv = np.linalg.inv(cell)
    positions, owner, operation = [], [], []
    first = np.full(len(fractional), -1, dtype=int)
    for i, f0 in enumerate(fractional):
        start = len(positions)
        for j, (rot, trans) in enumerate(ops):
            f = rot @ f0 + trans
            f -= np.floor(f)
            p = f @ cell
            match = None
            for m in range(start, len(positions)):
                d = (p - positions[m]) @ inv
                d -= np.round(d)
                if np.linalg.norm(d @ cell) < tolerance:
                    match = m
                    break
            if match is None:
                match = len(positions)
                positions.append(p)
                owner.append(i)
                operation.append(j)
            if j == 0:
                first[i] = match
    return np.array(positions), np.array(owner), np.array(operation), first


def test_expand_cell_matches_the_site_by_site_loop():
    from formfactory.structure.symmetry import expand_cell

    cell = Cell.from_parameters(9.0, 11.0, 13.0, 90, 104, 90).matrix
    ops = SymOps.from_shelx(-4, ["-X,0.5+Y,-Z", "-X,-Y,Z"])
    rng = np.random.default_rng(3)
    frac = rng.random((30, 3))
    frac[3] = [0.0, 0.0, 0.1]  # on the 2-fold axis along z
    frac[4] = frac[3] + [0.01, 0.0, 0.0]  # an alternate 0.09 A from it, off the axis
    got = expand_cell(cell, ops, frac)
    want = _expand_cell_loop(cell, ops, frac)
    for g, w in zip(got, want, strict=True):
        np.testing.assert_allclose(g, w, atol=1e-12)
    assert all(np.array_equal(g, w) for g, w in zip(got[1:], want[1:], strict=True))
    assert np.bincount(got[1])[3] < len(ops) and np.bincount(got[1])[4] == len(ops)


def test_equivalent_hkl_matches_the_rotation_set_for_a_non_symmetric_rotation():
    from formfactory.structure.symmetry import equivalent_hkl

    three = np.array([[0, -1, 0], [1, -1, 0], [0, 0, 1]])
    ops = SymOps.from_pairs([(np.linalg.matrix_power(three, k), np.zeros(3)) for k in range(3)])
    hkl = np.array([[2, 1, 3], [1, 0, 1], [1100, -20, 7]])
    twin = np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1]])
    out = equivalent_hkl(hkl, ops, twin=twin)
    want = set()
    for h in np.vstack([hkl, np.round(hkl @ twin.T).astype(int)]):
        for k in range(3):
            image = tuple(int(x) for x in h @ np.linalg.matrix_power(three, k))
            want |= {image, tuple(-x for x in image)}
    assert out.tolist() == sorted(map(list, want))


def test_absent_reflections_follow_the_screw_and_centring_translations():
    ops = SymOps.from_shelx(-4, ["-X,0.5+Y,-Z"])
    hkl = np.array([[1, 1, 1], [1, 1, 0], [0, 1, 0], [0, 2, 0], [2, 0, 0]])
    assert ops.absent(hkl).tolist() == [False, True, True, False, False]


P65_SYMM = [
    "-Y, X-Y, 0.66667+Z",
    "-X+Y, -X, 0.33333+Z",
    "-X, -Y, 0.5+Z",
    "Y, -X+Y, 0.16667+Z",
    "X-Y, X, 0.83333+Z",
]


def test_translations_rounded_to_five_decimals_are_the_exact_fractions():
    ops = SymOps.from_shelx(1, P65_SYMM)
    np.testing.assert_array_equal(ops.trans[1:6, 2], np.array([4, 2, 3, 1, 5]) / 6)
    assert parse_symop("x+0.04167,y+0.41667,z+0.1")[1].tolist() == [1 / 24, 5 / 12, 0.1]


def test_the_axis_of_a_rounded_screw_is_absent_only_off_its_period():
    ops = SymOps.from_shelx(1, P65_SYMM)
    on_axis = np.array([[0, 0, n] for n in range(1, 61)])
    assert ops.absent(on_axis).tolist() == [n % 6 != 0 for n in range(1, 61)]


@pytest.mark.parametrize(
    ("latt", "symm", "members", "listed"),
    [
        (1, [], [(-4, 1, 0), (4, -1, 0)], (-4, 1, 0)),
        (1, [], [(-1, 0, 0), (1, 0, 0)], (1, 0, 0)),
        (-1, ["-X,0.5+Y,-Z"], [(-1, -4, 0), (1, -4, 0)], (1, -4, 0)),
        (-1, ["-Y,X-Y,Z", "-X+Y,-X,Z"], [(-1, 1, -4), (0, -1, -4), (1, 0, -4)], (-1, 1, -4)),
        (-1, ["-Y,X-Y,Z", "-X+Y,-X,Z"], [(-2, 1, -4), (1, -2, -4), (1, 1, -4)], (1, 1, -4)),
        (
            -1,
            ["-X,-Y,Z", "-Y,X,Z", "Y,-X,Z"],
            [(-2, -1, -4), (-1, 2, -4), (1, -2, -4), (2, 1, -4)],
            (-1, 2, -4),
        ),
        (
            3,
            ["-Y,X-Y,Z", "-X+Y,-X,Z"],
            [(-2, 1, 0), (-1, -1, 0), (-1, 2, 0), (1, -2, 0), (1, 1, 0), (2, -1, 0)],
            (-1, 2, 0),
        ),
        (
            -1,
            ["0.5+X,0.5-Y,-Z", "-X,0.5+Y,0.5-Z", "0.5-X,-Y,0.5+Z"],
            [(-1, -1, -1), (-1, 1, 1), (1, -1, 1), (1, 1, -1)],
            (-1, 1, 1),
        ),
    ],
)
def test_the_representative_is_the_index_shelxl_lists_a_reflection_under(
    latt, symm, members, listed
):
    ops = SymOps.from_shelx(latt, symm)
    np.testing.assert_array_equal(ops.representative(np.array(members)), [listed] * len(members))
