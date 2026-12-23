"""The refined parameters of a SHELX model: riding hydrogens and special positions."""

import re
import shutil

import gemmi
import numpy as np
import pytest
import torch
from _alanine import hkl as _hkl
from _alanine import unit
from _pairs import RIGID, _split_o1
from _workspace import shelxl_gated
from helpers import DATA, block

from formfactory.core.device import Precision
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.parameters import Constraints, StructureParameters
from formfactory.structure.cell import adp_cartesian_to_cif
from formfactory.structure.shelx import parse_shelx, read_shelx


def test_riding_hydrogen_follows_its_pivot(structure):
    hkl = _hkl()
    data = unit(hkl)
    eng = Engine(
        RefinementProblem.of(structure, riding="translate"),
        data,
        iam_form_factors(structure),
        device="cpu",
    )
    with torch.no_grad():
        before = eng.parameters.positions().numpy().copy()
        block(eng.parameters, "x")[2] += 10.0  # C1 by 0.1 Å
        after = eng.parameters.positions().numpy()
    np.testing.assert_allclose(after[3] - after[2], before[3] - before[2], atol=1e-12)
    assert len(eng.parameters.free) == 3 and list(eng.parameters.ride) == [3]


P2_INS = """TITL P2, one atom on the b axis
CELL 0.71073 6 7 8 90 100 90
LATT -1
SYMM -X,Y,-Z
SFAC O
UNIT 2
FVAR 1.0
O1    1    0.000000  0.300000  0.000000  10.50000  0.02  0.03  0.04  0.001  0.002  0.003
O2    1    0.300000  0.100000  0.200000  11.00000  0.02
HKLF 4
END
"""


def test_atom_on_a_twofold_axis_stays_on_it(tmp_path):
    path = tmp_path / "p2.ins"
    path.write_text(P2_INS)
    structure = read_shelx(path)
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    assert list(eng.parameters.special) == [0]
    # x and z fixed on the axis, U12 and U23 zero
    assert eng.parameters.n_constrained == 4
    assert eng.parameters.n_parameters == eng.parameters.p.numel() - 4
    with torch.no_grad():
        block(eng.parameters, "x")[0] += torch.tensor([5.0, 5.0, 5.0])
        block(eng.parameters, "u")[0] += 3.0
        frac = eng.parameters.positions()[0].numpy() @ structure.cell.inverse
        u = eng.parameters.u6()[0].numpy()
    np.testing.assert_allclose(frac[[0, 2]], 0.0, atol=1e-12)
    assert frac[1] != pytest.approx(0.3)
    # a twofold along b (Cartesian y) leaves no U12, U23
    np.testing.assert_allclose(u[[3, 5]], 0.0, atol=1e-12)


def test_idealised_riding_follows_the_pivots_neighbour(structure):
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure, riding="idealised"),
        unit(hkl),
        iam_form_factors(structure),
        device="cpu",
    )
    start = np.array([a.frac for a in structure.atoms]) @ structure.cell

    def geometry(x):  # C1-H1 length and H1-C1-N1 angle
        h, n = x[3] - x[2], x[1] - x[2]
        return np.linalg.norm(h), h @ n / np.linalg.norm(h) / np.linalg.norm(n)

    with torch.no_grad():
        np.testing.assert_allclose(eng.parameters.positions().numpy(), start, atol=1e-10)
        block(eng.parameters, "x")[1] += torch.tensor([10.0, -5.0, 8.0])  # N1 by ~0.14 Å
        moved = eng.parameters.positions().numpy()
    assert np.linalg.norm(moved[3] - start[3]) > 1e-3
    np.testing.assert_allclose(geometry(moved), geometry(start), atol=1e-10)


RIDER_NEIGHBOUR_INS = """TITL a hydrogen whose pivot is bonded to riding atoms
CELL 0.71073 20 20 20 90 90 90
LATT -1
SFAC C H N O
UNIT 2 1 1 1
FVAR 1.0
N9    3    0.100000  0.100000  0.100000  11.00000  0.02000
AFIX 3
C1    1    0.500000  0.500000  0.500000  11.00000  0.02000
C2    1    0.570000  0.500000  0.500000  11.00000  0.02000
AFIX 0
O1    4    0.465000  0.560000  0.500000  11.00000  0.02000
AFIX 83
H1    2    0.435000  0.580000  0.505000  11.00000 -1.50000
AFIX 0
HKLF 4
END
"""


def test_idealised_hydrogen_follows_a_pivot_bonded_to_riding_atoms(tmp_path):
    path = tmp_path / "rider.ins"
    path.write_text(RIDER_NEIGHBOUR_INS)
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure, riding="idealised"),
        unit(_hkl()),
        iam_form_factors(structure),
        device="cpu",
    )
    start = np.array([a.frac for a in structure.atoms]) @ structure.cell

    def geometry(x):  # O1-H1 length and H1-O1-C1 angle
        h, c = x[4] - x[3], x[1] - x[3]
        return np.linalg.norm(h), h @ c / np.linalg.norm(h) / np.linalg.norm(c)

    with torch.no_grad():
        np.testing.assert_allclose(eng.parameters.positions().numpy(), start, atol=1e-10)
        block(eng.parameters, "x")[0] += torch.tensor([20.0, -10.0, 15.0])  # N9 by ~0.3 Å
        moved = eng.parameters.positions().numpy()
    assert np.linalg.norm(moved[1] - start[1]) > 1e-3
    np.testing.assert_allclose(geometry(moved), geometry(start), atol=1e-10)


@pytest.mark.parametrize("riding", ["translate", "idealised"])
def test_a_rider_sits_at_the_distance_its_afix_card_gives(tmp_path, riding):
    path = tmp_path / "rider.ins"
    path.write_text(RIDER_NEIGHBOUR_INS.replace("AFIX 83\n", "AFIX 83 0.84\n"))
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure, riding=riding),
        unit(_hkl()),
        iam_form_factors(structure),
        device="cpu",
    )
    start = np.array([a.frac for a in structure.atoms]) @ structure.cell
    bond = start[4] - start[3]  # O1-H1, 0.73 Å in the input
    with torch.no_grad():
        x = eng.parameters.positions().numpy()
    np.testing.assert_allclose(x[4], start[3] + 0.84 * bond / np.linalg.norm(bond), atol=1e-10)
    np.testing.assert_allclose(x[:4], start[:4], atol=1e-10)


def test_idealised_riding_atoms_bonded_to_their_pivot_stay_in_place(tmp_path):
    ins = RIDER_NEIGHBOUR_INS.replace(
        "0.100000  0.100000  0.100000", "0.465000  0.440000  0.500000"
    )
    ins = ins.replace("AFIX 3\n", "AFIX 33\n")
    path = tmp_path / "ring.ins"
    path.write_text(ins)
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure, riding="idealised"),
        unit(_hkl()),
        iam_form_factors(structure),
        device="cpu",
    )
    start = np.array([a.frac for a in structure.atoms]) @ structure.cell
    with torch.no_grad():
        np.testing.assert_allclose(eng.parameters.positions().numpy(), start, atol=1e-10)


def _glycine(*shifts, parts=(1, 2)):
    """Glycine without the N3 hydrogens, N3 moved by each Cartesian shift.

    One shift gives an ordered N3, two the PART 1 and PART 2 alternates, written in the order
    of ``parts``.
    """
    text = re.sub(r"AFIX 137 .*\n(H[456] .*\n){3}AFIX +0\n", "", (DATA / "m.ins").read_text())
    structure = parse_shelx(text)
    line = re.search(r"N3 .*\n.*\n", text).group(0)
    name, sfac, *_, rest = line.split(None, 6)

    def n3(shift, occupancy):
        frac = structure.frac[2] + shift @ structure.cell.inverse
        return " ".join([name, sfac, *(f"{v:.9f}" for v in frac), occupancy, rest])

    if not shifts:
        return structure
    if len(shifts) == 1:
        return parse_shelx(text.replace(line, n3(shifts[0], "11.0")))
    code = {1: "21", 2: "-21"}
    alternates = "".join(f"PART {k} {code[k]}\n{n3(shifts[k - 1], code[k] + '.0')}" for k in parts)
    return parse_shelx(text.replace(line, alternates + "PART 0\n"))


@pytest.mark.parametrize("parts", [(1, 2), (2, 1)])
@pytest.mark.parametrize("separation", [1e-4, 0.3])
def test_an_ordered_rider_next_to_split_atoms_rides_on_part_1_as_shelxl(separation, parts):
    """SHELXL 2025/1 places C7's AFIX 23 hydrogens as in the model with the PART 1 N3 only."""
    structure = _glycine()
    n3, c7 = (structure.frac[i] @ structure.cell.matrix for i in (2, 3))
    across = np.cross(n3 - c7, [0.0, 0.0, 1.0])  # the alternates give different frames
    half = 0.5 * separation * across / np.linalg.norm(across)
    split, ordered = (
        StructureParameters(
            Constraints.of(s, riding="idealised"), device="cpu", precision=Precision.DOUBLE
        )
        for s in (_glycine(-half, half, parts=parts), _glycine(-half))
    )

    def hydrogens(params, h8):  # d (H8, H9) / d x of the free atoms, (6, free atoms, 3)
        x = params.layout["x"]
        jacobian = torch.autograd.functional.jacobian(
            lambda v: params.unpack(v).x[h8 : h8 + 2].reshape(-1), params.p.detach()
        )
        return jacobian[:, x].reshape(6, -1, 3).numpy()

    part_2 = 2 + parts.index(2)  # free atoms: O1 O2, the two N3 in file order, C7 C10
    np.testing.assert_allclose(
        np.delete(hydrogens(split, 5), part_2, axis=1), hydrogens(ordered, 4), atol=1e-12
    )
    np.testing.assert_array_equal(hydrogens(split, 5)[:, part_2], 0.0)


def test_an_ordered_rider_on_a_split_atom_reads_the_part_of_its_pivot():
    """A hydroxyl hydrogen (``AFIX 147``) in ``PART 0`` on the ``PART 2`` alternate of O1 takes
    the torsion reference of its frame from ``PART 2``: the ``PART 1`` alternate, 0.2 Å away,
    does not move it."""
    text = (DATA / "m.ins").read_text()
    line = re.search(r"O1 .*\n.*\n", text).group(0)
    moved = line.replace("-0.168980", "-0.130000").replace("O1 ", "O1B", 1)
    hydroxyl = "AFIX 147\nH1 4 -0.250000 0.120000 0.180000 11.00000 -1.5\nAFIX 0\n"
    structure = parse_shelx(
        text.replace(
            line,
            f"PART 1 21\n{line.replace('11.00000', '21.00000')}PART 2 -21\n"
            f"{moved.replace('11.00000', '-21.00000')}PART 0\n{hydroxyl}",
        )
    )
    params = StructureParameters(
        Constraints.of(structure, riding="idealised"), device="cpu", precision=Precision.DOUBLE
    )
    h1 = [a.label for a in structure.atoms].index("H1")
    x = params.layout["x"]
    jacobian = torch.autograd.functional.jacobian(
        lambda v: params.unpack(v).x[h1], params.p.detach()
    )[:, x].reshape(3, -1, 3)
    assert np.abs(jacobian[:, 1].numpy()).max() > 0  # O1B, the pivot
    np.testing.assert_array_equal(jacobian[:, 0].numpy(), 0.0)  # O1, the PART 1 alternate


@shelxl_gated
def test_an_ordered_rider_on_a_split_atom_stays_when_the_other_alternate_moves_as_shelxl(tmp_path):
    """SHELXL 2025/1 (``L.S. 0``) leaves the ``PART 0`` hydroxyl hydrogen H11 (``AFIX 147``) on
    the ``PART 2`` alternate O1B of the morphine fixture in place when the ``PART 1`` alternate O1
    moves; the engine places it where SHELXL does."""
    from formfactory.shelxl.program import run_shelxl

    def placed(text, name):
        (tmp_path / f"{name}.ins").write_text(text)
        shutil.copy(RIGID / "rigid.hkl", tmp_path / f"{name}.hkl")
        run_shelxl(tmp_path / f"{name}.ins", tmp_path / f"{name}.log")
        return (tmp_path / f"{name}.res").read_text()

    start = placed(_split_o1((RIGID / "rigid.ins").read_text()), "a")
    line = re.search(r"(?m)^O1 .*$", start).group(0)
    y = line.split()[3]
    moved = parse_shelx(placed(start.replace(line, line.replace(y, f"{float(y) + 0.01:.6f}")), "b"))
    structure = parse_shelx(start)
    labels = [a.label for a in structure.atoms]
    o1, h11 = labels.index("O1"), labels.index("H11")
    params = StructureParameters(
        Constraints.of(structure, riding="idealised"), device="cpu", precision=Precision.DOUBLE
    )
    shift = (moved.frac[o1] - structure.frac[o1]) @ structure.cell.matrix
    rows = params.layout["x"].start + 3 * list(map(int, params.free)).index(o1) + np.arange(3)
    p = params.p.detach().clone()
    p[rows] += torch.as_tensor(shift) / params.scale[rows]
    with torch.no_grad():
        np.testing.assert_allclose(
            params.unpack(p).x[[o1, h11]].numpy(),
            moved.frac[[o1, h11]] @ moved.cell.matrix,
            atol=1e-4,
        )


METHYL = re.search(r"AFIX 137\n(H17. .*\n){3}", (RIGID / "rigid.ins").read_text()).group(0)


def _methyl(afix, n):
    """C17's hydrogens as ``n`` riders of ``AFIX afix`` (six at half occupancy), at the input
    positions of the three."""
    rows = METHYL.splitlines(keepends=True)[1:]
    rows = [rows[k % 3].replace(rows[k % 3][:4], f"H17{'ABCDEF'[k]}") for k in range(n)]
    if n == 6:
        rows = [row.replace("11.00000", "10.50000") for row in rows]
    return METHYL, f"AFIX {afix}\n" + "".join(rows)


# per AFIX m: the edit of the morphine fixture that gives it, the pivot and the neighbour moved
RIDER_KINDS = {
    13: (("", ""), "C5", "O3"),
    23: (("", ""), "C10", "C9"),
    33: (_methyl(33, 3), "C17", "C16"),
    93: (_methyl(93, 2), "C17", "C16"),
    123: (_methyl(123, 6), "C17", "C16"),
    133: (_methyl(133, 3), "C17", "N1"),
    137: (("", ""), "C17", "N1"),
    83: (("AFIX 147\nH21", "AFIX 83\nH21"), "O2", "C5"),
    143: (("AFIX 147\nH21", "AFIX 143\nH21"), "O2", "C5"),
    147: (("", ""), "O2", "C5"),
    153: (
        ("C14   3 ", "AFIX 153\nH13 4 1.05 0.65 0.26 11.00000 -1.20000\nAFIX 0\nC14   3 "),
        "C13",
        "C5",
    ),
}


@shelxl_gated
@pytest.mark.parametrize("afix", RIDER_KINDS)
def test_riders_follow_a_neighbour_of_their_pivot_as_shelxl(tmp_path, afix):
    """SHELXL 2025/1 (``L.S. 0``) places the riders of ``AFIX afix`` on the morphine fixture
    with a neighbour of their pivot moved by 0.1 Å; the engine places them where SHELXL does."""
    from formfactory.shelxl.program import run_shelxl

    (old, new), pivot, neighbour = RIDER_KINDS[afix]

    def placed(text, name):
        (tmp_path / f"{name}.ins").write_text(text)
        shutil.copy(RIGID / "rigid.hkl", tmp_path / f"{name}.hkl")
        run_shelxl(tmp_path / f"{name}.ins", tmp_path / f"{name}.log")
        return parse_shelx((tmp_path / f"{name}.res").read_text())

    structure = placed((RIGID / "rigid.ins").read_text().replace(old, new), "a")
    text = (tmp_path / "a.res").read_text()
    labels = [a.label for a in structure.atoms]
    k = labels.index(neighbour)
    line = re.search(rf"(?m)^{neighbour} .*$", text).group(0)
    frac = structure.frac[k] + np.array([0.0, 0.07, 0.07]) @ structure.cell.inverse
    moved = placed(
        text.replace(
            line, " ".join([*line.split()[:2], *(f"{v:.6f}" for v in frac), *line.split()[5:]])
        ),
        "b",
    )
    atoms = [k] + [i for i, a in enumerate(structure.atoms) if a.pivot == labels.index(pivot)]
    params = StructureParameters(
        Constraints.of(structure, riding="idealised"), device="cpu", precision=Precision.DOUBLE
    )
    shift = (moved.frac[k] - structure.frac[k]) @ structure.cell.matrix
    rows = params.layout["x"].start + 3 * list(map(int, params.free)).index(k) + np.arange(3)
    p = params.p.detach().clone()
    p[rows] += torch.as_tensor(shift) / params.scale[rows]
    with torch.no_grad():
        np.testing.assert_allclose(
            params.unpack(p).x[atoms].numpy(), moved.frac[atoms] @ moved.cell.matrix, atol=1e-4
        )


P31M_INS = "\n".join(
    [
        "TITL P31m, atoms on the axis (6 operations), on the mirror x, x, z (2) and in general",
        "CELL 0.71073 5 5 7 90 90 120",
        "LATT -1",
        *(f"SYMM {op.triplet()}" for op in list(gemmi.SpaceGroup("P 3 1 m").operations())[1:]),
        "SFAC O",
        "UNIT 6",
        "FVAR 1.0",
        "O1 1 0.0 0.0 0.3 10.16667 0.02 0.03 0.04 0.001 0.002 0.003",
        "O2 1 0.2 0.2 0.1 10.5 0.04 0.02 0.03 0.002 0.003 0.001",
        "O3 1 0.1 0.35 0.6 11.0 0.02 0.03 0.04 0.001 0.002 0.003",
        "HKLF 4",
        "END",
        "",
    ]
)


def test_layout_places_the_blocks_of_the_vector_in_order(structure):
    eng = Engine(
        RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
    )
    layout = eng.parameters.layout
    shapes = layout.shapes
    assert shapes["x"] == (3, 3) and shapes["u"] == (2, 6) and shapes["iso"] == (1,)
    sizes = [int(np.prod(shape)) for shape in shapes.values()]
    assert [layout[name].start for name in shapes] == np.cumsum([0, *sizes[:-1]]).tolist()
    assert layout.n == sum(sizes) == eng.parameters.p.numel()
    vector = torch.arange(layout.n, dtype=torch.float64)
    np.testing.assert_array_equal(
        layout.view(vector, "u").numpy().ravel(), vector[layout["u"]].numpy()
    )
    assert layout.view(vector, "lk").shape == ()


def test_the_model_is_the_differentiable_unpacking_of_the_vector(structure):
    eng = Engine(
        RefinementProblem.of(structure, riding="translate"),
        unit(_hkl()),
        iam_form_factors(structure),
        device="cpu",
    )
    p = eng.parameters
    step = torch.as_tensor(np.random.default_rng(1).normal(scale=2.0, size=p.layout.n))
    model = p.unpack(step)
    with torch.no_grad():
        p.p.copy_(step)
    again = p.unpack()
    assert all(torch.equal(a, b) for a, b in zip(model, again, strict=True))
    # the riding hydrogen follows its pivot through the model: d H1 / d x_C1 is the identity
    jacobian = torch.autograd.functional.jacobian(lambda v: p.unpack(v).x[3], step)
    x = p.layout["x"].start + 3 * 2  # the position of C1, the third free atom
    np.testing.assert_allclose(jacobian[:, x : x + 3].numpy(), 0.01 * np.eye(3), atol=1e-12)


def test_fold_moves_the_steps_into_the_reference_without_changing_the_model(structure):
    eng = Engine(
        RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
    )
    p = eng.parameters
    with torch.no_grad():
        p.p.copy_(torch.as_tensor(np.random.default_rng(2).normal(size=p.layout.n)))
    before = p.unpack()
    p.fold()
    assert not p.p.any()
    assert all(torch.equal(a, b) for a, b in zip(before, p.unpack(), strict=True))


# an atom a little off its site, and where SHELXL (L.S. 0, 2025/1) puts it: the coordinates the
# site leaves free keep their values and the others follow from the constraint
SHELXL_SNAPPED = [
    ("P 2 3", "5 5 5 90 90 90", (0.1, 0.12, 0.09), (0.1, 0.1, 0.1)),
    ("P 4 b m", "6 6 8 90 90 90", (0.123, 0.62, 0.3), (0.123, 0.623, 0.3)),
    ("P 3 1 m", "5 5 7 90 90 120", (0.21, 0.19, 0.3), (0.21, 0.21, 0.3)),
    ("P 3 m 1", "5 5 7 90 90 120", (0.21, -0.19, 0.3), (0.21, -0.21, 0.3)),
    ("P 6 m m", "5 5 7 90 90 120", (0.2, 0.108, 0.3), (0.2, 0.1, 0.3)),
    ("P 6 m m", "5 5 7 90 90 120", (0.206, 0.1, 0.3), (0.206, 0.103, 0.3)),
    ("P -4 3 m", "5 5 5 90 90 90", (0.12, 0.3, 0.1), (0.12, 0.3, 0.12)),
    ("P -4 3 m", "5 5 5 90 90 90", (0.12, 0.3, -0.1), (0.12, 0.3, -0.12)),
    ("P -4 3 m", "5 5 5 90 90 90", (0.3, 0.12, 0.1), (0.3, 0.12, 0.12)),
    ("P -4 3 m", "5 5 5 90 90 90", (0.12, 0.1, 0.3), (0.12, 0.12, 0.3)),
    (
        "P 32 2 1",
        "45.81 45.81 48.98 90 90 120",
        (0.999752, 0.498959, 0.333401),
        (1.0, 0.498959, 0.333333),
    ),
]


def _one_atom(group, cell, xyz):
    symm = [f"SYMM {op.triplet()}" for op in list(gemmi.SpaceGroup(group).operations())[1:]]
    return parse_shelx(
        "\n".join(
            [
                "TITL s",
                f"CELL 0.71073 {cell}",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                *symm,
                "SFAC C",
                "UNIT 1",
                "FVAR 1",
                "C1 1 " + " ".join(map(str, xyz)) + " 11.0 0.05",
                "HKLF 4",
                "END",
            ]
        )
    )


@pytest.mark.parametrize(("group", "cell", "given", "snapped"), SHELXL_SNAPPED)
def test_an_atom_off_a_special_position_is_moved_to_the_point_shelxl_moves_it_to(
    group, cell, given, snapped
):
    structure = _one_atom(group, cell, given)
    params = StructureParameters(
        Constraints.of(structure, riding="translate"), device="cpu", precision=Precision.DOUBLE
    )
    assert list(params.special) == [0]
    frac = params.positions()[0].detach().numpy() @ structure.cell.inverse
    assert np.linalg.norm((frac - snapped) @ structure.cell.matrix) < 1e-4


@pytest.mark.parametrize(
    ("cards", "occupancy"),
    [
        (["FVAR 1", "C1 1 0 0 0 11.0 0.05"], 0.5),
        (["FVAR 1", "C1 1 0 0 0 10.5 0.05"], 0.5),
        (["FVAR 1", "C1 1 0 0 0 10.25 0.05"], 0.25),
        (["FVAR 1 0.7", "C1 1 0 0 0 21.0 0.05"], 0.7),
        (["FVAR 1", "PART -1", "C1 1 0 0 0 11.0 0.05", "PART 0"], 1.0),
    ],
)
def test_the_default_occupancy_on_a_special_position_is_the_share_of_the_site(cards, occupancy):
    """What SHELXL 2025/1 does with each card of an atom on an inversion centre."""
    structure = parse_shelx(
        "\n".join(
            [
                "TITL s",
                "CELL 0.71073 6 7 8 80 85 75",
                "ZERR 1 0 0 0 0 0 0",
                "LATT 1",
                "SFAC C",
                "UNIT 3",
                *cards,
                "C2 1 0.3 0.1 0.2 11.0 0.05",
                "HKLF 4",
                "END",
            ]
        )
    )
    params = StructureParameters(
        Constraints.of(structure, riding="translate"), device="cpu", precision=Precision.DOUBLE
    )
    np.testing.assert_allclose(params.occupancies().detach().numpy(), [occupancy, 1.0])


def test_special_positions_keep_the_free_coordinates_and_u_components(tmp_path):
    path = tmp_path / "p31m.ins"
    path.write_text(P31M_INS)
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure),
        unit(_hkl()),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    p = eng.parameters
    assert sorted(len(ops) for ops in p.special.values()) == [2, 6]
    with torch.no_grad():
        block(p, "x").add_(torch.as_tensor(np.random.default_rng(3).normal(scale=40, size=(3, 3))))
        block(p, "u").add_(torch.as_tensor(np.random.default_rng(4).normal(scale=2.0, size=(3, 6))))
    model = p.unpack()
    x_model, u_model = model.x.detach().numpy(), model.u.detach().numpy()
    x_free = (block(p, "x", p.theta0) + block(p, "x", p.scale) * block(p, "x")).detach().numpy()
    u_free = (block(p, "u", p.theta0) + block(p, "u", p.scale) * block(p, "u")).detach().numpy()
    frac_free, frac_model = x_free @ structure.cell.inverse, x_model @ structure.cell.inverse
    assert abs(frac_free[1, 0] - frac_free[1, 1]) > 0.01
    np.testing.assert_allclose(frac_model[0], [0, 0, frac_free[0, 2]], atol=1e-12)
    np.testing.assert_allclose(
        frac_model[1], [frac_free[1, 0], frac_free[1, 0], frac_free[1, 2]], atol=1e-12
    )
    np.testing.assert_allclose(x_model[2], x_free[2], atol=1e-12)
    for i, ops in p.special.items():
        model_u, free_u = (
            np.array(
                [
                    [u[i, 0], u[i, 3], u[i, 4]],
                    [u[i, 3], u[i, 1], u[i, 5]],
                    [u[i, 4], u[i, 5], u[i, 2]],
                ]
            )
            for u in (u_model, u_free)
        )
        for rot, _ in ops:
            np.testing.assert_allclose(rot @ model_u @ rot.T, model_u, atol=1e-12)
        # SHELXL keeps U11 and U33 on both sites and derives the other components from them
        kept = [adp_cartesian_to_cif(u, structure.cell)[[0, 2], [0, 2]] for u in (model_u, free_u)]
        np.testing.assert_allclose(*kept, atol=1e-12)


def test_a_negative_part_atom_on_a_special_position_is_held_with_its_occupancy_as_written():
    """SHELXL 2025/1 leaves the atom free, and it stays on the inversion centre."""
    cards = [
        "TITL s",
        "CELL 0.71073 6 7 8 80 85 75",
        "ZERR 1 0 0 0 0 0 0",
        "LATT 1",
        "SFAC C",
        "UNIT 3",
        "FVAR 1",
        "PART -1",
        "C1 1 0 0 0 10.5 0.05",
        "PART 0",
        "C2 1 0.3 0.1 0.2 11.0 0.05",
        "HKLF 4",
        "END",
    ]
    structure = parse_shelx("\n".join(cards))
    eng = Engine(
        RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
    )
    assert list(eng.parameters.special) == [0]
    with torch.no_grad():
        block(eng.parameters, "x")[0] += torch.tensor([5.0, 5.0, 5.0])
        np.testing.assert_allclose(eng.parameters.positions()[0].numpy(), 0.0, atol=1e-12)
        np.testing.assert_allclose(eng.parameters.occupancies().numpy(), [0.5, 1.0])


def test_the_parameters_take_the_model_of_their_constraints():
    from dataclasses import replace

    structure = read_shelx(DATA / "m.ins")
    tied = Constraints.of(structure, riding="idealised", refine_h_positions="all")
    assert tied.structure is structure
    given = StructureParameters(tied, device="cpu", precision=Precision.DOUBLE)
    assert given.structure is structure
    problem = RefinementProblem.of(structure, refine_h_positions="all")
    assert problem.structure is problem.constraints.structure is structure
    assert problem.refine_h_positions == "all"
    with pytest.raises(TypeError):
        replace(problem, structure=read_shelx(DATA / "m.ins"))


def test_a_misspelled_choice_of_refined_hydrogens_is_refused():
    structure = read_shelx(DATA / "m.ins")
    with pytest.raises(
        ValueError, match="^refine_h_positions must be 'all' or 'ordered' as text, not 'orderd'$"
    ):
        Constraints.of(structure, riding="idealised", refine_h_positions="orderd")
