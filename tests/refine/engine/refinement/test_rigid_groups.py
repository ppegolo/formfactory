"""Rigid groups (``AFIX mn``, ``n = 6`` or ``9``, continued by ``n = 5``) against SHELXL-2025/1.

``rigid/rigid.ins`` (``tools/make_rigid_group_fixture.py``) is morphine with its aromatic ring an
``AFIX 66`` group whose two hydrogens ride inside it (``AFIX 43`` / ``AFIX 65``) and its water an
``AFIX 6`` group, both turned and moved off the model whose ``F_c^2`` with noise is
``rigid.hkl``. The coordinates below are SHELXL's on the same files: the ring after ``L.S. 0``
(``START``), the groups after ``L.S. 30`` (``REFINED``, R1 0.0394 for ``F_o > 4 sigma``, wR2
0.1220, 193 parameters) and after ``L.S. 30`` with the water as ``AFIX 9`` (``SIZE``), and the
standard uncertainties SHELXL lists for the refined model (``SU``, GooF 3.528).
"""

import re

import numpy as np
import pytest
import torch
from helpers import DATA, block, iam_engine

from formfactory.refine.engine.outputs.geometry import geometry_table
from formfactory.refine.engine.refinement.gauss_newton import Columns, FoldedJacobian
from formfactory.structure.shelx import read_hkl, read_shelx

RIGID = DATA.parent / "rigid"
START = {
    "C4": (0.838007, 0.755640, 0.249821),
    "C3": (0.703582, 0.815855, 0.216573),
    "C2": (0.627805, 0.797054, 0.133317),
    "C1": (0.686451, 0.718040, 0.083307),
    "C11": (0.820876, 0.657825, 0.116554),
    "C12": (0.896656, 0.676624, 0.199810),
}
REFINED = {
    "C4": (0.822902, 0.759947, 0.249130),
    "C3": (0.694725, 0.820150, 0.210241),
    "C2": (0.628788, 0.799301, 0.125344),
    "H2": (0.543029, 0.839581, 0.099325),
    "C1": (0.691026, 0.718250, 0.079335),
    "H1": (0.646909, 0.704301, 0.022534),
    "C11": (0.819202, 0.658046, 0.118223),
    "C12": (0.885141, 0.678894, 0.203120),
    "O4": (0.449045, 0.774230, 0.402466),
    "H41": (0.541361, 0.733280, 0.428340),
    "H42": (0.489657, 0.810823, 0.350844),
}
SIZE = {
    "O4": (0.449020, 0.774232, 0.402470),
    "H41": (0.540440, 0.733623, 0.428115),
    "H42": (0.489323, 0.810482, 0.351325),
}
SU = {
    "C4": (0.00028, 0.00014, 0.00010),
    "C3": (0.00029, 0.00012, 0.00012),
    "C12": (0.00027, 0.00014, 0.00012),
    "O4": (0.00032, 0.00017, 0.00016),
}


def _engine(path=RIGID / "rigid.ins"):
    return iam_engine(path, read_hkl(RIGID / "rigid.hkl"), precision="double")


def _cartesian(structure, coordinates):
    labels = [a.label for a in structure.atoms]
    return (
        [labels.index(k) for k in coordinates],
        np.array(list(coordinates.values())) @ structure.cell.matrix,
    )


def _distances(x):
    return np.linalg.norm(x[:, None] - x[None], axis=-1)


@pytest.fixture(scope="module")
def refined():
    eng = _engine()
    start = eng.parameters.positions().detach().numpy()
    fit = eng.refine(macrocycles=6, iterations=300)
    return eng, start, fit


def test_a_ring_is_idealised_to_the_hexagon_shelxl_fits():
    eng = _engine()
    index, ring = _cartesian(eng.parameters.structure, START)
    x = eng.parameters.positions().detach().numpy()[index]
    np.testing.assert_allclose(x, ring, atol=2e-5)  # six decimals of the .res
    np.testing.assert_allclose(np.linalg.norm(x - np.roll(x, 1, axis=0), axis=1), 1.39, atol=1e-12)


@pytest.mark.full
def test_the_groups_refine_to_shelxls_model(refined):
    eng, _, fit = refined
    index, x_shelxl = _cartesian(eng.parameters.structure, REFINED)
    x = eng.parameters.positions().detach().numpy()[index]
    deviation = np.linalg.norm(x - x_shelxl, axis=1)
    hydrogen = eng.parameters.structure.numbers[index] == 1
    assert deviation[~hydrogen].max() < 3e-4
    assert deviation[hydrogen].max() < 6e-3  # the water hydrogens, which X-rays barely see
    assert eng.parameters.n_parameters == 193
    assert fit.R1 == pytest.approx(0.0394, abs=5e-5)
    assert fit.wR2 == pytest.approx(0.1220, abs=1e-4)


@pytest.mark.full
def test_a_group_of_variable_size_refines_to_shelxls_model(tmp_path):
    path = tmp_path / "size.ins"
    path.write_text((RIGID / "rigid.ins").read_text().replace("AFIX 6\n", "AFIX 9\n"))
    eng = _engine(path)
    eng.refine(macrocycles=6, iterations=300)
    index, x_shelxl = _cartesian(eng.parameters.structure, SIZE)
    x = eng.parameters.positions().detach().numpy()[index]
    assert eng.parameters.n_parameters == 194
    np.testing.assert_allclose(x[0], x_shelxl[0], atol=3e-4)
    # SHELXL's size has the standard uncertainty 0.030; the distances agree to 0.1 of it
    np.testing.assert_allclose(_distances(x), _distances(x_shelxl), rtol=3.0e-3)


def test_groups_and_their_riders_stay_rigid(refined):
    eng, start, _ = refined
    x = eng.parameters.positions().detach().numpy()
    labels = [a.label for a in eng.parameters.structure.atoms]
    for members in (["C4", "C3", "C2", "H2", "C1", "H1", "C11", "C12"], ["O4", "H41", "H42"]):
        index = [labels.index(k) for k in members]
        assert np.abs(x[index] - start[index]).max() > 5e-3
        np.testing.assert_allclose(_distances(x[index]), _distances(start[index]), atol=1e-10)


def test_the_standard_uncertainties_of_group_atoms_are_shelxls(refined):
    eng, _, fit = refined
    su = eng.uncertainties.site_uncertainties()
    labels = [a.label for a in eng.parameters.structure.atoms]
    for label, shelxl in SU.items():
        np.testing.assert_allclose(
            su["frac"][labels.index(label)] / fit.goof,
            np.array(shelxl) / 3.528,
            rtol=0.06,
            atol=4e-6 / 3.528,
        )
    model = eng.snapshot()
    covariance = eng.uncertainties.position_covariance(eng.uncertainties.parameter_covariance())
    bonds = {(b["atom1"], b["atom2"]): b["su"] for b in geometry_table(model, covariance)["bonds"]}
    assert bonds[("C4", "C3")] is None  # inside the group, as SHELXL prints 1.3900
    assert bonds[("O1", "C3")] == pytest.approx(0.0025, abs=3e-4)


@pytest.mark.parametrize("water", [6, 9])
def test_the_jacobian_of_the_group_parameters_is_the_finite_difference(tmp_path, water):
    # without the hydrogens outside the groups, whose frames read group atoms and which the
    # folded Jacobian moves with their pivots only
    text = re.sub(r"AFIX +\d+\n(?:H\w+ .*\n)+AFIX +0\n", "", (RIGID / "rigid.ins").read_text())
    path = tmp_path / "rigid.ins"
    path.write_text(text.replace("AFIX 6\n", f"AFIX {water}\n"))
    eng = _engine(path)
    p, kern = eng.parameters, eng.kernel
    with torch.no_grad():
        block(p, "rot")[:] = torch.tensor([[0.8, -0.5, 0.3], [-1.0, 0.4, 0.6]])
        block(p, "size")[:] = 0.5
        p.fold()  # where the preconditioner and the disorder step take the Jacobian
        cols = Columns.of(p, "all")
        rows = slice(0, 300)
        jacobian = FoldedJacobian(p, kern, cols, p.unpack())(rows).double()
        lay = p.layout
        groups = [
            k
            for k, f in enumerate(cols.flat.tolist())
            if lay["rot"].start <= f < lay["size"].stop
            or f in range(lay["x"].start, lay["x"].stop)
            and int(p.free[(f - lay["x"].start) // 3]) in p.group_first
        ]
        assert len(groups) == 12 + (water == 9)
        for k in groups:
            step = torch.zeros_like(p.p)
            step[cols.flat[k]] = 1e-6 / p.scale[cols.flat[k]]
            difference = (
                kern.kfc2(p.unpack(p.p + step), rows) - kern.kfc2(p.unpack(p.p - step), rows)
            ) / 2e-6
            np.testing.assert_allclose(
                jacobian[:, k], difference, rtol=0, atol=1e-5 * float(difference.abs().max())
            )


def test_fold_keeps_the_model_and_returns_the_rotations_to_zero():
    eng = _engine()
    p = eng.parameters
    with torch.no_grad():
        block(p, "rot")[:] = torch.tensor([[30.0, -20.0, 10.0], [-40.0, 15.0, 25.0]])
        before = p.positions().clone()
        p.fold()
        torch.testing.assert_close(p.positions(), before, rtol=0, atol=1e-12)
        assert not p.layout.view(p.theta0, "rot").any()


def test_a_held_first_atom_leaves_the_group_three_rotations(tmp_path):
    text = (RIGID / "rigid.ins").read_text()
    line = next(row for row in text.splitlines() if row.startswith("O4 "))
    tokens = line.split()
    held = " ".join(tokens[:2] + [f"{10 + float(v):.6f}" for v in tokens[2:5]] + tokens[5:])
    path = tmp_path / "held.ins"
    path.write_text(text.replace(line, held))
    eng = _engine(path)
    start = eng.parameters.positions().detach().numpy()
    eng.refine(macrocycles=2, iterations=30)
    x = eng.parameters.positions().detach().numpy()
    o4 = [a.label for a in eng.parameters.structure.atoms].index("O4")
    assert eng.parameters.n_parameters == 190
    np.testing.assert_allclose(x[o4], start[o4], atol=1e-12)
    assert np.abs(x[o4 + 1] - start[o4 + 1]).max() > 1e-3


def test_refined_res_writes_the_groups_back_with_their_cards(refined, tmp_path):
    from formfactory.refine.refined import write_res
    from formfactory.structure.source import read_source

    eng, _, _ = refined
    text = write_res(eng.snapshot(), read_source(RIGID / "rigid.ins"))
    cards = [row.split()[:2] for row in text.splitlines() if row.startswith("AFIX")]
    source = [
        row.split()[:2]
        for row in (RIGID / "rigid.ins").read_text().splitlines()
        if row.startswith("AFIX")
    ]
    assert cards == source
    (tmp_path / "refined.res").write_text(text)
    again = read_shelx(tmp_path / "refined.res")
    assert [a.group for a in again.atoms] == [a.group for a in eng.parameters.structure.atoms]
    restart = _engine(tmp_path / "refined.res")
    np.testing.assert_allclose(
        restart.parameters.positions().detach().numpy(),
        eng.parameters.positions().detach().numpy(),
        atol=2e-5,
    )
