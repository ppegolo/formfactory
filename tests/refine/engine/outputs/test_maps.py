"""formfactory.refine.engine.outputs.maps: peak search on periodic grids, nearest atoms, cube
files."""

import numpy as np
from helpers import DATA, iam_engine, read_fcf

from formfactory._cli.cli import main
from formfactory.refine.engine.outputs.maps import (
    BOHR,
    _nearest_image,
    map_coefficients,
    peaks,
    write_cube,
)
from formfactory.refine.synthesis import MapCoefficients
from formfactory.structure.reflections import Reflections
from formfactory.structure.symmetry import SymOps

CELL = np.diag([10.0, 12.0, 8.0])


def _gaussian_grid(centres, heights, shape=(40, 48, 32), width=0.6):
    idx = np.indices(shape).reshape(3, -1).T / np.array(shape)
    grid = np.zeros(len(idx))
    for c, h in zip(centres, heights, strict=True):
        d = idx - np.asarray(c)
        d -= np.round(d)  # periodic
        grid += h * np.exp(-np.sum((d @ CELL) ** 2, axis=1) / (2 * width**2))
    return grid.reshape(shape)


def test_peaks_and_holes_are_found_across_the_cell_boundary():
    grid = _gaussian_grid([(0.0, 0.5, 0.5), (0.5, 0.25, 0.75), (0.8, 0.8, 0.1)], [1.0, 0.6, -0.8])
    q = peaks(grid, CELL, n=5)
    assert [round(p["height"], 2) for p in q[:2]] == [1.0, 0.6]
    assert np.allclose(np.mod(q[0]["frac"], 1.0), [0.0, 0.5, 0.5], atol=0.03)  # wraps at x = 0
    h = peaks(grid, CELL, n=5, holes=True)
    assert h[0]["label"] == "Hole1" and abs(h[0]["height"] + 0.8) < 0.03  # off-grid centre
    assert q[0]["height_rms"] > q[1]["height_rms"] > 0


def test_nearest_image_uses_symmetry_images_and_translations():
    ops = SymOps.from_pairs([(np.eye(3), np.zeros(3)), (-np.eye(3), np.zeros(3))])
    label, d, near = _nearest_image(
        np.array([0.95, 0.0, 0.0]), CELL, ["C1"], [[0.1, 0.0, 0.0]], ops
    )
    assert label == "C1" and abs(d - 0.5) < 1e-9  # the point's inversion image at -0.95 = 0.05
    np.testing.assert_allclose(near, [0.05, 0.0, 0.0], atol=1e-12)


def test_cube_round_trips_shape_and_units(tmp_path):
    from _cubes import read_cube

    grid = _gaussian_grid([(0.5, 0.5, 0.5)], [2.0], shape=(10, 12, 7))
    path = tmp_path / "m.cube"
    write_cube(path, grid, CELL, [6], [[5.0, 6.0, 4.0]])
    lines = path.read_text().splitlines()
    assert lines[2].split()[0] == "1" and lines[3].split()[0] == "10"
    assert abs(float(lines[3].split()[1]) - 1.0 / BOHR) < 1e-5  # 10 A / 10 points, in bohr
    values = np.array(" ".join(lines[7:]).split(), dtype=float)
    assert values.size == grid.size
    np.testing.assert_allclose(values.reshape(grid.shape), grid * BOHR**3, rtol=1e-4, atol=1e-8)
    np.testing.assert_allclose(read_cube(path)[1], CELL, atol=1e-4)  # six decimals in bohr


def test_symmetry_equivalent_peaks_are_listed_once():
    ops = SymOps.from_pairs([(np.eye(3), np.zeros(3)), (-np.eye(3), np.zeros(3))])
    grid = _gaussian_grid([(0.2, 0.3, 0.4), (0.8, 0.7, 0.6), (0.5, 0.1, 0.25)], [1.0, 1.0, 0.5])
    q = peaks(grid, CELL, (["C1"], [[0.2, 0.3, 0.1]], ops), n=5)
    assert [round(p["height"], 1) for p in q[:2]] == [1.0, 0.5]  # the inversion image is gone


def test_peaks_are_drawn_next_to_the_model():
    ops = SymOps.from_pairs([(np.eye(3), np.zeros(3)), (-np.eye(3), np.zeros(3))])
    grid = _gaussian_grid([(0.85, 0.7, 0.6)], [1.0])  # inversion image at (0.15, 0.3, 0.4)
    q = peaks(grid, CELL, (["C1"], [[1.2, 0.3, 0.3]], ops), n=1)[0]
    np.testing.assert_allclose(q["frac_near"], [1.15, 0.3, 0.4], atol=0.03)  # image + a
    assert (
        abs(np.linalg.norm((np.array(q["frac_near"]) - [1.2, 0.3, 0.3]) @ CELL) - q["distance"])
        < 1e-9
    )


def test_map_from_the_run_coefficients(iam_run, capsys):
    from _cubes import read_cube

    out, _ = iam_run
    assert (out / "coefficients.npz").exists()
    main(["refine", "map", str(out), "--kind", "difference", "--peaks", "3"])
    text = capsys.readouterr().out
    assert "Q1" in text and "Hole1" in text
    grid, cell = read_cube(out / "difference.cube")
    residual, _ = read_cube(out / "residual.cube")  # written by the engine itself
    np.testing.assert_allclose(grid, residual, atol=2e-5)
    coefficients = MapCoefficients.load(out / "coefficients.npz")
    two, fo, fc = (coefficients.map(kind) for kind in ("2fo-fc", "fo", "fc"))
    np.testing.assert_allclose(two, 2 * fo - fc, atol=1e-8)


def test_a_perfect_twin_fit_has_no_difference_map():
    hkl, (_, fo2, sig) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")

    def engine(values):
        return iam_engine(
            DATA / "twin.ins", Reflections(hkl, values, sig), swat=True, precision="double"
        )

    coefficients = map_coefficients(engine(engine(fo2).fc2()).kernel)
    assert np.abs(coefficients.values("difference")).max() < 1e-10
