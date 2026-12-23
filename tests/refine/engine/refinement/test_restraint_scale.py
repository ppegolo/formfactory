"""The scale of the restraints against a refinement with SHELXL (2025/1).

SHELXL weights the restraints by ``K = sum w (Fo^2 - k Fc^2)^2 / n`` over the ``n`` unique
reflections, not by the ``GooF^2`` of the ``n - p`` degrees of freedom. The data are the ``Fc^2``
of ``TRUE`` at 1.4 Å with seeded noise; ``START`` has ``RIGU`` and ``SIMU`` restraints and fixed
weights. The ADPs below are those of the ``.res`` of SHELXL after ``L.S. 40`` (644 reflections, 49
parameters, GooF 0.828). The engine merges the data itself, so the test needs no SHELXL; with
``GooF^2`` in place of ``K`` the ADPs differ from SHELXL's by 2.5e-3, outside the tolerance.
"""

import numpy as np
import pytest
from helpers import iam_engine

from formfactory._cli.cli import main
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx

HEADER = """TITL scale
CELL 0.71073 12.0 13.0 14.0 90 105 90
ZERR 1 0.001 0.001 0.001 0 0 0
LATT 1
SFAC C H N O S
UNIT 4 8 4 4 4
{cards}FVAR {scale}
{atoms}HKLF 4
END
"""

TRUE = """C4 1 0.19585 0.43462 0.20706 11.0 0.03
C3 1 0.25925 0.35000 0.25142 11.0 0.045
O1 4 0.27532 0.15385 0.22184 11.0 0.02669 0.04380 =
  0.04450 -0.00210 0.01772 0.00102
C1 1 0.38314 0.19231 0.24773 11.0 0.02291 0.03053 =
  0.05000 0.01605 -0.00159 -0.00201
N1 3 0.36707 0.28846 0.27731 11.0 0.14967 0.04082 =
  0.09672 -0.00579 0.07810 0.01684
S1 5 0.47943 0.34231 0.37344 11.0 0.02713 0.06232 =
  0.04918 0.01825 0.01612 0.01326
C5 1 0.58956 0.40385 0.46218 11.0 0.06
"""

START = """C4 1 0.20401 0.42440 0.20873 11.0 0.0450
C3 1 0.25698 0.34819 0.25056 11.0 0.0675
O1 4 0.26724 0.15292 0.21838 11.0 0.04004 0.06570 =
  0.06675 -0.00210 0.01772 0.00102
C1 1 0.39643 0.19321 0.24632 11.0 0.03436 0.04580 =
  0.07500 0.01605 -0.00159 -0.00201
N1 3 0.36594 0.28579 0.27309 11.0 0.22451 0.06123 =
  0.14508 -0.00579 0.07810 0.01684
S1 5 0.47787 0.34424 0.37249 11.0 0.04070 0.09348 =
  0.07377 0.01825 0.01612 0.01326
C5 1 0.59339 0.40305 0.46228 11.0 0.0900
"""

# U^ij of the .res of SHELXL: U11 U22 U33 U23 U13 U12
SHELXL = {
    "O1": [0.02622, 0.05543, 0.04536, -0.00003, 0.01739, 0.00306],
    "C1": [0.04143, 0.02517, 0.05172, 0.01083, 0.00506, 0.00786],
    "N1": [0.11608, 0.04800, 0.09413, -0.00635, 0.06208, 0.01448],
    "S1": [0.02885, 0.06435, 0.05509, 0.01975, 0.01806, 0.01454],
}


def write_data(tmp_path):
    """``m.ins`` and ``m.hkl`` of the test, the data being the ``Fc^2`` of ``TRUE`` with noise."""
    truth = tmp_path / "true.ins"
    truth.write_text(HEADER.format(cards="", scale=1.0, atoms=TRUE))
    grid = np.arange(-6, 7)
    hkl = np.array(np.meshgrid(grid, grid, np.arange(-7, 8), indexing="ij")).reshape(3, -1).T
    d = 2 * np.pi / np.linalg.norm(read_shelx(truth).cell.q(hkl), axis=1).clip(1e-9)
    hkl = hkl[(d > 1.4) & np.any(hkl != 0, axis=1)]
    ones = np.ones(len(hkl))
    fc2 = np.asarray(iam_engine(truth, Reflections(hkl, ones, ones)).fc2())
    fc2 *= 2000 / fc2.max()
    sigma = np.round(0.03 * fc2 + 1.0, 2)
    fo2 = np.round(fc2 + np.random.default_rng(5).normal(size=len(fc2)) * sigma, 2)
    rows = (
        f"{i:4d}{j:4d}{k:4d}{f:8.2f}{s:8.2f}"
        for (i, j, k), f, s in zip(hkl, fo2, sigma, strict=True)
    )
    (tmp_path / "m.hkl").write_text("\n".join(rows) + "\n   0   0   0    0.00    0.00\n")
    cards = "RIGU 0.01 0.02\nSIMU 0.02 0.04 2.2\nSHEL 99 1.9\nWGHT 0.02 0\nL.S. 40\n"
    (tmp_path / "m.ins").write_text(HEADER.format(cards=cards, scale=0.5, atoms=START))


@pytest.mark.full
def test_restraints_are_scaled_by_the_mean_weighted_squared_residual(tmp_path):
    write_data(tmp_path)
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "m.ins"),
            str(tmp_path / "m.hkl"),
            str(tmp_path / "run"),
            "--ff",
            "iam",
            "--cycles",
            "15",
            "--merge",
            "engine",
            "--device",
            "cpu",
            "--precision",
            "double",
            "--maps",
            "off",
            "--su-parameters",
            "0",
        ]
    )
    atoms = {a.label: a for a in read_shelx(tmp_path / "run" / "refined.res").atoms}
    rows, cols = [0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1]
    ours = np.array([atoms[label].aniso[rows, cols] for label in SHELXL])
    np.testing.assert_allclose(ours, list(SHELXL.values()), atol=1e-3)
