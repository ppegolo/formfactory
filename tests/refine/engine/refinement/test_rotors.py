"""Methyl and hydroxyl groups (``AFIX 13n``, ``14n``) riding (``n = 3``) or rotating (``n = 7``)
against SHELXL-2025/1.

``riders/MORPHINE.ins`` has two hydroxyl groups (``AFIX 143``) and a methyl group (``AFIX 137``);
``rigid/rigid.hkl`` is its ``F_c^2`` with noise (``tools/make_rigid_group_fixture.py``). The
coordinates below are SHELXL's after ``L.S. 30`` on the two files with the methyl as ``AFIX 133``
(``RIDING``, 199 parameters) and with the hydroxyls as ``AFIX 147`` (``ROTATING``, 202
parameters), with R1 0.01425 and 0.01421 for ``F_o > 4 sigma`` (from their ``.fcf``).
"""

import numpy as np
import pytest
from helpers import DATA, iam_engine

from formfactory.structure.shelx import read_hkl

MORPHINE = DATA.parent / "riders" / "MORPHINE.ins"
RIDING = {
    "H11": (0.694368, 0.923579, 0.291345),
    "H21": (0.787663, 0.680972, 0.509452),
    "H17A": (1.170946, 0.401205, 0.026771),
}
ROTATING = {
    "H11": (0.694650, 0.924222, 0.290630),
    "H21": (0.787560, 0.680427, 0.509811),
    "H17A": (1.170692, 0.401296, 0.026701),
}
# each hydrogen with the atoms of its torsion about the bond to its pivot
TORSIONS = {"H11": ("C2", "C3", "O1"), "H21": ("C5", "C6", "O2"), "H17A": ("C9", "N1", "C17")}


def _engine(tmp_path, hydroxyl, methyl):
    path = tmp_path / "morphine.ins"
    path.write_text(
        MORPHINE.read_text()
        .replace("AFIX 143", f"AFIX {hydroxyl}")
        .replace("AFIX 137", f"AFIX {methyl}")
    )
    return iam_engine(path, read_hkl(DATA.parent / "rigid" / "rigid.hkl"), precision="double")


def _torsion(a, b, c, d):
    axis = (c - b) / np.linalg.norm(c - b)
    v, w = a - b, d - c
    v, w = v - (v @ axis) * axis, w - (w @ axis) * axis
    return np.degrees(np.arctan2(np.cross(axis, v) @ w, v @ w))


def _torsions(eng):
    x = eng.parameters.positions().detach().numpy()
    labels = [a.label for a in eng.parameters.structure.atoms]
    return {
        h: _torsion(*x[[labels.index(k) for k in (*atoms, h)]]) for h, atoms in TORSIONS.items()
    }


@pytest.mark.parametrize(
    ("hydroxyl", "methyl", "rotors", "n_parameters"),
    [(143, 133, 0, 199), (143, 137, 1, 200), (147, 133, 2, 201), (147, 137, 3, 202)],
)
def test_only_rotating_groups_have_a_torsion_parameter(
    tmp_path, hydroxyl, methyl, rotors, n_parameters
):
    p = _engine(tmp_path, hydroxyl, methyl).parameters
    assert p.n_rotors == rotors
    assert p.n_parameters == n_parameters  # SHELXL's count for 143/133, 143/137 and 147/137


@pytest.mark.parametrize(
    ("hydroxyl", "methyl", "shelxl"), [(143, 133, RIDING), (147, 137, ROTATING)]
)
@pytest.mark.full
def test_riding_groups_follow_their_first_hydrogen_and_rotating_groups_refine_it_as_shelxl(
    tmp_path, hydroxyl, methyl, shelxl
):
    eng = _engine(tmp_path, hydroxyl, methyl)
    start = _torsions(eng)
    fit = eng.refine(macrocycles=6, iterations=300)
    turned = {h: abs(t - start[h]) for h, t in _torsions(eng).items()}
    if hydroxyl == 147:
        assert min(turned["H11"], turned["H21"]) > 0.7  # SHELXL turns them by 1.0 and 0.8 degrees
    labels = [a.label for a in eng.parameters.structure.atoms]
    x = eng.parameters.positions().detach().numpy()[[labels.index(h) for h in shelxl]]
    x_shelxl = np.array(list(shelxl.values())) @ eng.parameters.structure.cell.matrix
    deviation = np.linalg.norm(x - x_shelxl, axis=1)
    # SHELXL re-idealises a riding group from its translated first hydrogen in every cycle, which
    # turns the hydroxyls by up to 0.13 degrees, 2e-3 A at the hydrogen
    assert deviation.max() < (1e-4 if hydroxyl == 143 else 5e-4)
    assert fit.R1 == pytest.approx(0.01423, abs=5e-5)
