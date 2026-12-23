"""The sign of the structure-factor phase, against a structure factor written out by hand."""

import numpy as np

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.structurefactor.kernel import StructureFactors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.cell import Cell
from formfactory.structure.reflections import Reflections
from formfactory.structure.structure import Atom, Structure
from formfactory.structure.symmetry import SymOps

#: International Tables Vol. C, Table 6.1.1.4: the four-Gaussian fit of carbon
CARBON = ([2.31, 1.02, 1.5886, 0.865], [20.8439, 10.2075, 0.5687, 51.6512], 0.2156)
FRAC = np.array([[0.1, 0.2, 0.3], [0.37, 0.05, 0.71]])
UISO = 0.02
HKL = np.array(
    [
        [1, 0, 0],
        [-1, 0, 0],
        [0, 1, 0],
        [1, 2, -1],
        [-1, -2, 1],
        [2, 1, 3],
        [3, -2, 1],
        [-3, 2, -1],
        [0, 0, 4],
    ]
)


def _structure():
    """Two carbon atoms in a P1 cell: no inversion centre, so the phases are not 0 or pi."""
    return Structure(
        cell=Cell.from_parameters(6.0, 7.0, 8.0, 80.0, 95.0, 100.0),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3))]),
        atoms=[Atom(f"C{i + 1}", "C", x, uiso=UISO) for i, x in enumerate(FRAC)],
        wavelength=0.71073,
    )


def _by_hand(structure):
    """``F(h) = f(s) exp(-8 pi^2 U s^2) sum_j exp(+2 pi i h.x_j)``, ``s = |h M^-T| / 2``."""
    s2 = (np.linalg.norm(HKL @ np.linalg.inv(structure.cell.matrix).T, axis=1) / 2) ** 2
    a, b, c = CARBON
    f = sum(ai * np.exp(-bi * s2) for ai, bi in zip(a, b, strict=True)) + c
    return f * np.exp(-8 * np.pi**2 * UISO * s2) * np.exp(2j * np.pi * HKL @ FRAC.T).sum(axis=1)


def test_the_structure_factor_is_sum_f_exp_plus_2_pi_i_h_x_to_1e_6():
    structure = _structure()
    expected = _by_hand(structure)
    fc = StructureFactors(structure, HKL).complex_fc(
        iam_form_factors(structure, anomalous=False), table_dtype="float64"
    )
    assert np.all(np.abs(expected.imag) > 0.05 * np.abs(expected))
    np.testing.assert_allclose(fc, expected, rtol=1e-6)
    np.testing.assert_allclose(fc[[0, 3, 7]], np.conj(fc[[1, 4, 6]]), rtol=1e-12)


def test_the_engine_fc_has_the_same_phase_sign_to_1e_6():
    structure = _structure()
    data = Reflections(HKL, np.ones(len(HKL)), np.ones(len(HKL)))
    engine = Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure, anomalous=False),
        device="cpu",
        solvent=None,
        precision="double",
    )
    np.testing.assert_allclose(engine.fc(), _by_hand(structure), rtol=1e-6)
