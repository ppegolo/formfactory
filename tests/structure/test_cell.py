"""Triclinic cell geometry."""

import numpy as np

from formfactory.structure.cell import Cell, adp_cartesian_to_cif, adp_cif_to_cartesian

TRICLINIC = (4.726, 9.369, 10.239, 88.796, 85.14, 78.90)


def test_the_derived_quantities_follow_the_lattice_vectors():
    cell = Cell.from_parameters(*TRICLINIC)
    np.testing.assert_allclose(cell.lengths, TRICLINIC[:3], atol=1e-10)
    np.testing.assert_allclose(cell.angles, TRICLINIC[3:], atol=1e-8)
    np.testing.assert_allclose(cell.volume, abs(np.linalg.det(cell.matrix)), rtol=1e-12)
    np.testing.assert_allclose(cell.matrix @ cell.inverse, np.eye(3), atol=1e-12)
    np.testing.assert_allclose(cell.reciprocal @ cell.matrix.T, np.eye(3), atol=1e-12)


def test_the_cell_converts_to_a_writable_array_and_multiplies_fractional_coordinates():
    cell = Cell(np.diag([10.0, 11.0, 12.0]))
    as_array = np.asarray(cell, dtype=np.float32)
    assert as_array.dtype == np.float32 and as_array.flags.writeable
    np.testing.assert_array_equal(np.array([[0.5, 0.0, 0.0]]) @ cell, [[5.0, 0.0, 0.0]])


def test_cell_functions_agree_for_a_cell_and_its_array():
    cell = Cell.from_parameters(*TRICLINIC)
    hkl = np.array([[1, 2, 3], [-2, 0, 1]])
    np.testing.assert_allclose(cell.q(hkl), 2 * np.pi * hkl @ np.linalg.inv(cell.matrix).T)
    u = np.array([[0.02, 0.003, 0.001], [0.003, 0.03, 0.002], [0.001, 0.002, 0.025]])
    np.testing.assert_array_equal(
        adp_cif_to_cartesian(u, cell), adp_cif_to_cartesian(u, cell.matrix)
    )
    np.testing.assert_allclose(
        adp_cartesian_to_cif(adp_cif_to_cartesian(u, cell), cell), u, atol=1e-14
    )
