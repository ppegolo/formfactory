"""Atomic grids and free-atom densities: regression data and quadrature checks."""

from __future__ import annotations

import numpy as np
from _golden import check

from formfactory.formfactors.partition import atoms, grid

ELEMENTS = [("H", 1), ("C", 6), ("O", 8), ("S", 16), ("Fe", 26), ("I", 53)]


def _sort_key(points: np.ndarray, weights: np.ndarray) -> np.ndarray:
    radii = np.linalg.norm(points, axis=1)
    return np.lexsort((points[:, 2], points[:, 1], points[:, 0], weights, radii))


def test_atomic_grid_integrates_a_polynomial_exactly():
    """No pyscf: ``int (3x^2 - r^2) dr`` over a ball vanishes by symmetry, any level."""
    offsets, weights = grid.atomic_grid(8, level=2)
    r2 = np.einsum("ij,ij->i", offsets, offsets)
    integral = np.sum(weights * (3 * offsets[:, 0] ** 2 - r2))
    assert abs(integral) < 1e-8 * np.sum(weights * r2)


def test_atomic_grid_integrates_a_gaussian_close_to_its_analytic_value():
    """``int exp(-r^2) dr == pi^1.5`` over all space, to quadrature accuracy."""
    offsets, weights = grid.atomic_grid(6, level=3)
    r2 = np.einsum("ij,ij->i", offsets, offsets) / grid.BOHR**2
    integral = np.sum(weights * np.exp(-r2))
    assert abs(integral - np.pi**1.5) < 1e-6 * np.pi**1.5


def test_free_atom_density_integrates_to_the_electron_count():
    """``4 pi int r^2 rho(r) dr == Z`` (or ``Z`` minus the ECP core) on a fine radial grid."""
    for z, electrons in [(8, 8.0), (16, 16.0), (37, 37 - 28.0)]:
        radii, rho = atoms.free_atom_radial_table(z)
        n = 4.0 * np.pi * np.trapezoid(radii**2 * rho, radii)
        assert abs(n - electrons) < 1e-3 * electrons


def test_atomic_grid_regression():
    """Point count and a few moments of the grid, which do not depend on the point order."""
    for symbol, z in ELEMENTS:
        for level in (0, 3):
            points, weights = grid.atomic_grid(z, level=level)
            r2 = np.einsum("ij,ij->i", points, points)
            moments = [
                len(points),
                weights.sum(),
                weights @ r2,
                weights @ np.exp(-r2),
                weights @ points[:, 0] ** 4,
                weights @ (points[:, 0] * points[:, 1] * points[:, 2]),
            ]
            check(f"grid_{symbol}_{level}", moments)


def test_free_atom_density_regression():
    for z in (1, 6, 16, 37, 56, 86):
        radii, rho = atoms.free_atom_radial_table(z)
        check(f"free_atom_table_{z}", np.stack([radii[::97], rho[::97]]))
        check(f"free_atom_density_{z}", atoms.free_atom_density(z, np.linspace(0.0, 12.0, 97)))
