"""Parity tests for the compiled ``formfactory._kernels`` extension against the torch reference.

Skipped entirely if the extension was not built
(``formfactory.core.native.kernels`` is ``None``); run the suite once with the
extension present and once with ``FORMFACTORY_NO_KERNELS=1`` to exercise both branches end to end.
"""

from __future__ import annotations

import numpy as np
import pytest
from helpers import random_density

from formfactory.core import native
from formfactory.formfactors.partition.atoms import free_atom_radial_table, free_atom_table_stack
from formfactory.formfactors.partition.grid_density import LocalDensity
from formfactory.formfactors.partition.hirshfeld import HirshfeldQuadrature, hirshfeld_expansion
from formfactory.model.basis import AuxBasis
from formfactory.model.density import RIDensity
from formfactory.structure.constants import BOHR

pytestmark = pytest.mark.skipif(native.kernels is None, reason="formfactory._kernels is not built")

NUMBERS = np.array([8, 1, 1, 6, 7])
POSITIONS = np.array(
    [[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [1.5, 1.2, 0.4], [-1.1, 0.5, 1.3]]
)


def test_the_stockholder_weight_of_the_kernels_is_the_torch_one(monkeypatch):
    density = random_density(7, NUMBERS, POSITIONS)
    cell = np.array([[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.2, 0.3, 7.0]])
    quadrature = HirshfeldQuadrature(density, 1.5, cell=cell, lmax=6)
    shares = [quadrature.share(t) for t in range(len(NUMBERS))]
    monkeypatch.setattr(native, "kernels", None)
    for t, share in enumerate(shares):
        np.testing.assert_allclose(quadrature.share(t), share, rtol=1e-13, atol=0)


def test_hirshfeld_expansion_with_and_without_kernels_agree(monkeypatch):
    density = random_density(7, NUMBERS, POSITIONS)
    cell = np.array([[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.2, 0.3, 7.0]])
    rng = np.random.default_rng(3)
    q = rng.normal(size=(10, 3))
    q = q / np.linalg.norm(q, axis=1, keepdims=True) * rng.uniform(0.05, 1.2, size=10)[:, None]

    with_kernels = hirshfeld_expansion(density, 1.5, cell=cell, lmax=6)
    ff_with = with_kernels.form_factors(q)

    monkeypatch.setattr(native, "kernels", None)
    without_kernels = hirshfeld_expansion(density, 1.5, cell=cell, lmax=6)
    ff_without = without_kernels.form_factors(q)

    np.testing.assert_allclose(ff_with, ff_without, atol=1e-11 * np.abs(ff_without).max())


def test_local_density_matches_direct_gaussian_sum():
    basis = AuxBasis.build(np.array([8]))
    coeffs = np.zeros(basis.nao)
    coeffs[0] = 1.0
    density = RIDensity(basis, np.zeros((1, 3)), coeffs)
    evaluate = LocalDensity(basis, density.positions, density.coeffs, "cpu")

    pts = np.array([[0.0, 0.0, 0.0], [0.5, 0.0, 0.0], [0.0, 0.3, 0.2]])
    rho = evaluate(pts, pts.min(axis=0), pts.max(axis=0))

    ell, exps, coeffs_s = int(basis.shell_l[0]), basis.shell_exps[0], basis.shell_coeffs[0]
    c2s = basis.cart2sph(ell)
    poly = coeffs[: 2 * ell + 1] @ c2s.T
    r2 = (pts / BOHR) ** 2
    r2 = r2.sum(axis=1)
    radial = (coeffs_s[None, :] * np.exp(-np.outer(r2, exps))).sum(axis=1)
    expected = radial * poly[0]
    np.testing.assert_allclose(rho, expected, atol=1e-13 * np.abs(expected).max())


def test_free_atom_total_own_follows_np_interp_across_both_segments_of_the_radial_grid():
    z = 8
    radii, rho = free_atom_radial_table(z)
    nodes = radii[[1, 2, 1999, 2000, 2001, 5000, len(radii) - 2]]
    x = np.concatenate(
        [
            nodes,
            np.nextafter(nodes, 0.0),
            np.nextafter(nodes, 30.0),
            [np.nextafter(1.0, 0.0), 1.0, np.nextafter(radii[-1], 0.0)],
            np.random.default_rng(0).uniform(0.0, radii[-1], 5000),
        ]
    )
    points = np.column_stack([x, np.zeros_like(x), np.zeros_like(x)])
    out = native.kernels.free_atom_total_own(
        points, np.zeros((1, 3)), *free_atom_table_stack([z]), np.zeros(1, dtype=np.int64)
    )[:, 1]
    np.testing.assert_allclose(
        out, np.interp(x, radii, rho, right=0.0), rtol=0, atol=1e-13 * np.abs(rho).max()
    )


def test_the_radial_grid_is_the_two_uniform_segments_the_kernels_index():
    from formfactory.formfactors.partition.atoms import RADII

    k = np.arange(len(RADII))
    np.testing.assert_allclose(
        RADII, np.where(k < 2000, k / 2000.0, 1.0 + (k - 2000) / 400.0), rtol=1e-14, atol=0
    )


def test_a_radial_grid_of_another_length_is_refused():
    radii, table = free_atom_table_stack(np.unique(NUMBERS))
    row = np.searchsorted(np.unique(NUMBERS), NUMBERS)
    short = (np.ascontiguousarray(radii[:-1]), np.ascontiguousarray(table[:, :-1]), row)
    with pytest.raises(
        ValueError,
        match="^radii must be formfactory.formfactors.partition.atoms."
        "RADII: 9601 points, 2000 intervals to 1 Bohr and 7600 "
        "to 20 Bohr; got 9600 points$",
    ):
        native.kernels.free_atom_total_own(np.ones((3, 3)), POSITIONS / BOHR, *short)
