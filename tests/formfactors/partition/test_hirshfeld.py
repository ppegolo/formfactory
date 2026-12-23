"""RI and Hirshfeld form factors: in-repo references, regression data, batch independence."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _fourier import reference_ri_form_factors
from _golden import check
from helpers import NUMBERS, q_vectors, random_density
from scipy.special import sph_harm_y

from formfactory.formfactors.partition.harmonics import harmonics
from formfactory.formfactors.partition.hirshfeld import hirshfeld_expansion, periodic_images
from formfactory.formfactors.partition.ri import RIExpansion
from formfactory.model.basis import effective_charge

CELL = np.array([[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.2, 0.3, 7.0]])


def test_harmonics_match_scipy():
    lmax = 12
    directions = np.vstack([q_vectors(3.0, n=200), [[0.0, 0.0, 1.0], [0.0, 0.0, -2.0]]])
    theta = np.arccos(directions[:, 2] / np.linalg.norm(directions, axis=1))
    phi = np.arctan2(directions[:, 1], directions[:, 0])
    ref = np.stack(
        [sph_harm_y(ell, m, theta, phi) for ell in range(lmax + 1) for m in range(-ell, ell + 1)],
        axis=1,
    )
    np.testing.assert_allclose(harmonics(lmax, directions).numpy(), ref, atol=1e-12)


def test_harmonics_keep_the_precision_and_treat_a_zero_vector_as_the_z_axis():
    import torch

    directions = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 1.0], [0.3, -0.2, 0.7]])
    double = harmonics(4, directions)
    assert double.dtype == torch.complex128
    np.testing.assert_array_equal(double[0].numpy(), double[1].numpy())
    single = harmonics(4, torch.as_tensor(directions, dtype=torch.float32))
    assert single.dtype == torch.complex64
    np.testing.assert_allclose(single.numpy(), double.numpy(), atol=1e-6)


def _interpolated_sum(expansion, q):
    """``sum_lm i^l S_lm(q_hat) F_lm(|q|)`` from the table, with ``S_lm`` built from scipy."""
    first, weights = expansion.radial_nodes(q)
    theta = np.arccos(q[:, 2] / np.linalg.norm(q, axis=1))
    phi = np.arctan2(q[:, 1], q[:, 0])
    lm = [(ell, m) for ell in range(expansion.lmax + 1) for m in range(-ell, ell + 1)]
    y = np.stack([sph_harm_y(ell, m, theta, phi) for ell, m in lm], axis=1)
    m = np.array([m for _, m in lm])
    s = np.where(m > 0, np.sqrt(2) * y.real, np.where(m < 0, np.sqrt(2) * y.imag, y.real))
    phase = 1j ** np.array([ell for ell, _ in lm])
    radial = expansion.radial.numpy()
    return np.stack(
        [
            np.einsum("k,l,kla->a", weights[i], phase * s[i], radial[first[i] : first[i] + 4])
            for i in range(len(q))
        ]
    )


def test_the_hirshfeld_table_is_an_interpolated_sum_over_harmonics_and_radial_nodes():
    expansion = hirshfeld_expansion(random_density(1), 2.5, cell=CELL, lmax=6)
    q = q_vectors(2.5, n=12)
    ref = _interpolated_sum(expansion, q)
    np.testing.assert_allclose(expansion.form_factors(q), ref, atol=1e-12 * np.abs(ref).max())


def test_the_evaluator_moves_across_windows_of_radial_nodes(monkeypatch):
    from formfactory.formfactors.partition import hirshfeld

    expansion = hirshfeld_expansion(random_density(1), 2.5, cell=CELL, lmax=6)
    q = q_vectors(2.5, n=300, seed=1)
    ref = _interpolated_sum(expansion, q)
    for nodes in (1, 5, 1000):
        monkeypatch.setattr(hirshfeld, "_WINDOW_NODES", nodes)
        np.testing.assert_allclose(expansion.form_factors(q), ref, atol=1e-12 * np.abs(ref).max())


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_evaluator_on_a_gpu_is_the_interpolated_sum(monkeypatch):
    from formfactory.formfactors.partition import hirshfeld

    expansion = hirshfeld_expansion(random_density(1), 2.5, cell=CELL, lmax=6)
    q = q_vectors(2.5, n=300, seed=1)
    ref = _interpolated_sum(expansion, q)
    for nodes in (1, 5, 1000):
        monkeypatch.setattr(hirshfeld, "_WINDOW_NODES", nodes)
        got = expansion.evaluator("cuda", torch.complex128)(q).cpu().numpy()
        np.testing.assert_allclose(got, ref, atol=1e-12 * np.abs(ref).max())


def test_the_evaluator_keeps_no_tensor_between_calls():
    import torch

    expansion = hirshfeld_expansion(random_density(1), 2.5, cell=CELL, lmax=6)
    evaluate = expansion.evaluator("cpu", torch.complex64)
    q = q_vectors(2.5, n=12)
    first = evaluate(q)
    assert not any(torch.is_tensor(cell.cell_contents) for cell in evaluate.__closure__)
    np.testing.assert_array_equal(evaluate(q).numpy(), first.numpy())


def test_ri_form_factors_match_the_full_fourier_transform():
    density = random_density(1)
    q = np.vstack([np.zeros((1, 3)), [[0.0, 0.0, 1.3]], q_vectors(3.0)])
    ref = reference_ri_form_factors(density, q)
    np.testing.assert_allclose(
        RIExpansion(density, None).form_factors(q), ref, atol=1e-10 * np.abs(ref).max()
    )


def test_ri_form_factors_subset_matches_full_columns():
    density = random_density(1)
    q = q_vectors(3.0)
    atoms = np.array([3, 0])
    full = RIExpansion(density, None).form_factors(q)
    subset = RIExpansion(density, atoms).form_factors(q)
    np.testing.assert_allclose(subset, full[:, atoms], atol=0)


def test_hirshfeld_batch_follows_the_free_device_memory(monkeypatch):
    from formfactory.formfactors.partition import hirshfeld

    n_pts, k_max, n_lm = 5000, 300, 49
    monkeypatch.setattr(hirshfeld, "_free_device_bytes", lambda device: 1 << 40)
    assert hirshfeld._hirshfeld_batch(n_pts, k_max, n_lm, "cuda") > 1
    monkeypatch.setattr(hirshfeld, "_free_device_bytes", lambda device: 1)
    assert hirshfeld._hirshfeld_batch(n_pts, k_max, n_lm, "cuda") == 1


def test_hirshfeld_expansion_is_independent_of_the_batch_size(monkeypatch):
    from formfactory.formfactors.partition import hirshfeld

    density = random_density(1)
    q = q_vectors(2.5, n=15)
    kwargs = dict(cell=CELL, lmax=6)
    reference = hirshfeld_expansion(density, 2.5, **kwargs).form_factors(q)
    atol = 1e-12 * np.abs(reference).max()
    monkeypatch.setattr(hirshfeld, "_batched", lambda device: True)
    default = hirshfeld_expansion(density, 2.5, device="cpu", **kwargs).form_factors(q)
    np.testing.assert_allclose(default, reference, atol=atol)
    for batch in (1, 2):
        monkeypatch.setattr(hirshfeld, "_hirshfeld_batch", lambda *args, batch=batch: batch)
        ff = hirshfeld_expansion(density, 2.5, device="cpu", **kwargs).form_factors(q)
        np.testing.assert_allclose(ff, reference, atol=atol)


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_the_float32_gpu_build_is_the_float64_one_to_1e_6():
    density = random_density(1)
    q = q_vectors(2.5, n=15)
    kwargs = dict(cell=CELL, lmax=6)
    reference = hirshfeld_expansion(density, 2.5, **kwargs).form_factors(q)
    gpu = hirshfeld_expansion(density, 2.5, device="cuda", **kwargs).form_factors(q)
    np.testing.assert_allclose(gpu, reference, atol=1e-6 * np.abs(reference).max())


def test_a_thin_cell_takes_every_periodic_copy_within_reach(monkeypatch):
    """A 3.5 Å axis takes more than one copy on either side: one copy is not exact (here
    1e-5 relative), one more than the count changes nothing."""
    from formfactory.formfactors.partition import hirshfeld

    cell = np.array([[3.5, 0.0, 0.0], [0.0, 9.0, 0.0], [0.0, 0.0, 9.0]])
    density = random_density(1)
    counts = periodic_images(density, cell, 6.0, 1e-8)
    assert counts[0] > counts[1] >= 1
    q = q_vectors(2.5, n=15)
    ff = hirshfeld_expansion(density, 2.5, cell=cell, lmax=6).form_factors(q)
    monkeypatch.setattr(hirshfeld, "periodic_images", lambda *args: counts + 1)
    more = hirshfeld_expansion(density, 2.5, cell=cell, lmax=6).form_factors(q)
    np.testing.assert_allclose(ff, more, atol=1e-12 * np.abs(more).max())
    monkeypatch.setattr(hirshfeld, "periodic_images", lambda *args: np.ones(3, dtype=int))
    fewer = hirshfeld_expansion(density, 2.5, cell=cell, lmax=6).form_factors(q)
    assert np.abs(fewer - ff).max() > 1e-6 * np.abs(ff).max()


def test_hirshfeld_expansion_regression():
    from formfactory.formfactors.scattering.iam import MOTT_BETHE, mott_bethe
    from formfactory.structure.constants import BOHR

    density = random_density(1)
    q = q_vectors(2.5, n=15)
    expansion = hirshfeld_expansion(density, 2.5, cell=CELL, lmax=6)
    xray = expansion.form_factors(q)
    charges = np.array([effective_charge(int(z)) for z in NUMBERS], dtype=float)
    electron = mott_bethe(charges, xray, np.linalg.norm(q, axis=1))
    check("hirshfeld_xray", xray)
    check("hirshfeld_charges", charges)
    # the stored electron form factors are 4π (Z - f) / q² in atomic units, q in bohr⁻¹
    check("hirshfeld_electron", electron / (MOTT_BETHE * 4 * np.pi * BOHR**2))


def test_expansions_at_nearby_q_max_agree_where_both_are_defined():
    density = random_density(1)
    q = q_vectors(2.4, n=10)
    first = hirshfeld_expansion(density, 2.5, lmax=4)
    second = hirshfeld_expansion(density, 2.6, lmax=4)
    assert second.q_max > first.q_max
    np.testing.assert_allclose(second.form_factors(q), first.form_factors(q), rtol=0, atol=1e-12)


def test_a_table_reaches_every_q_up_to_the_q_max_it_was_built_for():
    from formfactory.formfactors.partition.hirshfeld import (
        HirshfeldExpansion,
        HirshfeldQuadrature,
        _table_nodes,
    )

    step = HirshfeldQuadrature.q_step
    for q_max in np.arange(1, 2000) * 0.01:
        radial = torch.zeros((_table_nodes(q_max, step), 1, 1), dtype=torch.float64)
        first, _ = HirshfeldExpansion(radial, step).radial_nodes(np.array([[0.0, 0.0, q_max]]))
        assert first[0] + 4 <= len(radial)


def test_the_shell_expansions_kept_are_bounded():
    from formfactory.formfactors.partition.hirshfeld import _shell_expansion

    _shell_expansion.cache_clear()
    first = _shell_expansion(1, 1, 2, 0.02, 4)
    for n_nodes in range(8, 72, 4):
        _shell_expansion(1, 1, 2, 0.02, n_nodes)
    assert _shell_expansion.cache_info().currsize == 16
    assert _shell_expansion(1, 1, 2, 0.02, 4) is not first
    _shell_expansion.cache_clear()
