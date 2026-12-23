"""Integration blocks are padded to a common beam count and solved in batches."""

from __future__ import annotations

import pytest
import torch
from _dynamical_fixtures import toy_model
from helpers import block

from formfactory.core.errors import InputError
from formfactory.refine.dynamical.bloch import bloch_amplitudes
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.dynamical.solver import BlochSolver


@pytest.fixture
def wide_buckets(monkeypatch):
    """Pad every block to a multiple of 64 beams, so that all blocks share one bucket."""
    monkeypatch.setattr(BlochSolver, "BUCKET_WIDTH", 64)


def _model(device="cpu", **settings):
    return toy_model(
        300.0, steps=4.0, g_max=1.0, sg_matrix=0.05, block=2, device=device, **settings
    )


def _buckets(model):
    with torch.no_grad():
        potential = model.potential_grid()
    potential = torch.cat([potential, potential.new_zeros(1)])
    return model.solver.buckets, potential


def test_padded_amplitudes_equal_the_unpadded_ones(wide_buckets):
    model = _model()
    buckets, potential = _buckets(model)
    checked = 0
    for bucket in buckets:
        with torch.no_grad():
            matrix, block_of, _ = model.solver.bucket_matrices(bucket, potential, model.mosaic)
            padded = bloch_amplitudes(matrix, torch.tensor(300.0, dtype=torch.float64))
            for k in range(matrix.shape[0]):
                m = int(torch.count_nonzero(bucket.pad[block_of[k]] == 0))
                alone = bloch_amplitudes(
                    matrix[k, :m, :m], torch.tensor(300.0, dtype=torch.float64)
                )
                torch.testing.assert_close(padded[k, :m], alone, rtol=0, atol=1e-12)
                assert padded[k, m:].abs().max() < 1e-12
                checked += m < matrix.shape[-1]
    assert checked > 0


@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"mosaic": 0.01},
        {"thickness_profile": "ribbon", "thickness_points": 3, "flatness": 0.5},
        {"thickness_model": "tilt"},
        {"solver": "matrix_exp"},
    ],
    ids=["flat", "mosaic", "ribbon", "tilt", "matrix_exp"],
)
@pytest.mark.full
def test_batching_does_not_change_the_intensities_or_gradients(monkeypatch, settings):
    def evaluate(gpu_memory):
        model = _model(gpu_memory=gpu_memory, **settings)
        calculated = model.intensities(checkpoint=False)
        calculated.sum().backward()
        return model, calculated.detach(), block(model._params, "x", model._params.p.grad).clone()

    monkeypatch.setattr(BlochSolver, "BUCKET_WIDTH", 1)
    alone, reference, reference_grad = evaluate(1e-9)
    monkeypatch.setattr(BlochSolver, "BUCKET_WIDTH", 64)
    batched, calculated, grad = evaluate(1e3)

    assert len(alone.solver.buckets) == len(alone.blocks)
    assert len(batched.solver.buckets) < len(batched.blocks)
    torch.testing.assert_close(calculated, reference, rtol=1e-9, atol=0)
    scale = reference_grad.abs().max()
    torch.testing.assert_close(grad, reference_grad, rtol=1e-7, atol=1e-12 * scale)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.full,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device"),
            ],
        ),
    ],
)
@pytest.mark.parametrize(
    "settings",
    [
        {},
        {"mosaic": 0.01},
        {"solver": "matrix_exp"},
        {"thickness_profile": "ribbon"},
        {"solver": "matrix_exp", "thickness_profile": "ribbon", "thickness_points": 3},
    ],
    ids=["eigh", "mosaic", "matrix_exp", "ribbon", "matrix_exp_ribbon"],
)
def test_a_bucket_stays_within_the_memory_budget(monkeypatch, settings, device):
    monkeypatch.setattr(BlochSolver, "BUCKET_WIDTH", 64)
    model = _model(device, **settings)
    solver = model.solver
    n = max(block["hkl"].shape[0] for block in model.blocks)
    model.settings.gpu_memory = 5 * solver.matrix_bytes(-(-n // 64) * 64) / 1e9
    nodes = 2 if model.settings.mosaic > 0 else 1
    buckets = solver.buckets
    assert sum(bucket.flat.shape[0] for bucket in buckets) == len(model.blocks)
    assert len(buckets) > 1
    for bucket in buckets:
        n_blocks, n_beams = bucket.flat.shape[:2]
        n_matrices = nodes * bucket.directions.shape[0]
        assert n_blocks == 1 or n_matrices * solver.matrix_bytes(n_beams) <= solver.budget


def test_the_memory_budget_is_the_option():
    solver = _model().solver
    solver.settings.gpu_memory = 0.5
    assert solver.budget == 0.5e9


@pytest.mark.parametrize(
    ("name", "value", "choices"),
    [
        ("thickness_profile", "lens", "flat, ribbon"),
        ("thickness_model", "Tilt", "crystal, tilt"),
        ("solver", "foo", "eigh, matrix_exp"),
    ],
)
def test_a_setting_outside_the_choices_is_refused_when_the_settings_are_made(name, value, choices):
    with pytest.raises(InputError, match=f"^{name}={value}: not one of {choices}$"):
        DynamicalSettings(**{name: value})


@pytest.mark.parametrize("hermitian", [True, False])
def test_thickness_samples_of_each_matrix(hermitian):
    generator = torch.Generator().manual_seed(0)
    a = torch.randn(5, 6, 6, dtype=torch.complex128, generator=generator) * 0.01
    matrix = a + a.mH
    thickness = torch.rand(5, 3, dtype=torch.float64, generator=generator) * 400
    got = bloch_amplitudes(matrix, thickness, hermitian=hermitian)
    assert got.shape == (5, 3, 6)
    for k in range(5):
        expected = bloch_amplitudes(matrix[k], thickness[k], hermitian=hermitian)
        torch.testing.assert_close(got[k], expected, rtol=1e-10, atol=1e-12)


def test_a_checkpointed_backward_keeps_the_eigendecomposition_and_the_gradient():
    from torch.utils._python_dispatch import TorchDispatchMode

    class CountEigh(TorchDispatchMode):
        calls = 0

        def __torch_dispatch__(self, func, types, args=(), kwargs=None):
            if func is torch.ops.aten._linalg_eigh.default:
                CountEigh.calls += 1
            return func(*args, **(kwargs or {}))

    grads = []
    for checkpoint in (False, True):
        model = _model(mosaic=0.01)
        with CountEigh():
            model.intensities(checkpoint=checkpoint).sum().backward()
        grads.append(model._params.p.grad)
    assert CountEigh.calls == 2 * len(model.solver.buckets)
    assert torch.equal(grads[1], grads[0])
