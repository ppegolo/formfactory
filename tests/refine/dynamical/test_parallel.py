"""Exact frame sharding for multi-GPU data parallelism (formfactory.refine.dynamical.parallel)."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _dynamical_fixtures import WAVELENGTH, toy_model
from helpers import block, run_ranks

from formfactory.refine.dynamical.data import EDData, Frame
from formfactory.refine.dynamical.model import DynamicalModel
from formfactory.refine.dynamical.parallel import partition_frames, shard_model
from formfactory.structure.cell import Cell


def _toy_model(thickness: float, scale_group: np.ndarray | None = None) -> DynamicalModel:
    """The toy crystal with four virtual frames, one scale per frame or per ``scale_group``."""
    frames = [Frame(k + 1, np.array([0.02 * k, 0.0, 1.0]), 1.0, k - 1.5) for k in range(4)]
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    data = EDData(
        cell=Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 90.0, 90.0),
        wavelength=WAVELENGTH,
        frames=frames,
        hkl=np.vstack([hkl] * 4),
        intensity=np.full(16, 100.0),
        sigma=np.full(16, 5.0),
        frame_index=np.repeat(np.arange(4), 4),
        scale_group=scale_group,
    )
    return toy_model(thickness, data=data)


def test_partition_frames_covers_every_frame_exactly_once():
    model = _toy_model(300.0)
    owned = partition_frames(model.blocks, model.data.n_frames, world_size=3)
    assert len(owned) == 3
    flat = sorted(f for rank in owned for f in rank)
    assert flat == list(range(model.data.n_frames))


def test_sharded_forward_sums_to_the_unsharded_forward():
    """Two shards' intensities sum to the unsharded forward."""
    full = _toy_model(300.0)
    with torch.no_grad():
        reference = full.intensities(checkpoint=False)

    owned = partition_frames(full.blocks, full.data.n_frames, world_size=2)
    shards = [_toy_model(300.0) for _ in owned]
    for shard, frames in zip(shards, owned, strict=True):
        shard_model(shard, frames)
    with torch.no_grad():
        total = sum(shard.intensities(checkpoint=False) for shard in shards)
    assert torch.allclose(total, reference, rtol=1e-12, atol=1e-12)


def test_sharded_gradient_sums_to_the_unsharded_gradient():
    """The sum of two shards' gradients, which is what ``Comm.sum_`` computes, is the full one."""
    full = _toy_model(300.0)
    residual, _ = full.residuals()
    (residual**2).sum().backward()
    reference = block(full._params, "x", full._params.p.grad).clone()

    owned = partition_frames(full.blocks, full.data.n_frames, world_size=2)
    total = torch.zeros_like(reference)
    for frames in owned:
        shard = _toy_model(300.0)
        shard_model(shard, frames)
        residual, _ = shard.residuals()
        (residual**2).sum().backward()
        total += block(shard._params, "x", shard._params.p.grad)
    assert torch.allclose(total, reference, rtol=1e-12, atol=1e-12)


def test_scale_groups_spanning_frames_stay_on_one_rank_and_the_loss_is_exact():
    """Frames 0/2 share a scale, as do 1/3: shard losses and gradients sum to the full ones."""
    group = np.tile([0, 1, 0, 1], (4, 1)).T.ravel()
    full = _toy_model(300.0, group)
    residual, _ = full.residuals()
    loss = (residual**2).sum()
    loss.backward()
    reference = block(full._params, "x", full._params.p.grad).clone()

    owned = partition_frames(full.blocks, full.data.n_frames, world_size=2, data=full.data)
    assert all(len({int(group[4 * f]) for f in frames}) <= 1 for frames in owned)
    total_loss, total = 0.0, torch.zeros_like(reference)
    for frames in owned:
        shard = _toy_model(300.0, group)
        shard_model(shard, frames)
        residual, _ = shard.residuals()
        part = (residual**2).sum()
        part.backward()
        total_loss += float(part.detach())
        total += block(shard._params, "x", shard._params.p.grad)
    assert total_loss == pytest.approx(float(loss.detach()), rel=1e-12)
    assert torch.allclose(total, reference, rtol=1e-10, atol=1e-12)


@pytest.mark.full
def test_sharded_lbfgs_matches_unsharded_lbfgs():
    """Two ranks with disjoint frame shards land at the single-process result."""
    reference_model = _toy_model(300.0)
    reference_model.refine(thickness=False, iterations=10)
    reference = block(reference_model._params, "x").detach().clone()

    def rank(comm):
        model = _toy_model(300.0)
        owned = partition_frames(model.blocks, model.data.n_frames, comm.world)
        shard_model(model, owned[comm.rank])
        model.refine(thickness=False, iterations=10, comm=comm)
        return block(model._params, "x").detach().clone()

    for x in run_ranks(2, rank):
        assert torch.allclose(x, reference, rtol=1e-8, atol=1e-10)


def test_a_rank_without_frames_takes_part_with_a_zero_share():
    """One scale for all frames: rank 1 owns none, and both ranks land at the unsharded result."""
    group = np.zeros(16, dtype=int)
    reference_model = _toy_model(300.0, group)
    reference_model.refine(iterations=3)
    reference = block(reference_model._params, "x").detach().clone()

    def rank(comm):
        model = _toy_model(300.0, group)
        owned = partition_frames(model.blocks, model.data.n_frames, comm.world, model.data)
        shard_model(model, owned[comm.rank])
        model.refine(iterations=3, comm=comm)
        return owned[comm.rank], block(model._params, "x").detach().clone()

    (frames, x), (empty, x_empty) = run_ranks(2, rank)
    assert (frames, empty) == ([0, 1, 2, 3], [])
    assert torch.allclose(x, reference, rtol=1e-8, atol=1e-10)
    assert torch.equal(x_empty, x)


def test_a_non_finite_gradient_on_one_rank_switches_the_solver_of_every_rank():
    """Rank 1's eigh gradient turns non-finite after the first evaluation: both ranks take the
    matrix exponential, so that they keep calling the same collectives."""

    def rank(comm):
        model = _toy_model(300.0)
        shard_model(
            model, partition_frames(model.blocks, model.data.n_frames, comm.world)[comm.rank]
        )
        if comm.rank == 1:
            residuals, calls = model.residuals, []

            def poisoned(**kwargs):
                value, scaled = residuals(**kwargs)
                calls.append(1)
                if len(calls) > 1 and model.solver.hermitian:
                    # zero in value, NaN in the gradient of every parameter
                    value = value + 0.0 * torch.sqrt(0.0 * model._params.p.sum())
                return value, scaled

            model.residuals = poisoned
        model.refine(thickness=False, iterations=2, comm=comm)
        return model.settings.solver

    assert run_ranks(2, rank) == ["matrix_exp", "matrix_exp"]
