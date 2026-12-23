"""Exact multi-GPU data parallelism over the dynamical model.

:class:`~formfactory.refine.dynamical.model.DynamicalModel` is split by frame.

Every integration block belongs to one frame, and a frame's reflections only receive
contributions from that frame's own blocks. The per-group scale factors are the only coupling
between reflections, so partitioning whole scale groups (``partition_frames``) across devices
gives each rank a disjoint slice of the least squares with no cross-rank term. Each rank needs
only its local backward pass (``shard_model``) plus a ``SUM`` all-reduce of the parameter gradients
(:class:`~formfactory.core.device.Comm`) to recover the exact full-model gradient.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from formfactory.refine.dynamical.data import EDData
    from formfactory.refine.dynamical.model import DynamicalModel


def partition_frames(
    blocks: list[dict], n_frames: int, world_size: int, data: EDData | None = None
) -> list[list[int]]:
    """Balance frames across ``world_size`` ranks by their Bloch-matrix cost.

    Longest-processing-time-first bin packing: every frame's cost is the sum of
    ``n_beams ** 3`` (the eigendecomposition's leading order) over its own blocks, and frames
    are assigned heaviest-first to whichever rank currently carries the least total cost. Frames
    whose reflections share a scale group (``data``) stay together, since the group's scale
    factor couples them.

    Args:
        blocks: ``formfactory.refine.dynamical.model.DynamicalModel.blocks``.
        n_frames: Number of frames.
        world_size: Number of ranks to split across.
        data: The data the blocks were built from; every frame is independent when omitted.

    Returns:
        One list of frame indices per rank, ``world_size`` lists covering every frame exactly once.
    """
    cost = [0.0] * n_frames
    for block in blocks:
        cost[block["frame"]] += block["hkl"].shape[0] ** 3
    unit = list(range(n_frames))

    def find(i: int) -> int:
        while unit[i] != i:
            unit[i] = unit[unit[i]]
            i = unit[i]
        return i

    if data is not None:
        first: dict[int, int] = {}
        for frame, group in zip(data.frame_index, data.groups, strict=True):
            unit[find(int(frame))] = find(first.setdefault(int(group), int(frame)))
    members: dict[int, list[int]] = {}
    for frame in range(n_frames):
        members.setdefault(find(frame), []).append(frame)
    weight = {root: sum(cost[f] for f in frames) for root, frames in members.items()}
    load = [0.0] * world_size
    owned: list[list[int]] = [[] for _ in range(world_size)]
    for root in sorted(members, key=lambda r: weight[r], reverse=True):
        rank = min(range(world_size), key=lambda r: load[r])
        owned[rank].extend(members[root])
        load[rank] += weight[root]
    return owned


def shard_model(model: DynamicalModel, frames: set[int] | list[int]) -> None:
    """Restrict ``model`` in place to the ``frames`` one rank owns (exact data parallelism).

    Drops every block whose frame is not in ``frames`` and zeroes
    ``formfactory.refine.dynamical.model.DynamicalModel.target_mask`` outside them, so
    :meth:`~formfactory.refine.dynamical.model.DynamicalModel.residuals` returns this rank's
    disjoint slice of the full least squares. With ``partition_frames`` and a sum of the gradients
    across the ranks (:class:`~formfactory.core.device.Comm`) after ``backward()``, the single-GPU
    gradient is reproduced to floating-point round-off.

    Args:
        model: Model to restrict; mutated in place.
        frames: Frame indices this rank owns.
    """
    owned = set(int(f) for f in frames)
    model.blocks = [block for block in model.blocks if block["frame"] in owned]
    own_frame = torch.as_tensor(
        np.asarray([int(f) in owned for f in model.data.frame_index[model.used_index]]),
        dtype=model.real_dtype,
        device=model.device,
    )
    model.target_mask = model.target_mask * own_frame
