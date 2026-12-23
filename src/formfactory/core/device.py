"""Torch devices, precision and process groups of the commands that run torch."""

from __future__ import annotations

import atexit
import os
from collections.abc import Callable
from dataclasses import dataclass
from datetime import timedelta
from enum import StrEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.core.errors import InputError
from formfactory.core.experimental import warn_experimental

if TYPE_CHECKING:
    import torch


class Precision(StrEnum):
    """Floating-point precision of a structure-factor or Bloch-wave calculation.

    ``DOUBLE`` is float64 throughout. ``MIXED`` takes the phases in float64, reduced modulo
    2 pi, and does the per-atom trigonometry and the sums in float32. ``SINGLE`` is float32 with
    the phases from integer indices and fractional coordinates reduced modulo 1.
    """

    DOUBLE = "double"
    MIXED = "mixed"
    SINGLE = "single"

    @property
    def dtype(self) -> torch.dtype:
        """The real dtype of the calculation, float64 for ``DOUBLE`` and float32 otherwise."""
        import torch

        return torch.float64 if self is Precision.DOUBLE else torch.float32


def contiguous_shards(n_items: int, world_size: int) -> list[slice]:
    """Split ``n_items`` into ``world_size`` contiguous, near-equal slices, one per rank.

    They cover every item once and in order; the first ``n_items % world_size`` are one item
    longer.

    Args:
        n_items: Number of items to split.
        world_size: Number of ranks to split across.

    Returns:
        ``world_size`` slices.
    """
    base, rem = divmod(n_items, world_size)
    sizes = [base + 1 if r < rem else base for r in range(world_size)]
    bounds = np.cumsum([0, *sizes])
    return [slice(int(bounds[r]), int(bounds[r + 1])) for r in range(world_size)]


def all_reduce_(tensor: torch.Tensor) -> None:
    """Sum a tensor across the default process group, in place.

    Args:
        tensor: Tensor to reduce. Mutated in place.
    """
    import torch

    torch.distributed.all_reduce(tensor, op=torch.distributed.ReduceOp.SUM)


def wait_all() -> None:
    """Wait for every rank of the default process group (``torch.distributed.barrier``)."""
    import torch

    torch.distributed.barrier()


def broadcast_object(value: Any) -> Any:
    """Rank 0's ``value`` on every rank of the default process group.

    Args:
        value: A picklable object; only rank 0's is used.

    Returns:
        Rank 0's ``value``.
    """
    import torch

    box = [value]
    torch.distributed.broadcast_object_list(box, src=0)
    return box[0]


def all_gather_columns(part: torch.Tensor) -> torch.Tensor:
    """Join every rank's ``part`` along its last dimension, in rank order.

    The ranks' parts differ only in the width of the last dimension.

    Args:
        part: This rank's part, a real or complex tensor on the device the process group uses.

    Returns:
        The parts of all ranks end to end, the same on every rank.
    """
    import torch

    world = torch.distributed.get_world_size()
    width = torch.tensor([part.shape[-1]], device=part.device)
    widths = [torch.empty_like(width) for _ in range(world)]
    torch.distributed.all_gather(widths, width)
    sizes = [int(w) for w in widths]
    real = torch.view_as_real(part) if part.is_complex() else part[..., None]
    padded = torch.zeros(
        (*real.shape[:-2], max(sizes), real.shape[-1]), dtype=real.dtype, device=real.device
    )
    padded[..., : real.shape[-2], :] = real
    gathered = [torch.empty_like(padded) for _ in range(world)]
    torch.distributed.all_gather(gathered, padded)
    joined = torch.cat([g[..., :n, :] for g, n in zip(gathered, sizes, strict=True)], dim=-2)
    return torch.view_as_complex(joined.contiguous()) if part.is_complex() else joined[..., 0]


@dataclass(frozen=True)
class Comm:
    """The ranks that split a computation, and how they combine what each holds.

    One rank is the whole computation (the defaults); with several, each rank holds its
    ``share`` of the items and the results of the ranks are summed or joined, so that every
    rank continues with the same numbers as one process holding everything.

    Attributes:
        rank: This process's rank, ``0 <= rank < world``.
        world: Number of ranks.
        reduce: Sums a tensor in place across the ranks (``all_reduce_``).
        gather: Joins the ranks' parts of a tensor along its last dimension
            (``all_gather_columns``).
        sync: Waits for every rank (``wait_all``).
        broadcast: Gives rank 0's object to every rank (``broadcast_object``).
    """

    rank: int = 0
    world: int = 1
    reduce: Callable[[torch.Tensor], None] = all_reduce_
    gather: Callable[[torch.Tensor], torch.Tensor] = all_gather_columns
    sync: Callable[[], None] = wait_all
    broadcast: Callable[[Any], Any] = broadcast_object

    @property
    def is_root(self) -> bool:
        """Whether this is rank 0, which holds what no other rank may count again."""
        return self.rank == 0

    def share(self, n_items: int) -> slice:
        """This rank's contiguous share of ``n_items`` (``contiguous_shards``).

        Args:
            n_items: Number of items to split across the ranks.

        Returns:
            The slice of the items this rank takes.
        """
        return contiguous_shards(n_items, self.world)[self.rank]

    def sum_(self, tensor: torch.Tensor) -> None:
        """Sum a tensor across the ranks, in place; nothing to do for one rank.

        Every rank must call it, in the same order.

        Args:
            tensor: The rank's own sum. Mutated in place.
        """
        if self.world > 1:
            self.reduce(tensor)

    def all_gather(self, part: torch.Tensor) -> torch.Tensor:
        """Join the ranks' parts along the last dimension, in rank order.

        Every rank must call it, in the same order.

        Args:
            part: This rank's part.

        Returns:
            The parts of all ranks end to end, ``part`` itself for one rank.
        """
        return part if self.world == 1 else self.gather(part)

    def from_root(self, value: Any) -> Any:
        """Rank 0's ``value``, the same on every rank.

        Every rank must call it, in the same order.

        Args:
            value: This rank's object; only rank 0's is used.

        Returns:
            Rank 0's ``value``, ``value`` itself for one rank.
        """
        return value if self.world == 1 else self.broadcast(value)

    def barrier(self) -> None:
        """Wait for every rank; nothing to do for one."""
        if self.world > 1:
            self.sync()


def parse_device(device: str) -> str:
    """Resolve ``"auto"`` to ``"cuda"`` with a GPU, else ``"cpu"``; any other device passes through.

    Args:
        device: A torch device string, or ``"auto"``.

    Returns:
        The device string.

    Raises:
        InputError: ``device`` is not a torch device, or is a CUDA or MPS device on a machine
            without one.
    """
    import torch

    if device == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    try:
        kind = torch.device(device).type
    except RuntimeError:
        raise InputError(
            f"device {device} is not a torch device (auto, cpu, cuda, cuda:1, mps)"
        ) from None
    available: dict[str, Callable[[], bool]] = {
        "cuda": torch.cuda.is_available,
        "mps": torch.backends.mps.is_available,
    }
    if kind in available and not available[kind]():
        raise InputError(
            f"device {device}: PyTorch finds no {kind.upper()} device on this "
            "machine; use device cpu or auto"
        )
    return device


def make_deterministic() -> None:
    """Make torch use only deterministic algorithms in this process.

    cuBLAS needs ``CUBLAS_WORKSPACE_CONFIG`` for a reproducible workspace and reads it when it
    creates its first handle, so this has to run before the first matrix product on a GPU; a
    value the environment already holds is kept. An operation with no deterministic
    implementation raises ``RuntimeError`` naming it.
    """
    import torch

    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    torch.use_deterministic_algorithms(True)


def init_distributed(device: str) -> tuple[Comm, str]:
    """Join the process group a launcher (``torchrun``) set up, unless this process is in one.

    The backend is ``nccl`` for a CUDA ``device`` and ``gloo`` otherwise; a CUDA device becomes
    this process's own, ``cuda:$LOCAL_RANK``. A group this call sets up is destroyed when the
    process exits. Rank 0 logs that ``--distributed`` is experimental (``warn_experimental``).

    Args:
        device: Torch device requested for the run.

    Returns:
        This process's place among the ranks and the device it computes on.
    """
    import torch

    cuda = device.startswith("cuda")
    if not torch.distributed.is_initialized():
        torch.distributed.init_process_group("nccl" if cuda else "gloo", timeout=timedelta(hours=4))
        atexit.register(torch.distributed.destroy_process_group)
    rank, world = torch.distributed.get_rank(), torch.distributed.get_world_size()
    if cuda:
        device = f"cuda:{int(os.environ.get('LOCAL_RANK', rank))}"
        torch.cuda.set_device(device)
    if rank == 0:
        warn_experimental("--distributed")
    return Comm(rank, world), device


def ranks(device: str, distributed: bool, deterministic: bool = False) -> tuple[Comm, str]:
    """The ranks of a command and the device this process computes on.

    Args:
        device: Torch device, ``"auto"`` for a GPU if there is one (``parse_device``).
        distributed: Join the process group of a ``torchrun`` launch (``init_distributed``); the
            device is then this rank's own.
        deterministic: Make torch use deterministic algorithms (``make_deterministic``).

    Returns:
        This process's place among the ranks, one rank without ``distributed``, and its device.
    """
    if deterministic:
        make_deterministic()
    device = parse_device(device)
    return init_distributed(device) if distributed else (Comm(), device)
