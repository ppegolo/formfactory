"""The ranks of a computation: shares, sums and gathers (formfactory.core.device)."""

from __future__ import annotations

import os
import re

import numpy as np
import pytest
import torch
import torch.multiprocessing as mp
from helpers import DATA, free_port, run_distributed

from formfactory._cli.cli import main
from formfactory.core.device import Comm, contiguous_shards, make_deterministic
from formfactory.tables.read import read_tsc

WIDTHS = (3, 2)


def _part(rank: int) -> torch.Tensor:
    """Rank ``rank``'s share of a ``(4, 2, 5)`` complex table."""
    start = sum(WIDTHS[:rank])
    columns = torch.arange(start, start + WIDTHS[rank], dtype=torch.float64)
    base = torch.arange(8, dtype=torch.float64).reshape(4, 2, 1)
    return torch.complex(base * 10 + columns, -base - columns / 7)


def _gather_worker(rank: int, world_size: int, port: int, queue: mp.Queue) -> None:
    torch.distributed.init_process_group(
        backend="gloo", rank=rank, world_size=world_size, init_method=f"tcp://127.0.0.1:{port}"
    )
    comm = Comm(rank, world_size)
    total = torch.full((2,), float(rank + 1))
    comm.sum_(total)
    weights = comm.all_gather(torch.arange(3.0 - rank) + 10 * rank)
    queue.put((rank, (comm.all_gather(_part(rank)).numpy().copy(), total.numpy(), weights.numpy())))
    torch.distributed.destroy_process_group()


def test_a_comm_takes_its_contiguous_share_of_the_items():
    shares = [Comm(rank, 3).share(8) for rank in range(3)]
    assert shares == contiguous_shards(8, 3) == [slice(0, 3), slice(3, 6), slice(6, 8)]


def test_make_deterministic_sets_the_cublas_workspace_unless_the_environment_has_one(
    torch_determinism,
):
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    torch.use_deterministic_algorithms(False)
    make_deterministic()
    assert torch.are_deterministic_algorithms_enabled()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":16:8"
    make_deterministic()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":16:8"


def test_one_rank_is_the_root_and_keeps_what_it_holds():
    comm = Comm()
    value = torch.arange(3.0)
    comm.sum_(value)
    assert comm.is_root and not Comm(1, 2).is_root
    assert torch.equal(value, torch.arange(3.0))
    assert comm.all_gather(value) is value


@pytest.mark.full
def test_two_processes_sum_and_join_what_each_holds_in_rank_order():
    ctx = mp.get_context("spawn")
    queue = ctx.Queue()
    port = free_port()
    procs = [ctx.Process(target=_gather_worker, args=(rank, 2, port, queue)) for rank in range(2)]
    for p in procs:
        p.start()
    results = dict(queue.get(timeout=60) for _ in procs)
    for p in procs:
        p.join(timeout=60)

    expected = torch.cat([_part(0), _part(1)], dim=-1).numpy()
    assert set(results) == {0, 1}
    for joined, total, weights in results.values():
        assert joined.shape == (4, 2, sum(WIDTHS))
        assert (joined == expected).all()
        assert total.tolist() == [3.0, 3.0]
        assert weights.tolist() == [0.0, 1.0, 2.0, 10.0, 11.0]


@pytest.mark.full
def test_distributed_table_equals_the_single_process_table(tmp_path, tiny_model):
    commands = [
        [
            "tsc",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / f"{mode}.tsc"),
            "--device",
            "cpu",
            "--model",
            str(tiny_model),
            *flags,
        ]
        for mode, flags in (("single", []), ("sharded", ["--distributed"]))
    ]
    main(commands[0])
    run_distributed(commands[1:])
    (hkl, values, labels), (hkl_s, values_s, labels_s) = (
        read_tsc(tmp_path / f"{mode}.tsc") for mode in ("single", "sharded")
    )
    assert labels_s == labels
    np.testing.assert_array_equal(hkl_s, hkl)
    np.testing.assert_allclose(values_s, values, rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    ("device", "message"),
    [
        ("gpu", "device gpu is not a torch device"),
        (
            "cuda:1",
            "device cuda:1: PyTorch finds no CUDA device on this machine; use device cpu or auto",
        ),
        ("mps", "device mps: PyTorch finds no MPS device on this machine; use device cpu or auto"),
    ],
)
def test_a_device_that_cannot_be_used_is_an_input_error(monkeypatch, device, message):
    import torch

    from formfactory.core.device import parse_device
    from formfactory.core.errors import InputError

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: False)
    with pytest.raises(InputError, match=f"^{re.escape(message)}"):
        parse_device(device)
    assert parse_device("cpu") == "cpu"
