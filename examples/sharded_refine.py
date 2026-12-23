"""Multi-GPU sharded L-BFGS refinement of a ``DynamicalModel``.

Run one process per GPU. For example, on eight GPUs::

    torchrun --standalone --nproc_per_node=8 examples/sharded_refine.py

Each process builds the same model, keeps its share of the diffraction frames and
synchronises gradients through ``Comm``. Only rank zero prints the refinement report.
To use measured data, replace ``toy_model`` with a function that builds a
``DynamicalModel`` from your structure and ``EDData``.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.distributed as dist

from formfactory.core.device import Comm
from formfactory.refine.dynamical.data import EDData, Frame
from formfactory.refine.dynamical.model import DynamicalModel
from formfactory.refine.dynamical.parallel import partition_frames, shard_model
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.structure.cell import Cell
from formfactory.structure.structure import Atom, Structure
from formfactory.structure.symmetry import SymOps

WAVELENGTH = 0.0251
# electron scattering-factor coefficients (Peng, Micron 30, 625 (1999)) in the layout of SFAC cards
SFAC_CARDS = (
    (
        "SFAC",
        "C",
        "0.1361",
        "0.3731",
        "0.5482",
        "3.2814",
        "1.2266",
        "13.0456",
        "0.5971",
        "41.0202",
        "0",
        "0",
        "0",
        "0",
        "0.75",
        "12.011",
    ),
    (
        "SFAC",
        "O",
        "0.1433",
        "0.3055",
        "0.5103",
        "2.2683",
        "0.937",
        "8.2625",
        "0.3923",
        "25.6645",
        "0",
        "0",
        "0",
        "0",
        "0.63",
        "15.999",
    ),
)


def toy_model(device: str) -> DynamicalModel:
    """One P1 cell, two atoms, eight virtual frames -- enough to shard across several ranks.

    Args:
        device: Torch device string the model's tensors are built on.

    Returns:
        The toy model.
    """
    structure = Structure(
        cell=Cell(np.diag([10.0, 11.0, 12.0])),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3))]),
        atoms=[
            Atom("C1", "C", np.array([0.1, 0.2, 0.3]), uiso=0.01),
            Atom("O1", "O", np.array([0.6, 0.4, 0.8]), uiso=0.02),
        ],
        sfac=("C", "O"),
        sfac_cards=SFAC_CARDS,
    )
    tilts = np.linspace(-1.75, 1.75, 8)
    frames = [
        Frame(i + 1, np.array([0.02 * i, 0.0, 1.0]), 1.0, float(tilt))
        for i, tilt in enumerate(tilts)
    ]
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    n_frames = len(frames)
    data = EDData(
        cell=structure.cell,
        wavelength=WAVELENGTH,
        frames=frames,
        hkl=np.tile(hkl, (n_frames, 1)),
        intensity=np.full(4 * n_frames, 100.0),
        sigma=np.full(4 * n_frames, 5.0),
        frame_index=np.repeat(np.arange(n_frames), 4),
    )
    settings = DynamicalSettings(
        g_max=0.6,
        steps_per_degree=4.0,
        rsg_max=10.0,
        sg_refine=1.0,
        block=8,
        mosaic=0.0,
        thickness_model="crystal",
        thickness_profile="flat",
        precision="double",
    )
    return DynamicalModel(structure, data, settings=settings, device=device, thickness=300.0)


def main() -> None:
    """Build the toy model, shard it across the process group and refine with L-BFGS."""
    dist.init_process_group(backend="nccl" if torch.cuda.is_available() else "gloo")
    rank, world_size = dist.get_rank(), dist.get_world_size()
    device = f"cuda:{rank}" if torch.cuda.is_available() else "cpu"

    model = toy_model(device)
    owned = partition_frames(model.blocks, model.data.n_frames, world_size)
    shard_model(model, owned[rank])

    report = model.refine(thickness=False, iterations=20, comm=Comm(rank, world_size))
    if rank == 0:
        print(report, flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
