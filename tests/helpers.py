"""Helpers shared by the test modules: the glycine fixture, a random density, readers of SHELXL's
``.fcf`` and ``.lst`` files, an IAM engine and threads that act as the ranks of a process group."""

import importlib.util
import json
import multiprocessing
import os
import re
import socket
import sys
import threading
from pathlib import Path

import numpy as np
import torch

import formfactory
from formfactory._cli.cli import main
from formfactory.core.device import Comm
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.model.basis import AuxBasis
from formfactory.model.density import RIDensity
from formfactory.model.model import DensityModel
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.shelx import parse_shelx, read_hkl, read_shelx

DATA = Path(__file__).parent / "data" / "glycine"
TOOLS = Path(__file__).parents[1] / "tools"
SRC = Path(formfactory.__file__).parent

#: Electron scattering factors of Peng, Micron 30, 625 (1999), Table 3, as long-form SFAC cards.
ELECTRON_SFAC = {
    "H": "SFAC H 0.0367 0.5608 0.1269 3.7913 0.236 13.5557 0.129 37.7229 0 0 0 0 0.32 1.008",
    "C": "SFAC C 0.1361 0.3731 0.5482 3.2814 1.2266 13.0456 0.5971 41.0202 0 0 0 0 0.75 12.011",
    "N": "SFAC N 0.1372 0.3287 0.5344 2.6733 1.0862 10.3165 0.4547 32.7631 0 0 0 0 0.71 14.007",
    "O": "SFAC O 0.1433 0.3055 0.5103 2.2683 0.937 8.2625 0.3923 25.6645 0 0 0 0 0.63 15.999",
    "SI": "SFAC Si 0.3626 0.4281 0.9737 3.557 2.7209 19.3905 1.766 64.3334 0 0 0 0 1.16 28.086",
    "I": "SFAC I 0.8912 0.315 2.7442 2.6616 4.3316 13.6958 2.9328 43.2296 0 0 0 0 1.33 126.900",
}


def wrap_card(line, width=76):
    """An instruction split over SHELX continuation lines (a trailing ``=``) within 80 columns."""
    out, cur = [], ""
    for token in line.split():
        if cur and len(cur) + len(token) + 1 > width:
            out.append(cur + " =")
            cur = "  " + token
        else:
            cur = f"{cur} {token}" if cur else token
    out.append(cur)
    return out


def electron_sfac(text):
    """``text`` with each SFAC card that only names elements replaced by ``ELECTRON_SFAC``."""
    return re.sub(
        r"^SFAC((?:[ \t]+[A-Za-z]{1,2})+)[ \t]*$",
        lambda m: "\n".join(
            line for el in m.group(1).split() for line in wrap_card(ELECTRON_SFAC[el.upper()])
        ),
        text,
        flags=re.M,
    )


def electron_sfac_cards(text):
    """``Structure.sfac_cards`` of ``electron_sfac(text)``."""
    return parse_shelx("CELL 0.02508 1 1 1 90 90 90\n" + electron_sfac(text)).sfac_cards


def load_tool(name):
    """The script ``tools/<name>.py`` as a module."""
    spec = importlib.util.spec_from_file_location(name, TOOLS / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def cache_in(patch, base):
    """Keep the models the test exports in ``base / "formfactory"``, on every platform."""
    patch.setattr("formfactory.model.export.cache_dir", lambda: Path(base) / "formfactory")


def source_matches(pattern):
    """``(module, match)`` for every match of ``pattern`` in the package's source."""
    return {
        (path.relative_to(SRC).as_posix(), match.strip("'\""))
        for path in SRC.rglob("*.py")
        for match in re.findall(pattern, path.read_text(encoding="utf-8"), re.M)
    }


NUMBERS = np.array([8, 1, 1, 6])
POSITIONS = np.array([[0.0, 0.0, 0.0], [0.96, 0.0, 0.0], [-0.24, 0.93, 0.0], [1.5, 1.2, 0.4]])


def random_density(seed=0, numbers=NUMBERS, positions=POSITIONS):
    """A ``RIDensity`` of the atoms with normally distributed coefficients."""
    basis = AuxBasis.build(numbers)
    return RIDensity(basis, positions, np.random.default_rng(seed).normal(size=basis.nao))


class StoredDensity(DensityModel):
    """A density model that predicts the stored coefficients of the glycine cell.

    ``rho_coeffs.npy`` holds what the L model predicts for ``m.ins`` (``tools/
    make_glycine_stored_density.py``), so the route from coefficients to tables runs without the
    checkpoint.

    Attributes:
        device: ``"cpu"``.
        dtype: ``torch.float32``, the precision the coefficients were predicted in.
        checkpoint: The coefficient file, in the place of a checkpoint (by default
            ``rho_coeffs.npy``).
        warnings: None: the stored density needs no charge correction.
    """

    device = "cpu"
    dtype = torch.float32
    warnings = ()

    def __init__(self, checkpoint=DATA / "rho_coeffs.npy"):
        self.checkpoint = str(checkpoint)

    def predict_systems(self, system, *, charge=0, spin=None):
        """The stored density at the positions of ``system``, one for the one system."""
        basis = AuxBasis.build(system.types.numpy())
        positions = system.positions.numpy().astype(float)
        return [RIDensity(basis, positions, np.load(self.checkpoint))]


def q_vectors(q_max, n=20, seed=0):
    """``n`` random scattering vectors with lengths between 0.05 and 0.9 ``q_max``."""
    rng = np.random.default_rng(seed)
    directions = rng.normal(size=(n, 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    return directions * rng.uniform(0.05, q_max * 0.9, size=n)[:, None]


def read_fcf(path, marker):
    """``(hkl, columns)`` of a SHELXL ``.fcf`` after the loop header line ``marker``.

    The columns are the numbers after the indices (``Fo^2``, sigma and the rest, without the
    observed-status letter), one array each.
    """
    rows, started = [], False
    for line in path.read_text(errors="replace").splitlines():
        if line.strip() == marker:
            started = True
            continue
        t = line.split()
        if started and len(t) == 7:
            rows.append([float(x) for x in t[:6]] + ([float(t[6])] if t[6] != "o" else []))
    r = np.array(rows)
    return r[:, :3].astype(int), r[:, 3:].T


def parse_lst(path):
    """``R1`` (``Fo > 4 sigma(Fo)``) and ``wR2`` of a SHELXL ``.lst``, from the last occurrence of
    each; ``None`` when not found."""
    text = Path(path).read_text(errors="replace")
    r1 = re.findall(
        r"R1\s*=\s*([0-9.]+)\s+for\s+\d+\s+Fo\s*>\s*4sig\(Fo\)\s+and\s+[0-9.]+"
        r"\s+for\s+all\s+\d+\s+data",
        text,
    )
    wr2 = re.findall(r"wR2\s*=\s*([0-9.]+)", text)
    return {"R1": float(r1[-1]) if r1 else None, "wR2": float(wr2[-1]) if wr2 else None}


def read_list6_fcf(path):
    """``(hkl, Fo2, sigma, complex Fc)`` of a LIST 6 ``.fcf``."""
    hkl, (fo2, sigma, amplitude, phase) = read_fcf(path, "_refln_phase_calc")
    return hkl, fo2, sigma, amplitude * np.exp(1j * np.radians(phase))


def free_port():
    """A TCP port on localhost that nothing listens on."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def _distributed_worker(rank, world, port, commands):
    os.environ.update(
        MASTER_ADDR="127.0.0.1", MASTER_PORT=str(port), RANK=str(rank), WORLD_SIZE=str(world)
    )
    for argv in commands:
        main(argv)


def run_distributed(commands, world=2):
    """Run each ``formfactory`` command line in ``commands`` on ``world`` spawned processes that
    form one process group, and check that all of them exit cleanly."""
    port = free_port()
    ctx = multiprocessing.get_context("spawn")
    procs = [
        ctx.Process(target=_distributed_worker, args=(rank, world, port, commands))
        for rank in range(world)
    ]
    for p in procs:
        p.start()
    for p in procs:
        p.join(timeout=240)
    assert [p.exitcode for p in procs] == [0] * world


def run_ranks(world, work):
    """``work(comm)`` on ``world`` threads that sum and join across each other like the ranks of
    a process group, so that a sharded computation runs in one process.

    Returns:
        What each rank's ``work`` returned, in rank order.
    """
    barrier = threading.Barrier(world, timeout=120)
    slots = [None] * world

    def exchange(rank, value):
        slots[rank] = value.detach().clone()
        barrier.wait()
        parts = list(slots)
        barrier.wait()
        return parts

    def communicator(rank):
        def reduce(tensor):
            parts = exchange(rank, tensor)
            total = parts[0].clone()
            for part in parts[1:]:
                total += part
            with torch.no_grad():
                tensor.copy_(total)

        return Comm(
            rank,
            world,
            reduce=reduce,
            gather=lambda part: torch.cat(exchange(rank, part), dim=-1),
            sync=barrier.wait,
        )

    results, errors = [None] * world, []

    def target(rank):
        try:
            results[rank] = work(communicator(rank))
        except BaseException as err:  # noqa: BLE001
            errors.append(err)
            barrier.abort()

    threads = [threading.Thread(target=target, args=(rank,)) for rank in range(world)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    if errors:
        raise next(
            (e for e in errors if not isinstance(e, threading.BrokenBarrierError)), errors[0]
        )
    return results


def block(params, name, vector=None):
    """The block ``name`` of a vector over the parameters, in its own shape (``params.p`` when no
    ``vector`` is given)."""
    return params.layout.view(params.p if vector is None else vector, name)


def assert_central_differences(value, x0, directions, slopes, scale):
    """Assert that central differences of ``value`` at ``x0`` along ``directions``, each a
    displacement of the atoms of norm 1 Å, give ``slopes`` to ``1e-3 scale``.

    ``value`` predicts the ML form factors of the test model again at each point, and ``scale`` is
    the norm of the density response. The differences (step 3e-4 Å) of the float32 test model
    scatter by about 2e-4 of ``scale``; a response that leaves out the Hirshfeld weights and the
    other atoms' functions is off by 1e-2 to 2e-1 of it along random directions."""
    eps = 3e-4
    fd = np.array([(value(x0 + eps * d) - value(x0 - eps * d)) / (2 * eps) for d in directions])
    assert np.abs(np.asarray(slopes) - fd).max() < 1e-3 * scale


def penalty(engine, x, u):
    """The restraint penalty of an engine's objective at the positions ``x`` and the ``U`` ``u``."""
    return engine.loss.restraint_penalty(engine.parameters.unpack()._replace(x=x, u=u))


def terms_of(engine, kind):
    """The restraint terms of one kind in an engine's objective."""
    return [t for t in engine.loss.terms if t.kind == kind]


def iam_engine(ins, data, swat=False, riding="idealised", **kwargs):
    """An ``Engine`` on the CPU for the model in ``ins`` against ``data`` with spherical atoms.

    ``swat`` and ``riding`` are those of its ``RefinementProblem``. Its restraints are those of the
    model unless ``kwargs`` give others; they also override the other defaults.
    """
    structure = read_shelx(ins)
    return Engine(
        RefinementProblem.of(structure, swat=swat, riding=riding),
        data,
        iam_form_factors(structure),
        **{"device": "cpu"} | kwargs,
    )


def engine_refine(tmp_path, *flags):
    """Run ``formfactory refine kinematical`` on the glycine fixture in ``tmp_path / "run"``.

    Returns:
        The run directory and its ``result.json``.
    """
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
            *flags,
        ]
    )
    return out, json.loads((out / "result.json").read_text())


def olex2_cif(path, mask=None, limit=None):
    """Write an Olex2-style CIF of the glycine fixture, with its instructions and the first
    ``limit`` reflections of ``m08.hkl`` (all by default) embedded (and ``mask`` as the
    solvent-mask ``.fab``)."""
    data = read_hkl(DATA / "m08.hkl")
    rows = "\n".join(
        f"{h} {k} {l_} {i:.2f} {s:.2f}"
        for (h, k, l_), i, s in zip(
            data.hkl[:limit], data.fo2[:limit], data.sigma[:limit], strict=True
        )
    )
    fab = f"_shelx_fab_file\n;\n{mask}\n;\n" if mask else ""
    path.write_text(
        f"data_x\n_iucr_refine_instructions_details\n;\n{(DATA / 'm.ins').read_text()};\n{fab}"
        "loop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n_refln_intensity_net\n"
        f"_refln_intensity_u\n{rows}\n"
    )
    return path
