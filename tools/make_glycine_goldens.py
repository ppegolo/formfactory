"""Build the goldens of the glycine fixture that need the model or the engine.

Regenerates the ``"electron"`` entry of ``refinements.json`` and the ``.npy``/``.npz``
side files listed below. The ``model_*`` files are outputs of the random-weight PET of
``tests/data/tiny-pet.ckpt`` (``tools/make_tiny_pet.py``); the electron-engine and dynamical
goldens need neither a model nor SHELXL.

    CUDA_VISIBLE_DEVICES="" python tools/make_glycine_goldens.py

Written files:

* ``model_table.npz``: :func:`formfactory.formfactors.scattering.ml.expansion_form_factors` (xray)
  at the first 500 ``q`` of ``m08.hkl``, asymmetric-unit columns.
* ``refinements.json`` key ``"electron"``: a short CPU refinement (IAM, the electron form factors
  of ``tests/helpers.py``, synthetic data) -- same shape as the ``"iam"`` and ``"ml_table"``
  entries.
* ``model_gradient.npy`` and ``model_gradient_hirshfeld.npy``:
  the density-response gradient of the RI and of the Hirshfeld partition on the glycine
  asymmetric unit at its ``m.ins`` geometry, a fixed cotangent, the first 100 reflections of
  ``m08.hkl``.
* ``tests/data/dynamical_toy.npz``: Bloch intensities and R factors of the toy two-atom model
  used by ``tests/refine/dynamical/test_dynamical.py``, at a fixed thickness -- no model, no RNG,
  exact.
* ``model_abin.npy``: :func:`formfactory.tables.fab.aspherical_term` (the ``.fab``
  contribution) on the first 100 reflections of ``m08.hkl``, from the scattering providers
  :func:`formfactory.formfactors.scattering.ml.expansion_form_factors` for ML and
  :func:`formfactory.formfactors.scattering.iam.iam_form_factors` for the spherical half,
  summed by :meth:`formfactory.formfactors.structurefactor.kernel.StructureFactors.complex_fc`.
"""

from __future__ import annotations

import dataclasses
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "glycine"
sys.path.insert(0, str(DATA.parents[1]))
MODEL = DATA.parent / "tiny-pet.ckpt"
from helpers import electron_sfac, electron_sfac_cards  # noqa: E402


def _structure() -> Structure:
    from formfactory.structure.shelx import read_shelx

    return read_shelx(DATA / "m.ins")


def _hkl_subset(n: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    from formfactory.structure.shelx import read_hkl

    data = read_hkl(DATA / "m08.hkl")
    return data.hkl[:n], data.fo2[:n], data.sigma[:n]


def make_ml_table() -> None:
    """Write ``model_table.npz``."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    structure = _structure()
    hkl, _, _ = _hkl_subset(500)
    q = structure.cell.q(hkl)
    model = load_density_model(str(MODEL), "cpu")
    at_q = expansion_form_factors(structure, model, q_max=float(np.linalg.norm(q, axis=1).max()))
    values = at_q(q)
    np.savez(DATA / "model_table.npz", q=q, values=values)
    print(f"ml table: {values.shape}, |values| mean {np.abs(values).mean():.4f}")


def make_electron_engine() -> None:
    """Add the ``"electron"`` entry to ``refinements.json``."""
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.engine.refinement.core import Engine
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
    from formfactory.refine.engine.refinement.specs import RestraintSpec
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.shelx import parse_shelx

    structure = parse_shelx(electron_sfac((DATA / "m.ins").read_text()))
    electron = dataclasses.replace(structure, wavelength=0.0251)  # 200 kV
    hkl, _, _ = _hkl_subset(400)
    ff = iam_form_factors(electron)
    truth = Engine(
        RefinementProblem.of(electron, riding="translate"),
        Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl))),
        ff,
        device="cpu",
        precision="double",
    )
    fc2 = truth.fc2()
    rng = np.random.default_rng(7)
    fo2 = 1.3 * fc2 * (1 + 0.03 * rng.normal(size=len(fc2)))
    sig = 0.02 * fo2 + 0.1
    eng = Engine(
        RefinementProblem.of(electron, riding="idealised"),
        Reflections(hkl, fo2, sig),
        ff,
        device="cpu",
        weight=(0.05, 0.3),
        restraints=RestraintSpec(geometry=parse_restraints(structure)),
        precision="double",
    )
    fit = eng.refine(macrocycles=3, iterations=20)
    frac, u = eng.parameters.refined()
    got = {
        "R1": fit.R1,
        "wR2": fit.wR2,
        "goof": fit.goof,
        "frac": np.asarray(frac).round(8).tolist(),
        "u": np.asarray(u).round(10).tolist(),
    }
    golden = (
        json.loads((DATA / "refinements.json").read_text())
        if (DATA / "refinements.json").exists()
        else {}
    )
    golden["electron"] = got
    (DATA / "refinements.json").write_text(json.dumps(golden, indent=1))
    print(f"electron engine: R1={fit.R1:.5f} wR2={fit.wR2:.5f}")


def make_exact_gradient(partition: str = "ri") -> None:
    """Write ``model_gradient.npy`` (``partition="ri"``) or ``model_gradient_hirshfeld.npy``."""
    from formfactory.core.settings import Settings
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.refinement.density_response import (
        HirshfeldDensityResponse,
        RIDensityResponse,
    )
    from formfactory.structure.cell import adp_cif_to_cartesian

    structure = _structure()
    hkl, _, _ = _hkl_subset(100)
    dm = load_density_model(str(MODEL), "cpu")
    x = structure.frac @ structure.cell.matrix
    atoms = structure.atoms

    def u_iso(i: int) -> float:  # riding H's negative codes -> a real U_eq
        a = atoms[i]
        if not a.ride_u:
            return a.uiso
        parent = atoms[structure.ride_parent[i]]
        return -a.uiso * (np.trace(parent.aniso) / 3 if parent.aniso is not None else parent.uiso)

    u = np.array(
        [
            adp_cif_to_cartesian(a.aniso, structure.cell)
            if a.aniso is not None
            else u_iso(i) * np.eye(3)
            for i, a in enumerate(atoms)
        ]
    )
    rng = np.random.default_rng(11)
    cot = rng.normal(size=len(hkl)) + 1j * rng.normal(size=len(hkl))
    response = HirshfeldDensityResponse if partition == "hirshfeld" else RIDensityResponse
    grad = response(
        structure, hkl, dm, chunk=64, settings=Settings.resolve(partition=partition)
    ).gradient(x, u, cot)
    name = "model_gradient.npy" if partition == "ri" else f"model_gradient_{partition}.npy"
    np.save(DATA / name, grad)
    print(f"exact gradient ({partition}): shape {grad.shape}, max |g| {np.abs(grad).max():.6g}")


def make_dynamical() -> None:
    """Write ``tests/data/dynamical_toy.npz``."""
    from formfactory.refine.dynamical.data import EDData, Frame
    from formfactory.refine.dynamical.model import DynamicalModel
    from formfactory.refine.dynamical.settings import DynamicalSettings
    from formfactory.structure.cell import Cell
    from formfactory.structure.structure import Atom, Structure
    from formfactory.structure.symmetry import SymOps

    structure = Structure(
        cell=Cell(np.diag([10.0, 11.0, 12.0])),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3))]),
        atoms=[
            Atom("C1", "C", np.array([0.1, 0.2, 0.3]), uiso=0.01),
            Atom("O1", "O", np.array([0.6, 0.4, 0.8]), uiso=0.02),
        ],
        sfac=("C", "O"),
        sfac_cards=electron_sfac_cards("SFAC C O\n"),
    )
    frames = [
        Frame(1, np.array([0.0, 0.0, 1.0]), 1.0, -1.0),
        Frame(2, np.array([0.03, 0.0, 1.0]), 1.0, 1.0),
    ]
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    data = EDData(
        cell=Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 90.0, 90.0),
        wavelength=0.0251,
        frames=frames,
        hkl=np.vstack([hkl, hkl]),
        intensity=np.full(8, 100.0),
        sigma=np.full(8, 5.0),
        frame_index=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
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
    model = DynamicalModel(structure, data, settings=settings, device="cpu", thickness=300.0)
    import torch

    with torch.no_grad():
        intensities = model.intensities(checkpoint=False).numpy()
        _, scaled = model.residuals(checkpoint=False)
    out = model.report(scaled)
    np.savez(
        DATA.parent / "dynamical_toy.npz",
        intensities=intensities,
        **{k: np.asarray(v) for k, v in out.items()},
    )
    print(f"dynamical: {intensities}, Rall={out['Rall']:.5f}")


def make_abin_fab() -> None:
    """Write ``model_abin.npy``."""
    from formfactory.core.settings import Settings
    from formfactory.model.model import load_density_model
    from formfactory.tables.fab import aspherical_term

    structure = _structure()
    hkl, _, _ = _hkl_subset(100)
    dm = load_density_model(str(MODEL), "cpu")
    delta = aspherical_term(
        structure, hkl, dm, settings=Settings.resolve(radiation="xray", device="cpu")
    )
    np.save(DATA / "model_abin.npy", delta)
    print(f"abin fab: shape {delta.shape}, max |delta| {np.abs(delta).max():.6g}")


def main() -> None:
    """Write every file."""
    make_dynamical()
    make_electron_engine()
    make_ml_table()
    make_exact_gradient("ri")
    make_exact_gradient("hirshfeld")
    make_abin_fab()


if __name__ == "__main__":
    main()
