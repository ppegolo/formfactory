"""Regression fixture on alpha-glycine: SHELXL parity and golden values.

``test_structure_factors_match_shelxl``: at SHELXL's parameters (``L.S. 0``) the engine's complex
F_c equals SHELXL's ``LIST 6`` values reflection by reflection.

``test_golden_refinement``: CPU refinements (spherical atoms; the stored ML Hirshfeld table) must
reproduce the ``"iam"`` and ``"ml_table"`` entries of ``data/glycine/refinements.json``. A
deliberate change of the numerics regenerates them with
``FORMFACTORY_REGENERATE_GOLDEN=1 python -m pytest tests/test_golden.py``; say so in the pull
request.

The ML table, electron engine, exact gradient (RI and Hirshfeld partitions), dynamical model and
ABIN term are compared with the ``"electron"`` entry of ``refinements.json``,
``model_table.npz``, ``model_gradient.npy`` and ``model_gradient_hirshfeld.npy``,
``model_abin.npy`` and ``data/dynamical_toy.npz``, built by ``tools/make_glycine_goldens.py``
(``CUDA_VISIBLE_DEVICES="" python tools/make_glycine_goldens.py``; a deliberate numerics change
regenerates them the same way).
The ML table, exact-gradient and ABIN comparisons are outputs of the random-weight PET of
``data/tiny-pet.ckpt`` (the ``tiny_pet`` fixture); the electron-engine and dynamical ones need
neither a model nor SHELXL.
"""

import json
import os

import numpy as np
import pytest
import torch
from helpers import DATA, electron_sfac, read_list6_fcf

from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import Reflections, merge_reflections
from formfactory.structure.shelx import read_hkl, read_shelx
from formfactory.tables.read import table_form_factors

GOLDEN = DATA / "refinements.json"
REGENERATE = os.environ.get("FORMFACTORY_REGENERATE_GOLDEN") == "1"


def test_structure_factors_match_shelxl():
    hkl, fo2, sig, fs = read_list6_fcf(DATA / "m.fcf")
    st = read_shelx(DATA / "m.ins")
    eng = Engine(
        RefinementProblem.of(st),
        Reflections(hkl, fo2, sig),
        iam_form_factors(st),
        device="cpu",
        solvent=None,
    )
    fe = eng.fc()
    r_amp = np.abs(np.abs(fs) - np.abs(fe)).sum() / np.abs(fs).sum()
    dphi = np.degrees(np.abs(np.angle(fe / np.where(fs == 0, 1, fs))))
    assert len(hkl) == 3821
    assert r_amp < 2e-3
    assert np.median(dphi) < 0.3  # SHELXL prints the phase to 0.1 degree


def test_electron_structure_factors_match_shelxl():
    """``electron.fcf``: SHELXL-2025/1 ``LIST 6`` of ``electron.ins`` (``m.ins`` at 200 kV with
    Peng's electron factors as long-form ``SFAC`` cards, no ``DISP``, ``L.S. 0``) on ``m08.hkl``,
    written by ``tools/make_glycine_synthetic.py`` (``shelxl s``)."""
    hkl, fo2, sig, fs = read_list6_fcf(DATA / "electron.fcf")
    st = read_shelx(DATA / "electron.ins")
    assert st.wavelength == pytest.approx(0.0251)
    eng = Engine(
        RefinementProblem.of(st),
        Reflections(hkl, fo2, sig),
        iam_form_factors(st),
        device="cpu",
        solvent=None,
        precision="double",
    )
    fe = eng.fc()
    strong = np.abs(fs) > 5
    assert len(hkl) == 616
    assert np.abs(np.abs(fs) - np.abs(fe)).sum() / np.abs(fs).sum() < 2e-3
    assert np.abs(np.abs(fe[strong]) / np.abs(fs[strong]) - 1).max() < 2e-3
    assert np.median(np.degrees(np.abs(np.angle(fe / np.where(fs == 0, 1, fs))))) < 0.3


def _refine(ff_kind):
    st = read_shelx(DATA / "m.ins")
    raw = read_hkl(DATA / "m08.hkl")
    data = merge_reflections(raw.hkl, raw.fo2, raw.sigma, RefinementProblem.of(st).merge_group)
    ff = iam_form_factors(st) if ff_kind == "iam" else table_form_factors(DATA / "ml08.tscb", st)
    eng = Engine(
        RefinementProblem.of(st, riding="idealised"),
        data,
        ff,
        device="cpu",
        restraints=RestraintSpec(geometry=parse_restraints(st)),
        precision="double",
    )
    fit = eng.refine(macrocycles=3, iterations=30)
    frac, u = eng.parameters.refined()
    return {
        "R1": fit.R1,
        "wR2": fit.wR2,
        "goof": fit.goof,
        "exti": float(eng.parameters.exti.detach()),
        "frac": np.asarray(frac).round(8).tolist(),
        "u": np.asarray(u).round(10).tolist(),
    }


@pytest.mark.parametrize("ff_kind", ["iam", "ml_table"])
def test_golden_refinement(ff_kind):
    got = _refine(ff_kind)
    if REGENERATE:
        golden = json.loads(GOLDEN.read_text()) if GOLDEN.exists() else {}
        golden[ff_kind] = got
        GOLDEN.write_text(json.dumps(golden, indent=1))
        pytest.skip("golden regenerated")
    want = json.loads(GOLDEN.read_text())[ff_kind]
    for key in ("R1", "wR2", "goof", "exti"):
        assert got[key] == pytest.approx(want[key], rel=1e-6, abs=1e-9), key
    np.testing.assert_allclose(got["frac"], want["frac"], atol=1e-6)
    np.testing.assert_allclose(got["u"], want["u"], atol=1e-7)


def _structure():
    return read_shelx(DATA / "m.ins")


def _hkl_subset(n: int):
    data = read_hkl(DATA / "m08.hkl")
    return data.hkl[:n], data.fo2[:n], data.sigma[:n]


def test_ml_table_golden(tiny_pet):
    """``expansion_form_factors`` (xray) at 500 reflections matches the stored table."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    structure = _structure()
    hkl, _, _ = _hkl_subset(500)
    q = structure.cell.q(hkl)
    model = load_density_model(tiny_pet, "cpu")
    at_q = expansion_form_factors(structure, model, q_max=float(np.linalg.norm(q, axis=1).max()))
    values = at_q(q)
    ref = np.load(DATA / "model_table.npz")
    np.testing.assert_allclose(q, ref["q"])
    np.testing.assert_allclose(values, ref["values"], rtol=1e-6)


def test_electron_engine_golden():
    """A short CPU refinement with electron IAM form factors (SFAC cards) on synthetic ``Fo2``."""
    import dataclasses

    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.engine.refinement.core import Engine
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
    want = json.loads(GOLDEN.read_text())["electron"]
    for key in ("R1", "wR2", "goof"):
        assert got[key] == pytest.approx(want[key], rel=1e-6, abs=1e-9), key
    np.testing.assert_allclose(got["frac"], want["frac"], atol=1e-6)
    np.testing.assert_allclose(got["u"], want["u"], atol=1e-7)


@pytest.mark.parametrize(
    ("partition", "stored"),
    [("ri", "model_gradient.npy"), ("hirshfeld", "model_gradient_hirshfeld.npy")],
)
def test_exact_gradient_golden(tiny_pet, partition, stored):
    """The density-response gradient of each partition at the ``m.ins`` geometry, a fixed
    cotangent."""
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.refinement.density_response import (
        HirshfeldDensityResponse,
        RIDensityResponse,
    )
    from formfactory.structure.cell import adp_cif_to_cartesian

    structure = _structure()
    hkl, _, _ = _hkl_subset(100)
    dm = load_density_model(tiny_pet, "cpu")
    x = structure.frac @ structure.cell.matrix
    atoms = structure.atoms

    def u_iso(i):  # riding H's negative codes -> a real U_eq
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
    ref = np.load(DATA / stored)
    # not bit-reproducible on CPU (float32 model + threaded integrals): ~3e-6 relative
    np.testing.assert_allclose(grad, ref, rtol=1e-4, atol=1e-6)


def test_dynamical_golden():
    """Bloch intensities and R factors of the two-atom toy crystal of ``_dynamical_fixtures.py``."""
    from _dynamical_fixtures import toy_model

    model = toy_model(300.0)
    with torch.no_grad():
        intensities = model.intensities(checkpoint=False).numpy()
        _, scaled = model.residuals(checkpoint=False)
    out = model.report(scaled)

    ref = np.load(DATA.parent / "dynamical_toy.npz")
    np.testing.assert_allclose(intensities, ref["intensities"], rtol=1e-6)
    for key in ("Robs", "wRobs", "wRIobs", "Rall", "wRall", "wRIall"):
        assert out[key] == pytest.approx(float(ref[key]), rel=1e-6)


def test_abin_fab_golden(tiny_pet):
    """The SHELXL ``ABIN`` contribution ``aspherical_term``, the values written to the ``.fab``."""
    from formfactory.model.model import load_density_model
    from formfactory.tables.fab import aspherical_term

    structure = _structure()
    hkl, _, _ = _hkl_subset(100)
    dm = load_density_model(tiny_pet, "cpu")
    delta = aspherical_term(
        structure, hkl, dm, settings=Settings.resolve(radiation="xray", device="cpu")
    )

    ref = np.load(DATA / "model_abin.npy")
    # cross-process jitter of the float32 model with threaded integrals, as in
    # test_exact_gradient_golden
    np.testing.assert_allclose(delta, ref, rtol=1e-4, atol=1e-5)
