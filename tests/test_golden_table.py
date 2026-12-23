"""Goldens of the table route, from the L model's stored density of the glycine cell.

``rho_coeffs.npy`` is what the model predicts for ``m.ins``; ``StoredDensity`` hands it to the route
in the model's place, so the coefficients-to-tables numbers are checked on every platform, to
1e-10; with the checkpoint, the model is checked to predict them. The stored files are built by
``tools/make_glycine_stored_density.py``:

    CUDA_VISIBLE_DEVICES="" python tools/make_glycine_stored_density.py

A deliberate numerics change regenerates them the same way; say so in the pull request.
"""

import hashlib
import shutil
from importlib import metadata

import numpy as np
import pytest
import torch
from _workspace import L_MODEL, model_gated
from helpers import DATA, StoredDensity, olex2_cif

import formfactory.model.model as density
from formfactory._cli.cli import main
from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.scattering.ml import expansion_form_factors
from formfactory.formfactors.structurefactor.kernel import StructureFactors
from formfactory.shelxl.abin import make_fab
from formfactory.structure.shelx import read_hkl, read_shelx
from formfactory.tables.fab import aspherical_term
from formfactory.tables.tsc import write_ml_tsc

SETTINGS = Settings.resolve(radiation="xray", device="cpu")


def _structure():
    return read_shelx(DATA / "m.ins")


def _hkl(n):
    return read_hkl(DATA / "m08.hkl").hkl[:n]


def _assert_same_table(got, want, *, rtol, atol):
    """The text tables agree line by line: the header lines exactly, the rows as numbers (to the
    digits the format prints)."""
    got, want = got.splitlines(), want.splitlines()
    assert len(got) == len(want)
    for line, reference in zip(got, want, strict=True):
        if reference[:1].isalpha():
            assert line == reference
        else:
            numbers, expected = (
                [float(x) for x in text.replace(",", " ").split()] for text in (line, reference)
            )
            np.testing.assert_allclose(numbers, expected, rtol=rtol, atol=atol)


def test_the_stored_coefficients_expand_to_the_golden_form_factors():
    structure = _structure()
    q = structure.cell.q(_hkl(100))
    provider = expansion_form_factors(
        structure, StoredDensity(), float(np.linalg.norm(q, axis=1).max()), settings=SETTINGS
    )
    ref = np.load(DATA / "rho_table.npz")
    np.testing.assert_allclose(q, ref["q"], rtol=1e-12)
    np.testing.assert_allclose(provider(q), ref["values"], rtol=1e-10, atol=1e-10)


@model_gated
def test_the_released_model_predicts_the_stored_coefficients_and_table(monkeypatch):
    model = density.load_density_model(str(L_MODEL), "cpu")
    predict, predicted = model.predict_systems, []

    def recording(system, **kwargs):
        predicted.extend(predict(system, **kwargs))
        return predicted[-1:]

    monkeypatch.setattr(model, "predict_systems", recording)
    structure = _structure()
    q = structure.cell.q(_hkl(100))
    provider = expansion_form_factors(
        structure, model, float(np.linalg.norm(q, axis=1).max()), settings=SETTINGS
    )
    np.testing.assert_allclose(
        np.asarray(predicted[-1].coeffs, dtype=np.float64),
        np.load(DATA / "rho_coeffs.npy"),
        rtol=0,
        atol=1e-5,
    )
    np.testing.assert_allclose(
        provider(q), np.load(DATA / "rho_table.npz")["values"], rtol=0, atol=1e-6
    )


def test_aspherical_term_from_the_stored_coefficients_is_the_golden_term():
    delta = aspherical_term(_structure(), _hkl(100), StoredDensity(), settings=SETTINGS)
    np.testing.assert_allclose(delta, np.load(DATA / "rho_abin.npy"), rtol=1e-10, atol=1e-10)


@pytest.mark.full
def test_the_abin_term_is_tabulated_as_a_tensor_equal_to_aspherical_term(monkeypatch):
    structure, hkl = _structure(), _hkl(100)
    seen = []
    complex_fc = StructureFactors.complex_fc

    def spy(self, form_factors=None, *args, **kwargs):
        def tabulate(q):
            seen.append((q, form_factors(q)))
            return seen[-1][1]

        return complex_fc(self, tabulate, *args, **kwargs)

    monkeypatch.setattr(StructureFactors, "complex_fc", spy)
    aspherical_term(structure, hkl, StoredDensity(), settings=SETTINGS)
    q, table = seen[0]
    q_max = float(np.linalg.norm(structure.cell.q(hkl), axis=1).max())
    ml = expansion_form_factors(structure, StoredDensity(), q_max, settings=SETTINGS)
    assert torch.is_tensor(table)
    np.testing.assert_allclose(
        table.numpy(),
        ml(q) - iam_form_factors(structure, anomalous=False)(q),
        rtol=1e-12,
        atol=1e-12,
    )


def test_make_fab_writes_the_golden_fab_file(tmp_path):
    ins = tmp_path / "g.ins"
    shutil.copy(DATA / "m.ins", ins)
    lines = (DATA / "m08.hkl").read_text().splitlines()[:100]
    ins.with_suffix(".hkl").write_text("\n".join(lines) + "\n")
    make_fab(ins, SETTINGS, model=StoredDensity())
    _assert_same_table(
        ins.with_suffix(".fab").read_text(), (DATA / "rho.fab").read_text(), rtol=0, atol=1.1e-5
    )


def test_write_ml_tsc_writes_the_golden_table(tmp_path):
    write_ml_tsc(
        tmp_path / "g.tsc",
        _structure(),
        _hkl(20),
        StoredDensity(),
        settings=SETTINGS,
        title="glycine",
        olex2_labels=False,
    )
    _assert_same_table(
        (tmp_path / "g.tsc").read_text(), (DATA / "rho.tsc").read_text(), rtol=2e-8, atol=1e-12
    )


def test_tsc_from_an_olex2_cif_writes_the_golden_table(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(density, "load_density_model", lambda path, device: StoredDensity())
    cif = olex2_cif(tmp_path / "m.cif", limit=20)
    main(["tsc", str(cif), str(tmp_path / "m.tsc"), "--device", "cpu", "--no-olex2-labels"])
    assert f"wrote {tmp_path / 'm.tsc'} (10 scatterers, " in capsys.readouterr().out
    got, want = (tmp_path / "m.tsc").read_text(), (DATA / "rho.tsc").read_text()
    title, body = got.split("\n", 1)
    assert title == (
        f"TITLE: m, formfactory {metadata.version('formfactory')}, rho_coeffs.npy sha256 "
        f"{hashlib.sha256((DATA / 'rho_coeffs.npy').read_bytes()).hexdigest()}, xray, "
        "partition=hirshfeld, unit=cell, charge=0, multiplicity=1"
    )
    _assert_same_table(body, want.split("\n", 1)[1], rtol=2e-8, atol=1e-12)
