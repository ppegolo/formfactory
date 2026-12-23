"""The limits of an engine run that change its output are logged."""

import logging

import numpy as np
import pytest
import torch
from helpers import DATA, block, engine_refine

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine import workflow
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import SolventSpec
from formfactory.refine.run import LOCK
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx


def _engine(ins, swat=False, **kwargs):
    st = read_shelx(ins)
    hkl = np.array([[1, 0, 0], [0, 1, 1], [2, 0, 1]])
    return Engine(
        RefinementProblem.of(st, swat=swat),
        Reflections(hkl, np.ones(3), np.ones(3)),
        iam_form_factors(st),
        device="cpu",
        **kwargs,
    )


def test_no_maps_above_the_volume_limit_is_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(workflow, "MAPS_MAX_VOLUME", 1)
    with caplog.at_level(logging.INFO, logger="formfactory.refine.engine.workflow"):
        engine_refine(tmp_path, "--ff", "iam")
    assert "no maps: the cell volume" in caplog.text
    assert not (tmp_path / "run" / "maps").exists()


def test_no_geometry_table_above_the_atom_limit_is_logged(tmp_path, monkeypatch, caplog):
    monkeypatch.setattr(workflow, "GEOMETRY_MAX_ATOMS", 1)
    with caplog.at_level(logging.INFO, logger="formfactory.refine.engine.workflow"):
        engine_refine(tmp_path, "--ff", "iam")
    assert "no geometry table: 10 atoms, more than 1" in caplog.text


def test_a_failed_refined_cif_fails_the_run_and_leaves_no_file(tmp_path, monkeypatch):
    def fail(*args, **kwargs):
        raise ValueError("no cell")

    monkeypatch.setattr(workflow, "_write_refined_cif", fail)
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--ff", "iam")
    assert stop.value.code != 0
    out = tmp_path / "run"
    assert [p.name for p in out.iterdir()] == [LOCK]


def test_atoms_at_the_u_ceiling_are_logged(tmp_path, caplog):
    engine_refine(tmp_path, "--ff", "iam", "--max-u", "0.001")
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any("atoms at the U ceiling (0.001 Å^2)" in m for m in messages)


def test_the_clamps_of_exti_and_swat_are_reported_when_active():
    eng = _engine(DATA / "swat.ins", swat=True, solvent=SolventSpec(bounds=False))
    assert eng.parameters.active_clamps() == []
    with torch.no_grad():
        block(eng.parameters, "swat", eng.parameters.theta0)[1] = 0.001
    messages = eng.parameters.active_clamps()
    assert len(messages) == 1 and messages[0].startswith("SWAT U refined to 0.001")
    exti = _engine(DATA / "m.ins")
    with torch.no_grad():
        block(exti.parameters, "ext", exti.parameters.theta0)[0] = -0.5
    assert exti.parameters.active_clamps() == ["EXTI refined to -0.5; held at 0"]
