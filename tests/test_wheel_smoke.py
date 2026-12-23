"""Installed-wheel smoke test: spherical-atom refinement of the synthetic glycine fixture.

Run by cibuildwheel (``tool.cibuildwheel.test-command``) with ``test_kernels.py`` and the SHELXL
structure-factor check of ``test_golden.py``. Tolerances are loose enough for any platform's
floating-point rounding; ``test_golden.py`` holds the strict regression.
"""

import json

import pytest
from helpers import DATA

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import merge_reflections
from formfactory.structure.shelx import read_hkl, read_shelx


def test_kernel_extension_is_built():
    from formfactory import _kernels

    assert _kernels.local_density and _kernels.free_atom_total_own


def test_iam_refinement_reaches_golden_r_factors():
    st = read_shelx(DATA / "m.ins")
    raw = read_hkl(DATA / "m08.hkl")
    data = merge_reflections(raw.hkl, raw.fo2, raw.sigma, RefinementProblem.of(st).merge_group)
    eng = Engine(
        RefinementProblem.of(st, riding="idealised"),
        data,
        iam_form_factors(st),
        device="cpu",
        solvent=None,
        restraints=RestraintSpec(geometry=parse_restraints(st)),
    )
    fit = eng.refine(macrocycles=3, iterations=30)
    want = json.loads((DATA / "refinements.json").read_text())["iam"]
    assert float(fit.R1) == pytest.approx(want["R1"], abs=1e-3)
    assert float(fit.wR2) == pytest.approx(want["wR2"], abs=3e-3)
