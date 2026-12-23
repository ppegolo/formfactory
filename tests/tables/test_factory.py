"""The form-factor factory: the build of each route, and the only caller of the builders."""

from dataclasses import replace

import pytest
from helpers import StoredDensity, source_matches

from formfactory.core.settings import Settings
from formfactory.refine.options import D, K, resolve


class _Built(Exception):
    """Raised in place of building the form factors, with the build asked for."""


def test_each_route_builds_its_form_factors_with_the_fields_of_its_command(tmp_path, monkeypatch):
    """The fields of the build that differ between routes, at the defaults of each command;
    ``formfactory fab`` and ``formfactory tsc`` build with the defaults of ``FormFactorBuild``."""
    import numpy as np
    from helpers import DATA

    import formfactory.tables.factory as factory
    from formfactory.refine.dynamical.workflow import form_factor_build as dynamical
    from formfactory.refine.engine.workflow import form_factor_build as kinematical
    from formfactory.structure.shelx import read_shelx
    from formfactory.tables.fab import aspherical_term
    from formfactory.tables.tsc import write_ml_tsc

    fields = ("q_margin", "ml_device", "lmax", "dispersion", "force_electron", "ml_table", "ff")
    spec = resolve(K, {})
    builds = {
        K: kinematical(spec),
        D: dynamical(resolve(D, {})),
        "plug-in": factory.FormFactorBuild(spec.settings),
    }
    assert {route: tuple(getattr(build, f) for f in fields) for route, build in builds.items()} == {
        K: (0.05, spec["device"], 12, True, False, False, "ml"),
        D: (0.0, None, 12, False, True, True, None),
        "plug-in": (0.0, None, 12, False, False, False, "ml"),
    }

    def built(build, *args, **kwargs):
        raise _Built(build)

    monkeypatch.setattr(factory, "form_factors", built)
    structure, hkl = read_shelx(DATA / "m.ins"), np.array([[1, 0, 0]])
    model, settings = StoredDensity(), Settings.resolve()
    for route in (
        lambda: aspherical_term(structure, hkl, model, settings=settings),
        lambda: write_ml_tsc(tmp_path / "t.tsc", structure, hkl, model, settings=settings),
    ):
        with pytest.raises(_Built) as raised:
            route()
        build = raised.value.args[0]
        assert build == factory.FormFactorBuild(build.settings)


def test_the_engine_evaluates_the_ml_form_factors_in_complex128_on_every_device(monkeypatch):
    import torch
    from helpers import DATA

    import formfactory.formfactors.scattering.ml as ml
    import formfactory.tables.factory as factory
    from formfactory.refine.engine.workflow import form_factor_build
    from formfactory.structure.shelx import read_shelx

    evaluated = []

    def evaluator(parts, n_atoms, radiation, *, device, dtype=torch.complex128):
        evaluated.append((device, dtype))
        return lambda q: q

    monkeypatch.setattr(factory, "parse_device", lambda device: device)
    monkeypatch.setattr(ml, "expansion_parts", lambda *args, **kwargs: [])
    monkeypatch.setattr(ml, "parts_form_factors", evaluator)
    structure = read_shelx(DATA / "m.ins")
    runs = [
        (device, precision)
        for device in ("cpu", "cuda")
        for precision in ("single", "mixed", "double")
    ]
    for device, precision in runs:
        spec = resolve(K, {"precision": precision}).with_values(device=device)
        build = replace(form_factor_build(spec), dispersion=False)
        factory.form_factors(build, structure, [[1, 0, 0]], StoredDensity())
    assert evaluated == [(device, torch.complex128) for device, _ in runs]


def test_the_routes_build_form_factors_only_through_the_factory():
    """Only ``formfactory.tables.factory`` calls the builders of the providers; the ML expansion
    is also built by its public wrapper, and the spherical atoms by the ``.fab`` term (its
    spherical half), the bare waters of an ML run and the dynamical model's default."""

    def callers(name):
        return {module for module, _ in source_matches(rf"(?<!def )\b{name}\(")}

    factory = {"tables/factory.py"}
    assert callers("table_form_factors") == factory
    assert callers("directional_table_form_factors_from_arrays") == factory
    assert callers("parts_form_factors") == factory | {"formfactors/scattering/ml.py"}
    assert callers("expansion_parts") == factory | {"formfactors/scattering/ml.py"}
    assert callers("expansion_form_factors") == set()
    assert callers("iam_form_factors") == factory | {
        "tables/fab.py",
        "formfactors/scattering/ml.py",
        "refine/dynamical/model.py",
    }
