"""The electron form-factor table of the default grid is built once per provider and structure."""

from __future__ import annotations

import pytest
import torch
from _dynamical_fixtures import toy_model
from helpers import block

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.structurefactor.kernel import StructureFactors


@pytest.fixture
def tabulations(monkeypatch):
    """Number of ``set_form_factors`` calls made so far."""
    calls = []
    original = StructureFactors.set_form_factors

    def counting(self, *args, **kwargs):
        calls.append(self)
        return original(self, *args, **kwargs)

    monkeypatch.setattr(StructureFactors, "set_form_factors", counting)
    return calls


def test_cached_table_follows_the_coordinates(tabulations):
    model = toy_model(300.0, g_max=0.2)
    with torch.no_grad():
        before = model.electron_structure_factors()
        block(model._params, "x").add_(0.01)
        moved = model.electron_structure_factors()
        fresh = model._tabulate(model.grid_hkl).fc().to(model.complex_dtype)
    assert len(tabulations) == 2  # the model's table and the reference's
    assert not torch.allclose(before, moved)
    assert torch.equal(moved, fresh)


def test_table_is_rebuilt_for_a_new_provider_or_parameters(tabulations):
    model = toy_model(300.0, g_max=0.2)
    with torch.no_grad():
        model.potential_grid()
        model.scattering = iam_form_factors(model.structure, anomalous=False)
        model.potential_grid()
        assert len(tabulations) == 2
        model._build_structure_parameters(300.0)
        model.potential_grid()
    assert len(tabulations) == 3
