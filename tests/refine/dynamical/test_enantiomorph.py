"""Enantiomorphs of a non-centrosymmetric crystal: equal kinematical, unequal dynamical
intensities."""

from dataclasses import replace

import numpy as np
import torch
from _dynamical_fixtures import toy_data, toy_model, toy_structure

SETTINGS = dict(thickness=600.0, steps=1.0, g_max=0.3)


def _inverted():
    """The toy crystal through the origin: ``x -> -x``, the other enantiomorph."""
    structure = toy_structure()
    return replace(structure, atoms=[replace(a, frac=-a.frac) for a in structure.atoms])


def _intensities(model):
    with torch.no_grad():
        return model.intensities(checkpoint=False).numpy()


def test_inversion_conjugates_the_structure_factors_to_1e_12():
    hkl = np.unique(toy_data().hkl, axis=0)
    with torch.no_grad():
        f = toy_model(**SETTINGS).electron_structure_factors(hkl).numpy()
        g = toy_model(**SETTINGS, structure=_inverted()).electron_structure_factors(hkl).numpy()
    assert np.all(np.abs(f.imag) > 0.05 * np.abs(f))  # acentric reflections
    np.testing.assert_allclose(g, np.conj(f), rtol=1e-12)


def test_inversion_conjugates_the_potential_to_1e_10_and_changes_the_dynamical_intensities():
    """Inverting the crystal conjugates ``U_g``, and some intensity changes by more than 5 %:
    Friedel's law holds for ``|F|^2`` but not under multiple scattering."""
    original = toy_model(**SETTINGS)
    reference = _intensities(original)
    inverted = _intensities(toy_model(**SETTINGS, structure=_inverted()))
    potential = original.potential_grid
    original.potential_grid = lambda: potential().conj()
    np.testing.assert_allclose(_intensities(original), inverted, rtol=1e-10)
    change = np.abs(inverted - reference) / np.maximum(reference, inverted)
    assert change.max() > 0.05
