"""The form-factor table evaluated on a torch device (CPU here) against the NumPy evaluation."""

from __future__ import annotations

import numpy as np
import pytest
import torch
from _fourier import reference_ri_form_factors
from helpers import NUMBERS, q_vectors, random_density

from formfactory.core.errors import InputError
from formfactory.formfactors.partition.hirshfeld import hirshfeld_expansion
from formfactory.formfactors.partition.ri import RIExpansion
from formfactory.formfactors.scattering.ml import ExpansionPart, parts_form_factors

CELL = np.array([[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.2, 0.3, 7.0]])


def test_ri_table_on_a_device_matches_the_full_fourier_transform():
    density = random_density(1)
    q = q_vectors(3.0)
    ref = reference_ri_form_factors(density, q)
    part = ExpansionPart(RIExpansion(density, None), list(range(len(NUMBERS))), NUMBERS)
    f = parts_form_factors([part], len(NUMBERS), "xray", device="cpu", dtype=torch.complex64)(q)
    assert f.dtype == torch.complex64
    np.testing.assert_allclose(f.numpy(), ref, atol=1e-6 * np.abs(ref).max())


def test_hirshfeld_table_in_single_precision_matches_the_double_precision_evaluation():
    expansion = hirshfeld_expansion(random_density(1), 2.5, cell=CELL, lmax=6)
    # unsorted q, with a repeated one, spread over several tabulation bins
    q = np.vstack([q_vectors(2.5, n=15), q_vectors(2.5, n=3)])
    part = ExpansionPart(expansion, [3, 2, 1, 0], NUMBERS[::-1])
    single = parts_form_factors([part], len(NUMBERS), device="cpu", dtype=torch.complex64)
    double = parts_form_factors([part], len(NUMBERS), device="cpu")
    ref = double(q).numpy()
    np.testing.assert_allclose(single(q).numpy(), ref, atol=1e-5 * np.abs(ref).max())
    np.testing.assert_allclose(ref[:, [3, 2, 1, 0]], expansion.form_factors(q), atol=1e-12)
    with pytest.raises(InputError, match=r"^\|q\| 10\.000 beyond the table \(\d+\.\d+\)$"):
        single(np.array([[0.0, 0.0, 10.0]]))
