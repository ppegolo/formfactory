"""The Hirshfeld response and the table it differentiates share one quadrature."""

import numpy as np
import pytest
import torch
from helpers import random_density

from formfactory.formfactors.partition.hirshfeld import HirshfeldQuadrature
from formfactory.refine.engine.refinement.hirshfeld_response import HirshfeldResponse

CELL = np.array([[6.0, 0.0, 0.0], [0.5, 6.5, 0.0], [0.2, 0.3, 7.0]])


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_on_a_gpu_the_table_and_its_response_take_the_free_atoms_of_the_cpu():
    density = random_density(1)
    kwargs = dict(cell=CELL, lmax=6)
    cpu = HirshfeldQuadrature(density, 2.5, **kwargs)
    gpu = HirshfeldQuadrature(density, 2.5, device="cuda", **kwargs)
    response = HirshfeldResponse(gpu)
    n = len(density.numbers)
    for t, free in enumerate(cpu.free_atoms):
        np.testing.assert_array_equal(gpu.free_atoms[t], free)
        *_, bins = response.targets[t]
        taken = {
            int(a + n * i)
            for *_, (atom, image, _) in bins
            for a, i in zip(atom.tolist(), image.tolist(), strict=True)
        }
        assert taken and taken <= set(free.tolist())
