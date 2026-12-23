"""The kernel takes the parameters it evaluates as a ``Model`` and reads nothing else."""

import numpy as np
import torch
from _alanine import INS, unit
from _alanine import hkl as _hkl

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.gauss_newton import Columns
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.shelx import read_shelx


def test_kfc2_depends_on_the_model_and_not_on_the_parameters(tmp_path):
    path = tmp_path / "e.ins"
    path.write_text(INS.replace("FVAR 1.0", "EXTI 0.01\nFVAR 1.0"))
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure),
        unit(_hkl(0.7)),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    kern, p = eng.kernel, eng.parameters
    rows = slice(0, 40)
    model = p.unpack()
    reference = kern.kfc2(model, rows)
    with torch.no_grad():
        p.p.add_(1.0)  # moves the positions, U, scale and extinction the parameters hold
    assert torch.equal(kern.kfc2(model, rows), reference)
    assert not torch.equal(kern.kfc2(p.unpack(), rows), reference)
    torch.testing.assert_close(
        kern.kfc2(model._replace(logk=model.logk + 1.0), rows), np.e * reference, rtol=1e-12, atol=0
    )
    assert not torch.equal(kern.kfc2(model._replace(exti=model.exti + 0.5), rows), reference)
    assert not kern.kfc2(model._replace(occ=0 * model.occ), rows).any()


def test_the_columns_of_every_atom_lie_in_the_order_of_the_vector(structure):
    eng = Engine(
        RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
    )
    layout = eng.parameters.layout
    cols = Columns.of(eng.parameters, "all")
    expected = np.concatenate(
        [np.arange(layout[name].start, layout[name].stop) for name in ("x", "u", "iso", "lk")]
    )
    np.testing.assert_array_equal(cols.flat.numpy(), expected)
    assert cols.n == len(expected)
