"""The analytic normal matrix against the autograd product, and the esd routes through it."""

import logging

import numpy as np
import pytest
import torch
from _alanine import DISORDER_INS, INS, unit
from _alanine import hkl as _hkl
from helpers import DATA, block, iam_engine, read_fcf

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.gauss_newton import (
    Columns,
    ExactJacobian,
    FoldedJacobian,
    parametrisation_jacobian,
)
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
from formfactory.refine.engine.refinement.specs import RestraintSpec, SolventSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_hkl, read_shelx

P21 = INS.replace(
    "SYMM 0.5+X,0.5-Y,-Z\nSYMM -X,0.5+Y,0.5-Z\nSYMM 0.5-X,-Y,0.5+Z\n", "SYMM -X,0.5+Y,-Z\n"
)


def _noisy_engine(path, text, d_min=0.8, seed=0, riding="idealised", **kwargs):
    path.write_text(text)
    structure = read_shelx(path)
    hkl = _hkl(d_min)
    ff = iam_form_factors(structure)
    fo2 = Engine(
        RefinementProblem.of(structure), unit(hkl), ff, device="cpu", precision="double"
    ).fc2()
    sig = 0.02 * fo2 + 1e-3
    fo2 = fo2 + np.random.default_rng(seed).normal(size=len(fo2)) * sig
    eng = Engine(
        RefinementProblem.of(structure, riding=riding),
        Reflections(hkl, fo2, sig),
        ff,
        **{"device": "cpu", "precision": "double"} | kwargs,
    )
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    return eng


def _restrained(path, text, **kwargs):
    path.write_text(text)
    st = read_shelx(path)
    restraints = RestraintSpec(geometry=parse_restraints(st))
    return _noisy_engine(path, text, restraints=restraints, **kwargs)


def _glycine(ins, hkl_file="m08.hkl", **kwargs):
    eng = iam_engine(
        DATA / ins,
        read_hkl(DATA / hkl_file),
        **{"precision": "double", "riding": "idealised"} | kwargs,
    )
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    return eng


ENGINES = {
    "idealised": lambda path: _noisy_engine(path / "a.ins", INS),
    "translate": lambda path: _noisy_engine(path / "b.ins", INS, riding="translate"),
    "disordered": lambda path: _restrained(path / "c.ins", DISORDER_INS.format(fv=0.6)),
    "polar": lambda path: _noisy_engine(path / "d.ins", P21),
    "extinction": lambda path: _noisy_engine(
        path / "e.ins", INS.replace("FVAR 1.0", "EXTI 0.01\nFVAR 1.0")
    ),
    "glycine": lambda path: _glycine("m.ins"),
    "swat": lambda path: _glycine("swat.ins", swat=True),
    "sump": lambda path: _glycine("sump.ins", hkl_file="sump.hkl"),
}


@pytest.mark.parametrize("name", ENGINES)
def test_normal_matrix_is_the_autograd_normal_matvec(tmp_path, name):
    unc = ENGINES[name](tmp_path).uncertainties
    assert unc.has_normal_matrix
    a = unc.normal_matrix()
    gen = torch.Generator().manual_seed(0)
    for _ in range(3):
        v = torch.randn(a.shape[0], dtype=a.dtype, generator=gen)
        ref = unc.normal_matvec(v)
        # the autograd product differentiates the riders' frames through unit(), whose 1e12
        # curvature at an unused slot leaves rounding of order 1e-6 of the largest entry
        torch.testing.assert_close(a @ v, ref, rtol=1e-5, atol=1e-5 * float(ref.abs().max()))
    torch.testing.assert_close(a, a.T, rtol=1e-9, atol=1e-9 * float(a.abs().max()))


@pytest.mark.parametrize(
    "engine",
    [
        *(
            lambda path, exti=exti: _noisy_engine(
                path / "e.ins",
                INS.replace("FVAR 1.0", f"EXTI {exti}\nFVAR 1.0"),
                riding="translate",
            )
            for exti in (0.0, 0.5, 50.0)
        ),
        lambda path: _glycine("swat.ins", swat=True, riding="translate"),
    ],
    ids=["exti-0", "exti-0.5", "exti-50", "swat"],
)
def test_the_folded_jacobian_is_the_exact_one(tmp_path, engine):
    eng = engine(tmp_path)
    p, kern = eng.parameters, eng.kernel
    cols = Columns.of(p, "all")
    with torch.no_grad():
        model = p.unpack()
    rows = slice(0, 200)
    folded = FoldedJacobian(
        p, kern, cols, model, scale=p.scale[cols.flat], extras=True, subset=False
    )(rows).double()
    exact = ExactJacobian(p, kern)(rows)[:, cols.flat]
    # column by column: a riding U or the extinction slope changes a whole column
    error = (folded - exact).norm(dim=0) / exact.norm(dim=0)
    assert float(error.max()) < 1e-5


def _held(eng, name, index, value):
    with torch.no_grad():
        block(eng.parameters, name, eng.parameters.theta0)[index] = value
    return eng


@pytest.mark.parametrize(
    "engine",
    [
        lambda path: _noisy_engine(path / "e.ins", INS.replace("FVAR 1.0", "EXTI -0.01\nFVAR 1.0")),
        lambda path: _held(_glycine("swat.ins", swat=True), "swat", 0, 1.5),
        lambda path: _held(
            _glycine("swat.ins", swat=True, solvent=SolventSpec(bounds=False)), "swat", 1, 0.001
        ),
    ],
    ids=["exti-below-0", "swat-g-above-its-bound", "swat-u-below-its-floor"],
)
def test_the_exact_jacobian_of_a_parameter_held_at_its_bound_is_autograd_s(tmp_path, engine):
    eng = engine(tmp_path)
    p, kern = eng.parameters, eng.kernel
    rows = slice(0, 200)
    exact = ExactJacobian(p, kern)(rows)
    reference = parametrisation_jacobian(kern.kfc2(p.unpack(), rows), p.p)
    torch.testing.assert_close(
        exact, reference, rtol=1e-6, atol=1e-6 * float(reference.abs().max())
    )


def test_a_parameter_held_at_its_bound_has_no_variance(tmp_path, caplog):
    eng = _noisy_engine(tmp_path / "e.ins", INS.replace("FVAR 1.0", "EXTI -0.01\nFVAR 1.0"))
    with caplog.at_level(logging.WARNING):
        cov = eng.uncertainties.parameter_covariance()
    ext = eng.parameters.layout["ext"].start
    assert not cov.isnan().any() and float(cov[ext].abs().max()) == 0.0
    assert "not determined by the data" not in caplog.text


def test_covariance_from_the_matrix_matches_the_matvec_columns(tmp_path):
    eng = ENGINES["polar"](tmp_path)
    unc = eng.uncertainties
    dense = unc.parameter_covariance()
    assert not dense.requires_grad
    columns = []
    for j in range(dense.shape[0]):
        e = torch.zeros(dense.shape[0], dtype=dense.dtype)
        e[j] = 1.0
        columns.append(unc.normal_matvec(e))
    a = torch.stack(columns, 1)
    a = 0.5 * (a + a.T)
    null = unc.origin_null()
    assert null.shape[1] == 1
    nv = null[:, 0]
    proj = torch.eye(len(nv), dtype=a.dtype) - torch.outer(nv, nv)
    a = proj @ a @ proj + a.diagonal().mean() * torch.outer(nv, nv)
    ref = eng.loss.fit().goof ** 2 * proj @ torch.linalg.inv(a) @ proj
    torch.testing.assert_close(dense, ref, rtol=1e-6, atol=1e-6 * float(ref.abs().max()))


@pytest.mark.full
def test_esd_by_the_matrix_matches_conjugate_gradients(tmp_path):
    eng = ENGINES["disordered"](tmp_path)

    def distance(x, u, occ):
        return torch.linalg.norm(x[0] - x[1])

    esd = eng.uncertainties.esd
    assert esd(distance) == pytest.approx(esd(distance, max_parameters=0), rel=1e-5)
    assert esd(lambda x, u, o: o[-1]) == pytest.approx(
        esd(lambda x, u, o: o[-1], max_parameters=0), rel=1e-5
    )


def test_a_twin_has_no_normal_matrix_and_takes_the_matvec():
    hkl, (fc2, *_) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    sig = np.maximum(0.02 * fc2, 0.1)
    eng = iam_engine(
        DATA / "twin.ins",
        Reflections(hkl, fc2, sig),
        swat=True,
        precision="double",
        riding="idealised",
    )
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    unc = eng.uncertainties
    assert not unc.has_normal_matrix
    n = eng.parameters.layout.n
    assert unc.parameter_covariance().shape == (n, n)


def test_parametrisation_jacobian_matches_central_differences(tmp_path):
    eng = ENGINES["disordered"](tmp_path)
    p = eng.parameters

    def model():
        m = p.unpack()
        return torch.cat([m.x.reshape(-1), m.u.reshape(-1), m.occ])

    jac = parametrisation_jacobian(model(), p.p)
    flat = p.p.detach().clone()
    step = 1e-6
    for j in range(0, len(flat), 7):
        out = []
        for sign in (1, -1):
            moved = flat.clone()
            moved[j] += sign * step
            with torch.no_grad():
                p.p.copy_(moved)
                out.append(model().clone())
        with torch.no_grad():
            p.p.copy_(flat)
        torch.testing.assert_close(jac[:, j], (out[0] - out[1]) / (2 * step), rtol=1e-5, atol=1e-7)
