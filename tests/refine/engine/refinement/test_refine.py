"""The L-BFGS refinement: recovery of a perturbed model, the disorder step, XNPD, the stall retry
and the held-out reflections."""

import logging
import re
from dataclasses import replace

import numpy as np
import pytest
import torch
from _alanine import DISORDER_INS, INS, unit, with_atom
from _alanine import hkl as _hkl
from helpers import block, terms_of

from formfactory.core.device import Precision
from formfactory.core.errors import FormfactoryError
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement import lbfgs
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.gauss_newton import (
    Columns,
    FoldedJacobian,
    GaussNewtonStep,
    disorder_step,
    normal_matrix,
)
from formfactory.refine.engine.refinement.objective import WEIGHT_BLEND
from formfactory.refine.engine.refinement.preconditioner import SHIFT_CAPS
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx, read_shelx


def test_refinement_recovers_a_perturbed_model(structure):
    hkl = _hkl(0.8)
    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = 3.0 * truth.fc2()
    x_true = truth.parameters.positions().detach().numpy().copy()
    data = Reflections(hkl, fo2, 0.01 * np.sqrt(fo2) + 1e-3)
    eng = Engine(RefinementProblem.of(structure), data, ff, device="cpu", weight=(0.0, 0.0))
    rng = np.random.default_rng(0)
    with torch.no_grad():
        px = block(eng.parameters, "x")
        px += torch.as_tensor(rng.normal(scale=3.0, size=px.shape))  # ~0.03 Å
    fit = eng.refine(macrocycles=1, iterations=100)
    with torch.no_grad():
        x = eng.parameters.positions().numpy()
    assert fit.R1 < 1e-4
    assert np.abs(x - x_true).max() < 1e-4
    assert float(torch.exp(eng.parameters.log_k.detach())) == pytest.approx(3.0, rel=1e-5)


def test_final_agreement_uses_the_weights_of_the_final_model(structure):
    hkl = _hkl(0.8)
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    sig = 0.02 * fo2 + 1e-3
    noise = np.random.default_rng(0).normal(size=len(fo2)) * sig
    eng = Engine(
        RefinementProblem.of(structure), Reflections(hkl, fo2 + noise, sig), ff, device="cpu"
    )
    fit = eng.refine(macrocycles=2, iterations=30)
    eng.loss.refresh_weights()
    final = eng.loss.fit()
    assert fit.wR2 == pytest.approx(final.wR2, rel=1e-12)
    assert fit.goof == pytest.approx(final.goof, rel=1e-12)


#: Relative agreement of weights computed twice from double-precision structure factors. The
#: weights of the weakest reflections reach 1e6 and follow the rounding of their F_c^2: single
#: precision moves them by up to 2e-4, and two evaluations need not round alike on every CPU
ROUNDING = 1e-8


def _noisy_engine(structure, **kwargs):
    hkl = _hkl(0.8)
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    sig = 0.02 * fo2 + 1e-3
    noise = np.random.default_rng(0).normal(size=len(fo2)) * sig
    return Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, 3.0 * fo2 + noise, sig),
        ff,
        device="cpu",
        **kwargs,
    )


def test_the_cycle_line_numbers_from_1_and_gives_the_agreement_in_percent(structure, caplog):
    eng = _noisy_engine(structure)
    with caplog.at_level(logging.INFO, logger="formfactory.refine.engine.refinement.lbfgs"):
        fit = eng.refine(macrocycles=2, iterations=5)
    lines = [r.getMessage() for r in caplog.records if r.levelno == logging.INFO]
    assert [entry["cycle"] for entry in fit.history] == [1, 2]
    for line, entry in zip(lines, fit.history, strict=True):
        assert re.fullmatch(
            rf"  cycle {entry['cycle']}: R1 {100 * entry['R1']:.2f} %, "
            rf"wR2 {100 * entry['wR2']:.2f} %, GooF {entry['goof']:.3f} \(\d+\.\d s\)",
            line,
        )


def test_the_fit_holds_the_parameters_at_the_start_of_the_last_macrocycle(structure):
    one = _noisy_engine(structure)
    unmoved = one.parameters.values()
    assert torch.equal(one.refine(macrocycles=0).cycle_start, unmoved)
    one.refine(macrocycles=1, iterations=20)
    two = _noisy_engine(structure).refine(macrocycles=2, iterations=20)
    assert torch.equal(two.cycle_start, one.parameters.values())
    assert not torch.equal(two.cycle_start, unmoved)


@pytest.mark.parametrize("free", [None, 0.2])
def test_weights_are_refitted_in_part_after_the_first_refresh(structure, free):
    eng = _noisy_engine(
        structure,
        precision=Precision.DOUBLE,
        free=None if free is None else np.random.default_rng(1).random(len(_hkl(0.8))) < free,
    )
    loss = eng.loss

    def wanted():
        return loss._shelx_weights(loss.kernel.kfc2_all(), torch.exp(loss.params.log_k))

    def kept():
        return loss.weights if free is None else loss.weights_all

    loss.refresh_weights()
    torch.testing.assert_close(kept(), wanted(), rtol=ROUNDING, atol=0)
    first = kept().clone()
    with torch.no_grad():
        block(eng.parameters, "x").add_(0.5)
    refit = wanted()
    assert not torch.allclose(refit, first)
    loss.refresh_weights(damp=True)
    blend = WEIGHT_BLEND * refit + (1 - WEIGHT_BLEND) * first
    torch.testing.assert_close(kept(), blend, rtol=ROUNDING, atol=0)
    loss.refresh_weights(damp=False)
    torch.testing.assert_close(kept(), refit, rtol=ROUNDING, atol=0)


def test_final_statistics_use_the_refitted_weights(structure):
    eng = _noisy_engine(structure, precision=Precision.DOUBLE)
    eng.refine(macrocycles=3, iterations=5)
    loss = eng.loss
    wanted = loss._shelx_weights(loss.kernel.kfc2_all(), torch.exp(loss.params.log_k))
    torch.testing.assert_close(loss.weights, wanted, rtol=ROUNDING, atol=0)


def _disorder_engine(tmp_path):
    """Two PART alternates on FVAR 2, started at 0.5 against data generated at 0.7."""
    structures = []
    for fv in (0.7, 0.5):
        path = tmp_path / f"fv{fv}.ins"
        path.write_text(DISORDER_INS.format(fv=fv))
        structures.append(read_shelx(path))
    hkl = _hkl(0.7)
    truth = Engine(
        RefinementProblem.of(structures[0]),
        unit(hkl),
        iam_form_factors(structures[0]),
        device="cpu",
    )
    fo2 = truth.fc2()
    return Engine(
        RefinementProblem.of(structures[1]),
        Reflections(hkl, fo2, 0.01 * np.sqrt(fo2) + 1e-3),
        iam_form_factors(structures[1]),
        device="cpu",
        weight=(0.0, 0.0),
    )


def _disorder_step(eng, **kwargs):
    return disorder_step(eng.parameters, eng.kernel, eng.loss, **kwargs)


def test_free_variable_occupancies_are_refined(tmp_path):
    eng = _disorder_engine(tmp_path)
    eng.refine(macrocycles=2, iterations=100)
    assert eng.parameters.free_variable_values()[2] == pytest.approx(0.7, abs=1e-4)


def test_disorder_step_lowers_the_objective_and_refines_occupancy(tmp_path):
    eng = _disorder_engine(tmp_path)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    before = eng.loss.objective(backward=False)
    after = _disorder_step(eng).after
    assert after < 0.5 * before
    assert abs(eng.parameters.free_variable_values()[2] - 0.7) < abs(0.5 - 0.7)


def test_a_rejected_disorder_step_does_not_end_the_disorder_steps(tmp_path, monkeypatch):
    eng = _disorder_engine(tmp_path)
    calls = []

    def reject_once(*args, **kwargs):
        calls.append(len(calls))
        if len(calls) == 1:
            return GaussNewtonStep(1.0, 1.0)
        return disorder_step(*args, **kwargs)

    monkeypatch.setattr(lbfgs, "disorder_step", reject_once)
    eng.refine(macrocycles=3, iterations=20, disorder_steps=1)
    assert len(calls) > 1
    assert eng.parameters.free_variable_values()[2] == pytest.approx(0.7, abs=1e-3)


def test_disorder_step_takes_its_restraint_curvature_without_the_preconditioner(tmp_path):
    eng = _disorder_engine(tmp_path)
    before = eng.loss.objective(backward=False)
    after = _disorder_step(eng).after
    assert after < 0.5 * before
    assert abs(eng.parameters.free_variable_values()[2] - 0.7) < abs(0.5 - 0.7)


def test_leaf_evaluation_gives_the_per_chunk_gradient(structure):
    hkl = _hkl(0.9)
    rng = np.random.default_rng(3)
    data = Reflections(hkl, rng.uniform(1, 50, len(hkl)), np.ones(len(hkl)))
    eng = Engine(
        RefinementProblem.of(structure, riding="idealised"),
        data,
        iam_form_factors(structure),
        device="cpu",
        chunk=7,
    )
    with torch.no_grad():
        px = block(eng.parameters, "x")
        px += torch.as_tensor(rng.normal(0, 3, px.shape))
    eng.loss.refresh_weights()
    params, kern, loss = eng.parameters, eng.kernel, eng.loss
    value = loss.objective()
    leaf = params.p.grad.clone()
    params.p.grad = None
    # the reference rebuilds the model inside every chunk and back-propagates each one through
    # the parametrisation
    total = 0.0
    for window, rows in kern.chunks():
        resid = kern.fo2[window] - kern.kfc2(params.unpack(), rows)
        chunk_loss = (loss.weights[window] * resid * resid).sum()
        chunk_loss.backward()
        total += float(chunk_loss.detach())
    rest = loss.restraint_scale * loss.restraint_penalty(params.unpack())
    if rest.requires_grad:
        rest.backward()
    total += float(rest.detach())
    base = params.p.grad.clone()
    assert value == pytest.approx(total, rel=1e-12)
    np.testing.assert_allclose(leaf.numpy(), base.numpy(), rtol=1e-10, atol=1e-12)


def test_the_disorder_normal_matrix_is_a_block_of_the_full_one(tmp_path):
    ins = INS.replace("FVAR 1.0", "FVAR 1.0 0.6").replace(
        "HKLF 4",
        "PART 1\nO2    4    0.300000  0.400000  0.200000  21.00000  0.02000\n"
        "AFIX 3\nH9    2    0.320000  0.460000  0.250000  21.00000 -1.20000\nAFIX 0\n"
        "PART 2\nO3    4    0.350000  0.450000  0.300000 -21.00000  0.02000\nPART 0\nHKLF 4",
    )
    path = tmp_path / "dis.ins"
    path.write_text(ins)
    structure = read_shelx(path)
    hkl = _hkl(0.9)
    rng = np.random.default_rng(5)
    data = Reflections(hkl, rng.uniform(1, 50, len(hkl)), np.ones(len(hkl)))
    per_element = iam_form_factors(structure)

    def per_atom(q):  # plain callable without atom_types: the per-atom table path
        return per_element(q)

    for ff in (per_element, per_atom):
        eng = Engine(RefinementProblem.of(structure), data, ff, device="cpu", chunk=11)
        eng.loss.refresh_weights()
        eng.preconditioner.update()
        p, kern, weights = eng.parameters, eng.kernel, eng.loss.weights
        part, full = Columns.of(p, "disorder"), Columns.of(p, "all")
        assert len(part.sub) < p.n_atoms
        with torch.no_grad():
            model = p.unpack()
            a_part = normal_matrix(
                kern, weights, FoldedJacobian(p, kern, part, model, extras=True), part.n
            )
            a_full = normal_matrix(
                kern, weights, FoldedJacobian(p, kern, full, model, extras=True), full.n
            )
        # the disorder columns among the columns of every atom: the positions, U and isotropic U
        # of their rows, the rotors, then the free variables, scale, EXTI and SWAT
        n_x, n_u = 3 * len(full.x_row), 6 * len(full.u_row)
        n_i = len(full.i_row)
        index = [3 * r + c for r in part.x_row.tolist() for c in range(3)]
        index += [n_x + 6 * r + c for r in part.u_row.tolist() for c in range(6)]
        index += [n_x + n_u + r for r in part.i_row.tolist()]
        index += [n_x + n_u + n_i + g for g in part.rot.tolist()]
        index += list(range(n_x + n_u + n_i + len(full.rot), full.n))
        block = a_full.numpy()[np.ix_(index, index)]
        scale = np.abs(block).max()
        np.testing.assert_allclose(a_part.numpy(), block, rtol=1e-6, atol=1e-9 * scale)


def test_xnpd_raises_principal_displacements_to_the_floor(structure):
    hkl = _hkl()
    structure = replace(
        structure, undecoded=parse_shelx(INS.replace("HKLF 4", "XNPD 0.002\nHKLF 4")).undecoded
    )
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    assert eng.parameters.u_min == 0.002
    u60, uiso0 = (block(eng.parameters, name, eng.parameters.theta0) for name in ("u", "iso"))
    with torch.no_grad():  # make O1 non-positive-definite along x, C1 below the floor
        u60[0] = torch.tensor([-0.005, 0.017, 0.016, 0.0, 0.0, 0.0], dtype=u60.dtype)
        uiso0[0] = 0.0005
    assert eng.parameters.enforce_xnpd() == 2
    w = torch.linalg.eigvalsh(
        torch.stack([u60[:, [0, 3, 4]], u60[:, [3, 1, 5]], u60[:, [4, 5, 2]]], dim=1)
    )
    assert float(w.min()) == pytest.approx(0.002)
    assert float(u60[0, 1]) == pytest.approx(0.017)  # other principal values kept
    assert float(uiso0.min()) == pytest.approx(0.002)
    assert eng.parameters.enforce_xnpd() == 0


def test_max_u_lowers_principal_displacements_to_the_ceiling(structure):
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure),
        unit(hkl),
        iam_form_factors(structure),
        device="cpu",
        max_u=0.5,
    )
    u60, uiso0 = (block(eng.parameters, name, eng.parameters.theta0) for name in ("u", "iso"))
    with torch.no_grad():  # O1 above the ceiling along x, C1 isotropic above it
        u60[0] = torch.tensor([0.9, 0.017, 0.016, 0.0, 0.0, 0.0], dtype=u60.dtype)
        uiso0[0] = 0.8
    eng.parameters.enforce_xnpd()
    assert eng.parameters.n_u_ceiling == 2
    assert float(u60[0, 0]) == pytest.approx(0.5)
    assert float(u60[0, 1]) == pytest.approx(0.017)  # other principal values kept
    assert float(uiso0[0]) == pytest.approx(0.5)


def test_release_restraints_drops_only_terms_inside_the_set(structure):
    from formfactory.refine.engine.refinement.restraints import (
        DistanceRestraint,
        EqualDistanceRestraint,
    )

    hkl = _hkl()
    structure = with_atom(structure, 1, frac=np.array([0.726744, 0.083786, 0.380000]))
    structure = replace(
        structure,
        undecoded=parse_shelx(
            INS.replace("HKLF 4", "RIGU 0.004 0.004\nISOR 0.1 0.2\nHKLF 4")
        ).undecoded,
    )
    rest = [
        DistanceRestraint(0, 1, 1.42, 0.01),
        DistanceRestraint(1, 2, 1.45, 0.01),
        EqualDistanceRestraint([(0, 1), (0, 2), (1, 2)], 0.02),
    ]
    eng = Engine(
        RefinementProblem.of(structure),
        unit(hkl),
        iam_form_factors(structure),
        device="cpu",
        restraints=RestraintSpec(geometry=rest),
    )
    assert [len(t.atoms) for t in terms_of(eng, "RIGU")] == [1]
    x = eng.parameters.positions().detach()
    removed = eng.loss.release_restraints([0, 1])
    assert [t.kind for t in eng.loss.terms] == ["DFIX", "SADI"]
    assert terms_of(eng, "SADI")[0].atoms.tolist() == [[0, 2, 1, 2]]
    assert removed == 1 + 1 + 1 + 2  # DFIX, one SADI pair, one RIGU pair, two ISOR atoms
    kept = Engine(
        RefinementProblem.of(structure),
        unit(hkl),
        iam_form_factors(structure),
        device="cpu",
        restraints=RestraintSpec(
            geometry=[
                DistanceRestraint(1, 2, 1.45, 0.01),
                EqualDistanceRestraint([(0, 2), (1, 2)], 0.02),
            ]
        ),
    )
    u, shift = eng.parameters.u6().detach(), eng.parameters.lattice_shift
    geometry = ("DFIX", "SADI")
    assert float(sum(t.loss(x, u, shift) for t in eng.loss.terms if t.kind in geometry)) == float(
        sum(t.loss(x, u, shift) for t in kept.loss.terms if t.kind in geometry)
    )


def test_free_reflections_stay_out_of_the_refinement(structure):
    """Changing F_o of the free set changes R_free but not the refined model."""
    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = 2.0 * truth.fc2()
    free = np.zeros(len(hkl), dtype=bool)
    free[::10] = True
    out = []
    for garbage in (1.0, 5.0):
        f = fo2.copy()
        f[free] *= garbage
        eng = Engine(
            RefinementProblem.of(structure),
            Reflections(hkl, f, 0.01 * np.sqrt(f) + 1e-3),
            ff,
            device="cpu",
            weight=(0.0, 0.0),
            free=free,
        )
        with torch.no_grad():
            block(eng.parameters, "x").add_(0.5)
        fit = eng.refine(macrocycles=2, iterations=20)
        out.append((eng.parameters.positions().detach().numpy(), fit))
    assert np.abs(out[0][0] - out[1][0]).max() < 1e-8
    assert out[0][1].R1 == pytest.approx(out[1][1].R1, abs=1e-10)
    assert out[1][1].R1_free > out[0][1].R1_free + 0.1


def test_no_observed_free_reflection_gives_no_r1_free(structure):
    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    fo2 = 2.0 * Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    free = np.zeros(len(hkl), dtype=bool)
    free[::10] = True
    fo2[free] = -1.0
    eng = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, fo2, 0.01 * np.sqrt(np.abs(fo2)) + 1e-3),
        ff,
        device="cpu",
        free=free,
    )
    fit = eng.statistics()
    assert fit.R1_free is None and np.isfinite(fit.wR2_free)


def test_the_preconditioner_caps_the_shifts_from_the_start(structure):
    hkl = _hkl()
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    eng = Engine(
        RefinementProblem.of(structure), Reflections(hkl, fo2, np.ones(len(hkl))), ff, device="cpu"
    )
    assert (eng.preconditioner.max_scale_x, eng.preconditioner.max_scale_u) == SHIFT_CAPS
    fit = eng.refine(macrocycles=1, iterations=3)
    assert fit.history[-1]["shift_caps"] and not fit.history[-1]["stalled"]


def _engine_on_its_own_data(structure):
    hkl = _hkl()
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    return Engine(
        RefinementProblem.of(structure), Reflections(hkl, fo2, np.ones(len(hkl))), ff, device="cpu"
    )


def test_a_macrocycle_with_a_non_finite_objective_at_every_step_leaves_the_model(
    structure, monkeypatch, caplog
):
    eng = _engine_on_its_own_data(structure)
    start = eng.parameters.p.detach().clone()
    original, minimise, searching = eng.loss.objective, lbfgs.lbfgs_minimise, []

    def search(*args, **kwargs):
        searching.append(True)
        try:
            return minimise(*args, **kwargs)
        finally:
            searching.pop()

    monkeypatch.setattr(lbfgs, "lbfgs_minimise", search)
    monkeypatch.setattr(
        eng.loss, "objective", lambda *a, **k: float("nan") if searching else original(*a, **k)
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        fit = eng.refine(macrocycles=1, iterations=3)
    assert [r.getMessage() for r in caplog.records] == [
        "cycle 1: the objective turned non-finite at every step length; "
        "the macrocycle made no progress"
    ]
    assert fit.history[-1]["stalled"]
    torch.testing.assert_close(eng.parameters.p.detach(), start, rtol=0, atol=0)


def test_a_non_finite_objective_at_the_start_of_a_macrocycle_is_refused(structure, monkeypatch):
    eng = _engine_on_its_own_data(structure)
    original = eng.loss.objective
    monkeypatch.setattr(eng.loss, "objective", lambda *a, **k: (original(*a, **k), float("nan"))[1])
    with pytest.raises(
        FormfactoryError,
        match="^cycle 1: the objective is non-finite at the model the macrocycle started from",
    ):
        eng.refine(macrocycles=1, iterations=3)


def test_an_index_error_of_a_finite_objective_is_not_taken_for_a_failed_line_search(
    structure, monkeypatch
):
    eng = _noisy_engine(structure)
    original, calls = eng.loss.objective, []

    def objective(*args, **kwargs):
        calls.append(len(calls))
        if len(calls) == 3:
            raise IndexError("an indexing error")
        return original(*args, **kwargs)

    monkeypatch.setattr(eng.loss, "objective", objective)
    with pytest.raises(IndexError, match="^an indexing error$"):
        eng.refine(macrocycles=1, iterations=5)


def test_a_macrocycle_whose_line_search_finds_no_lower_objective_is_reported(
    structure, monkeypatch, caplog
):
    hkl = _hkl()
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    eng = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, fo2 * 1.1, np.ones(len(hkl))),
        ff,
        device="cpu",
    )
    start = eng.parameters.p.detach().clone()
    original = eng.loss.objective
    # every move raises the objective value, while its gradient still points downhill
    monkeypatch.setattr(
        eng.loss,
        "objective",
        lambda *a, **k: (
            original(*a, **k) + 1e6 * float((eng.parameters.p.detach() - start).abs().sum())
        ),
    )
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        fit = eng.refine(macrocycles=1, iterations=3)
    assert [r.getMessage() for r in caplog.records] == [
        "cycle 1: the line search found no lower objective; the model did not move"
    ]
    assert not fit.history[-1]["moved"] and not fit.history[-1]["stalled"]
    torch.testing.assert_close(eng.parameters.p.detach(), start, rtol=0, atol=0)
