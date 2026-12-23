"""Exact multi-GPU reflection sharding: the ranks of a ``Comm`` hold their share of the reflections.

The ranks are threads of this process that sum and join across each other (``helpers.run_ranks``),
so every test compares the numbers each rank ends with to those of one unsharded engine.
"""

import re

import numpy as np
import pytest
import torch
from _alanine import DISORDER_INS
from _alanine import hkl as _hkl
from helpers import DATA, block, iam_engine, read_fcf, run_ranks

from formfactory.core.device import Comm, contiguous_shards
from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.gauss_newton import disorder_step
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraints import DistanceRestraint
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx


@pytest.fixture
def disordered_structure(tmp_path):
    path = tmp_path / "disordered.ins"
    path.write_text(DISORDER_INS.format(fv=0.6))
    return read_shelx(path)


def _engine(structure, hkl, fo2, restraints=None, device="cpu", comm=None, **kwargs):
    ff = iam_form_factors(structure)
    eng = Engine(
        RefinementProblem.of(structure, riding="translate"),
        Reflections(hkl, fo2, 0.01 * np.sqrt(fo2) + 1e-3),
        ff,
        device=device,
        restraints=RestraintSpec(geometry=restraints or []),
        precision="double",
        comm=comm,
        **kwargs,
    )
    eng.loss.refresh_weights()
    return eng


def _disorder_step(engine, **kwargs):
    return disorder_step(engine.parameters, engine.kernel, engine.loss, **kwargs)


def _leaves(engine):
    return engine.parameters.p.detach().clone()


def test_contiguous_shards_cover_every_reflection_exactly_once():
    rows = contiguous_shards(103, world_size=4)
    assert [r.stop - r.start for r in rows] == [26, 26, 26, 25]
    covered = np.concatenate([np.arange(103)[r] for r in rows])
    assert sorted(covered) == list(range(103))


def test_each_rank_holds_its_share_of_the_table(structure):
    hkl = _hkl()
    fo2 = np.ones(len(hkl))

    def rank(comm):
        eng = _engine(structure, hkl, fo2, comm=comm)
        return eng.kernel.rows, eng.kernel.table.re.shape[0], eng.kernel.n_refl

    shares = contiguous_shards(len(hkl), 3)
    assert run_ranks(3, rank) == [(s, s.stop - s.start, s.stop - s.start) for s in shares]


def test_sharded_objective_sums_to_the_unsharded_objective(structure):
    hkl = _hkl()
    rng = np.random.default_rng(0)
    fo2 = rng.uniform(1.0, 100.0, size=len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]
    full = _engine(structure, hkl, fo2, restraints=restraints)
    reference = full.loss.objective(backward=True)
    reference_grad = block(full.parameters, "x", full.parameters.p.grad).clone()

    def rank(comm):
        eng = _engine(structure, hkl, fo2, restraints=restraints, comm=comm)
        return (
            eng.loss.objective(backward=True),
            block(eng.parameters, "x", eng.parameters.p.grad).clone(),
        )

    for total, grad in run_ranks(3, rank):
        assert total == pytest.approx(reference, rel=1e-10)
        torch.testing.assert_close(grad, reference_grad, rtol=1e-10, atol=1e-10)


def test_sharded_fit_gives_every_rank_the_unsharded_agreement(structure):
    hkl = _hkl()
    fo2 = np.random.default_rng(1).uniform(1.0, 100.0, size=len(hkl))
    reference = _engine(structure, hkl, fo2).loss.fit()

    def rank(comm):
        eng = _engine(structure, hkl, fo2, comm=comm)
        return eng.loss.fit(), float(block(eng.parameters, "lk", eng.parameters.theta0))

    for fit, lk0 in run_ranks(3, rank):
        assert (fit.R1, fit.R1_all, fit.wR2, fit.goof, fit.n_refl) == pytest.approx(
            (reference.R1, reference.R1_all, reference.wR2, reference.goof, reference.n_refl),
            rel=1e-10,
        )
        unsharded = _engine(structure, hkl, fo2).parameters
        assert lk0 == pytest.approx(float(block(unsharded, "lk", unsharded.theta0)), rel=1e-10)


def test_only_rank_zero_holds_the_restraint_terms(structure):
    hkl = _hkl()
    fo2 = np.ones(len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]

    def rank(comm):
        return [t.kind for t in _engine(structure, hkl, fo2, restraints, comm=comm).loss.terms]

    assert run_ranks(3, rank) == [["DFIX"], [], []]


def test_a_sharded_objective_refuses_a_free_reflection_mask(structure):
    hkl = _hkl()
    message = "sharded objectives do not yet support a free (cross-validation) reflection mask"
    with pytest.raises(UnsupportedModel, match=f"^{re.escape(message)}$"):
        _engine(
            structure,
            hkl,
            np.ones(len(hkl)),
            comm=Comm(0, 2, reduce=lambda t: None),
            free=np.zeros(len(hkl), dtype=bool),
        )


def test_padded_rows_covers_the_real_rows_and_clamps_the_rest(structure):
    hkl = _hkl()
    fo2 = np.ones(len(hkl))
    eng = _engine(structure, hkl, fo2)
    n = eng.kernel.n_refl

    full = eng.kernel.padded_rows(0, n)  # an exact-multiple chunk: no clamping needed
    assert torch.equal(full, torch.arange(n))

    short = eng.kernel.padded_rows(n - 3, 10)  # the last, short chunk of a smaller n_refl
    assert short.shape == (10,)
    assert torch.equal(short[:3], torch.arange(n - 3, n))
    assert torch.equal(short[3:], torch.full((7,), n - 1))


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="compile mode needs CUDA")
def test_compiled_chunks_stay_at_the_fixed_step_shape_under_sharding(structure):
    """A sharded kernel's last chunk is shorter, so compile mode pads every chunk to one shape."""
    hkl = _hkl()
    rng = np.random.default_rng(3)
    fo2 = rng.uniform(1.0, 100.0, size=len(hkl))
    comm = Comm(0, 3, reduce=lambda t: None)
    kern = _engine(structure, hkl, fo2, device="cuda", comm=comm).kernel
    kern.chunk = 5  # several chunks with a short remainder

    shapes = {
        r.shape[0] if isinstance(r, torch.Tensor) else r.stop - r.start
        for _, r in kern.chunks(kern.step, pad=kern.compile)
    }
    assert shapes == {2 * kern.chunk}


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="compile mode needs CUDA")
def test_compiled_reflections_within_one_step_are_one_unpadded_chunk(structure):
    hkl = _hkl()
    rng = np.random.default_rng(3)
    eng = _engine(structure, hkl, rng.uniform(1.0, 100.0, size=len(hkl)), device="cuda")
    kern = eng.kernel
    assert kern.n_refl < 2 * kern.chunk
    whole = slice(0, kern.n_refl)
    assert list(kern.chunks(kern.step, pad=kern.compile)) == [(whole, whole)]


def test_sharded_precondition_gives_every_rank_the_unsharded_scale(structure):
    """Every rank's ``precondition()`` reproduces the unsharded scale, the one that holds the
    restraints and the others."""
    hkl = _hkl()
    rng = np.random.default_rng(5)
    fo2 = rng.uniform(1.0, 100.0, size=len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]

    reference = _engine(structure, hkl, fo2, restraints=restraints)
    reference.preconditioner.update()
    ref = reference.parameters
    ref_sx, ref_su6 = block(ref, "x", ref.scale).clone(), block(ref, "u", ref.scale).clone()
    ref_slk = float(block(ref, "lk", ref.scale))

    def rank(comm):
        eng = _engine(structure, hkl, fo2, restraints=restraints, comm=comm)
        eng.preconditioner.update()
        p = eng.parameters
        return (
            block(p, "x", p.scale).clone(),
            block(p, "u", p.scale).clone(),
            float(block(p, "lk", p.scale)),
        )

    for sx, su6, slk in run_ranks(2, rank):
        # float32 per-atom terms regroup with the chunking: reassociation noise, not sharding
        torch.testing.assert_close(sx, ref_sx, rtol=1e-6, atol=1e-9)
        torch.testing.assert_close(su6, ref_su6, rtol=1e-6, atol=1e-9)
        assert slk == pytest.approx(ref_slk, rel=1e-6)


def test_sharded_disorder_step_matches_the_unsharded_step(disordered_structure):
    """``disorder_step()``'s gradient, Gauss-Newton matrix and backtracking trials are summed
    across the ranks; a large damping makes every pass accept its first trial."""
    structure = disordered_structure
    hkl = _hkl(0.7)
    rng = np.random.default_rng(6)
    fo2 = rng.uniform(1.0, 100.0, size=len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]
    damping = 10.0

    reference = _engine(structure, hkl, fo2, restraints=restraints)
    reference.preconditioner.update()
    _disorder_step(reference, damping=damping)
    ref_after = _leaves(reference)

    def rank(comm):
        eng = _engine(structure, hkl, fo2, restraints=restraints, comm=comm)
        eng.preconditioner.update()
        _disorder_step(eng, damping=damping)
        return _leaves(eng)

    for leaves in run_ranks(2, rank):
        torch.testing.assert_close(leaves, ref_after, rtol=1e-6, atol=1e-9)


def test_sharded_disorder_step_with_sump_takes_the_same_step_on_every_rank(tmp_path):
    """``SUMP`` is held by rank 0 in the loss, but its curvature enters the normal matrix of every
    rank, which all solve for the same step."""
    path = tmp_path / "sump.ins"
    path.write_text(DISORDER_INS.format(fv=0.6).replace("HKLF 4", "SUMP 0.5 0.005 1 2\nHKLF 4"))
    structure = read_shelx(path)
    hkl = _hkl(0.7)
    fo2 = np.random.default_rng(6).uniform(1.0, 100.0, size=len(hkl))
    damping = 10.0

    reference = _engine(structure, hkl, fo2)
    reference.preconditioner.update()
    _disorder_step(reference, damping=damping)
    ref_after = _leaves(reference)
    assert float(block(reference.parameters, "fv").detach().abs().max()) > 0

    def rank(comm):
        eng = _engine(structure, hkl, fo2, comm=comm)
        eng.preconditioner.update()
        _disorder_step(eng, damping=damping)
        return _leaves(eng)

    for leaves in run_ranks(2, rank):
        torch.testing.assert_close(leaves, ref_after, rtol=1e-6, atol=1e-9)


def test_sharded_refine_matches_the_unsharded_refine_trajectory(structure):
    """A multi-macrocycle refinement under 3-way sharding traces the same history on every rank
    as the unsharded one. The preconditioner is left out, whose float32 per-atom terms differ
    with the grouping of the reflections (``test_sharded_precondition_...``)."""
    hkl = _hkl()
    rng = np.random.default_rng(2)
    fo2 = rng.uniform(1.0, 100.0, size=len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]

    def refine(comm=None):
        eng = _engine(structure, hkl, fo2, restraints=restraints, comm=comm)
        return eng.refine(macrocycles=2, iterations=10, precondition=False)

    reference = refine()
    for fit in run_ranks(3, refine):
        assert [h["R1"] for h in fit.history] == pytest.approx(
            [h["R1"] for h in reference.history], rel=1e-8
        )
        assert [h["objective"] for h in fit.history] == pytest.approx(
            [h["objective"] for h in reference.history], rel=1e-8
        )


def test_a_sharded_twin_objective_sums_to_the_unsharded_objective():
    hkl, (fc2, *_) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    fo2 = fc2 * np.random.default_rng(4).uniform(0.8, 1.2, len(fc2))
    data = Reflections(hkl, fo2, np.maximum(0.02 * fo2, 0.1))

    def engine(comm=None):
        eng = iam_engine(
            DATA / "twin.ins", data, swat=True, precision="double", riding="translate", comm=comm
        )
        eng.loss.refresh_weights()
        return eng

    full = engine()
    reference = full.loss.objective(backward=True)
    grads = full.parameters.p.grad.clone()

    def rank(comm):
        eng = engine(comm)
        return eng.loss.objective(backward=True), eng.parameters.p.grad.clone()

    for total, rank_grad in run_ranks(3, rank):
        assert total == pytest.approx(reference, rel=1e-10)
        # the scale's gradient is ~0
        torch.testing.assert_close(rank_grad, grads, rtol=1e-10, atol=1e-12 * reference)


def test_unsharding_gives_rank_zero_the_unsharded_engine(structure):
    hkl = _hkl()
    fo2 = np.random.default_rng(8).uniform(1.0, 100.0, size=len(hkl))
    restraints = [DistanceRestraint(0, 1, 1.4, 0.01)]
    reference = _engine(structure, hkl, fo2, restraints=restraints)
    reference.refine(macrocycles=1, iterations=5, precondition=False)
    ref_table = reference.loss.reflection_table()

    def rank(comm):
        eng = _engine(structure, hkl, fo2, restraints=restraints, comm=comm)
        eng.refine(macrocycles=1, iterations=5, precondition=False)
        eng.unshard(iam_form_factors(structure))
        return eng.loss.reflection_table() if comm.is_root else None

    table = run_ranks(3, rank)[0]
    for name in ("hkl", "d", "fo2", "sigma"):
        np.testing.assert_array_equal(table[name], ref_table[name])
    for name in ("fc2", "weight", "delta"):
        np.testing.assert_allclose(table[name], ref_table[name], rtol=1e-6, atol=1e-9)
