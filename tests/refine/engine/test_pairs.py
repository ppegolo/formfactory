"""Every pair of features that ``refine kinematical`` allows, refined and checked.

Each case of ``_pairs.CASES`` builds the glycine or rigid-group fixture with a set of features
(``_pairs.build``) and checks one of them against an independent path in the presence of all the
others: the free set against the same run without those reflections, released restraints against
the same model without them, and so on (one ``check_*`` per feature, which takes the built input
and refines it). A case shows that its feature goes with each of the others that its built input
holds; the ``shelxl`` cases compare the model of every feature they hold with SHELXL's reading of
it, and so show each pair among them.
"""

import re

import numpy as np
import pytest
import torch
from _pairs import CASES, build, refine, without
from _workspace import NO_SHELXL, SHELXL_BIN
from helpers import assert_central_differences, block, load_tool, run_ranks

from formfactory.core.settings import Settings, radiation_at
from formfactory.refine.dynamical.model import with_coordinates
from formfactory.refine.options import K, resolve
from formfactory.structure.shelx import (
    parse_shelx,
    read_hkl,
    read_shelx,
    write_hkl,
)

#: The bounds of a comparison of coordinates and U (fractions, Å^2): two paths that differ in the
#: order of their sums, through a dense solve of the disorder steps, through SHELXL's merge of the
#: data under another model (whose printed values differ in the last digit), and to a converged
#: minimum.
EXACT, STEPS, REMERGED, CONVERGED = 1e-7, 2e-6, 1e-5, 2e-5


def tolerance(features):
    """The bound of a comparison of two runs with ``features``."""
    return (
        REMERGED if "shelxl_merge" in features else STEPS if "disorder_steps" in features else EXACT
    )


def _same(a, b, atol):
    """Assert two runs refined to the same finite model and agreement."""
    for run in (a, b):
        assert np.isfinite(run["frac"]).all() and np.isfinite(run["u"]).all()
        assert np.isfinite(run["wR2"]) and np.isfinite(run["R1"])
    np.testing.assert_allclose(a["frac"], b["frac"], rtol=0, atol=atol)
    np.testing.assert_allclose(a["u"], b["u"], rtol=0, atol=atol)
    assert a["R1"] == pytest.approx(b["R1"], rel=min(100 * atol, 1e-2))


def check_free_set(built, tmp_path, tiny):
    """A held-out reflection leaves the objective: the run equals the run on the data without
    the reflections of its free set."""
    features = built.features
    held = refine(built, tmp_path / "a" / "run")
    table = np.load(tmp_path / "a" / "run" / "reflections.npz")
    keys = read_shelx(built.ins).operations.laue.orbit_key
    free = table["hkl"][~table["work"]]
    raw = read_hkl(built.hkl)
    keep = ~np.isin(keys(raw.hkl), keys(free))
    write_hkl(tmp_path / "work.hkl", raw.hkl[keep], raw.fo2[keep], raw.sigma[keep])
    alone = refine(
        without(built, "free_fraction", "free_file", hkl=tmp_path / "work.hkl"), tmp_path / "b"
    )
    assert len(free) and keep.sum() < len(keep)
    _same(held, alone, tolerance(features))


def check_released(built, tmp_path, tiny):
    """``--release-ordered`` drops the restraints of the well-ordered atoms: the run equals the
    run of the model without those cards (the second card binds O1, which ``disorder``
    splits)."""
    from _pairs import RESTRAINTS, fixture

    features = built.features
    dropped = RESTRAINTS[fixture(features)][: 1 if features & {"disorder", "disorder_steps"} else 2]
    text = built.ins.read_text()
    for card in dropped:
        text = text.replace(card + "\n", "")
    (tmp_path / "b.ins").write_text(text)
    _same(
        refine(built, tmp_path / "a" / "run"),
        refine(without(built, "release_ordered", ins=tmp_path / "b.ins"), tmp_path / "b"),
        tolerance(features),
    )


def _freed(text, kind):
    """``text`` with each riding group of hydrogens that ``--free-h kind`` frees opened: its
    ``AFIX`` card becomes ``AFIX 0``."""
    structure = parse_shelx(text)
    atoms = structure.atoms
    freed = {
        a.label.upper()
        for a in atoms
        if a.atomic_number == 1
        and a.pivot is not None
        and atoms[a.pivot].group is None
        and (kind == "all" or (a.part == 0 and atoms[a.pivot].part == 0))
    }
    known = {a.label.upper() for a in atoms}
    lines = text.splitlines()
    for k, line in enumerate(lines):
        words = line.split()
        if not words or words[0].upper() != "AFIX" or words[1] == "0":
            continue
        group = []
        for after in lines[k + 1 :]:
            head = after.split()[:1]
            if head and head[0].upper() == "AFIX":
                break
            if head and head[0].upper() in known:
                group.append(head[0].upper())
        if group and set(group) <= freed:
            lines[k] = "AFIX 0"
    return "\n".join(lines) + "\n"


def check_free_hydrogens(built, tmp_path, tiny):
    """``--free-h`` frees the riding hydrogens outside rigid groups (``ordered``: of ``PART 0``
    atoms and pivots): the run equals the run of the model with those hydrogens out of their
    groups."""
    features = built.features
    kind = "ordered" if "free_h_ordered" in features else "all"
    (tmp_path / "b.ins").write_text(_freed(built.ins.read_text(), kind))
    _same(
        refine(built, tmp_path / "a" / "run"),
        refine(without(built, "free_h", ins=tmp_path / "b.ins"), tmp_path / "b"),
        tolerance(features),
    )


def check_rounds(built, tmp_path, tiny):
    """The second HAR round starts from the first: the run equals one round from the model its
    first round wrote. Spherical atoms and a table do not change between rounds: the run is
    one round, the run with ``--har-iterations 1``."""
    if "ml" not in built.features:
        many = refine(built, tmp_path / "a" / "run")
        assert len(many["summary"].details["har_iterations"]) == 1
        _same(many, refine(without(built, har_iterations=1), tmp_path / "b"), EXACT)
        return
    two = refine(built, tmp_path / "a" / "run")
    one = refine(
        without(built, ins=tmp_path / "a" / "run" / "iteration_0.res", har_iterations=1),
        tmp_path / "b",
    )
    assert len(two["summary"].details["har_iterations"]) == 2
    _same(two, one, tolerance(built.features))


def check_shelxl_merge(built, tmp_path, tiny):
    """``--merge shelxl`` refines SHELXL's merged list: the reflections the run refined against
    are that list, merged on its own from the input (OMIT, SHEL and the free set applied)."""
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.shelxl.merge import shelxl_merge

    refine(built, tmp_path / "a" / "run")
    problem = RefinementProblem.of(read_shelx(built.ins), swat=None)
    listed = problem.select(shelxl_merge(built.ins, built.hkl, problem.merge_group))
    table = np.load(tmp_path / "a" / "run" / "reflections.npz")
    assert np.array_equal(table["hkl"], listed.hkl)
    np.testing.assert_allclose(table["fo2"], listed.fo2, rtol=1e-12)
    np.testing.assert_allclose(table["sigma"], listed.sigma, rtol=1e-12)


def check_disorder_steps(built, tmp_path, tiny):
    """The dense steps on the disorder subspace only speed the minimisation: the converged run
    equals the converged run without them."""
    built = without(built, cycles=15, iterations=60)
    _same(
        refine(built, tmp_path / "a" / "run"),
        refine(without(built, disorder_steps=0), tmp_path / "b"),
        CONVERGED,
    )


def check_table(built, tmp_path, tiny):
    """A table is read as the form factors it holds: the run with a table of the spherical atoms
    equals the run with the spherical atoms."""
    _same(
        refine(built, tmp_path / "a" / "run"),
        refine(without(built, "table", ff="iam"), tmp_path / "b"),
        tolerance(built.features),
    )


def check_ml(built, tmp_path, tiny):
    """The run takes the ML form factors of its settings: it equals the run with a table of the
    form factors that the public expansion (``expansion_form_factors``) gives for the radiation,
    fragment and unit of the features, without the run's factory or its resolved settings, to
    the largest ``|q|`` of the data plus the route's margin; the table run adds the dispersion."""
    from _pairs import FRAGMENT, fixture, table_of

    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    features = built.features
    ml = refine(built, tmp_path / "a" / "run")
    structure = read_shelx(built.ins)
    hkl = np.load(tmp_path / "a" / "run" / "reflections.npz")["hkl"]
    settings = Settings.resolve(
        radiation="electron" if "electron" in features else "xray",
        partition="hirshfeld",
        unit="molecule" if "molecule" in features else "cell",
        charge=0,
        multiplicity=1,
        fragment=[FRAGMENT[fixture(features)]] if "fragment" in features else [],
    )
    q_max = float(np.linalg.norm(structure.cell.q(hkl), axis=1).max()) + 0.05
    table_of(
        structure,
        hkl,
        expansion_form_factors(
            structure, load_density_model(str(tiny), "cpu"), q_max, settings=settings
        ),
        tmp_path / "ml.tscb",
    )
    _same(
        ml,
        refine(
            without(
                built, "model", "fragment", "unit", ff="table", table=str(tmp_path / "ml.tscb")
            ),
            tmp_path / "b",
        ),
        tolerance(features),
    )


def check_ml_fab(built, tmp_path, tiny):
    """The ML term of ``formfactory fab`` added to spherical atoms is the ML form factors at the
    geometry it was computed at: at the start, the run with the term written by ``make_fab`` in
    place of the built ``.fab`` has the F_c of the run with ML form factors and no ``.fab``, to
    the precision of the term's file."""
    from formfactory.shelxl.abin import make_fab

    term = tmp_path / "term"
    term.mkdir()
    (term / "m.ins").write_text(built.ins.read_text())
    raw = read_hkl(built.hkl)
    write_hkl(term / "m.hkl", raw.hkl, raw.fo2, raw.sigma)
    make_fab(term / "m.ins", Settings.resolve(model=str(tiny), device="cpu"))
    (tmp_path / "b.ins").write_text(re.sub(r"(?m)^ABIN\n", "", built.ins.read_text()))
    with_term = without(built, fab=str(term / "m.fab"))
    start = [
        refine(without(run, cycles=0), tmp_path / name)
        for name, run in (
            ("a0", with_term),
            ("b0", without(built, "fab", ins=tmp_path / "b.ins", ff="ml", model=str(tiny))),
        )
    ]
    fc2 = [np.load(tmp_path / name / "reflections.npz")["fc2"] for name in ("a0", "b0")]
    np.testing.assert_allclose(fc2[0], fc2[1], rtol=1e-4, atol=1e-4 * fc2[1].mean())
    assert start[0]["R1"] == pytest.approx(start[1]["R1"], rel=1e-5)


def check_distributed(built, tmp_path, tiny):
    """Two ranks that split the reflections refine as one process (the ranks are threads)."""
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.inputs.load import load_inputs, read_inputs
    from formfactory.refine.engine.workflow import _HarRefinement, har_rounds
    from formfactory.refine.minimise import har_loop
    from formfactory.refine.run import Run

    spec = resolve(K, built.given)
    inputs = load_inputs(
        Run(tmp_path / "in", "cpu", False),
        built.ins,
        built.hkl,
        spec,
        *read_inputs(built.ins, built.hkl, spec),
    )
    model = load_density_model(str(tiny), "cpu") if spec["ff"] == "ml" else None

    def rounds(run):
        har = _HarRefinement(run, inputs, model)
        last = har_loop(har_rounds(spec), har.refine, har.advance)[-1]
        return last.engine.parameters.refined()[0], last.fit.R1

    reference = rounds(Run(tmp_path / "single", "cpu", False))

    def rank(comm):
        run = Run(tmp_path / f"rank{comm.rank}", "cpu", False)
        run.comm = comm
        return rounds(run)

    for frac, r1 in run_ranks(2, rank):
        np.testing.assert_allclose(frac, reference[0], rtol=0, atol=1e-5)
        assert r1 == pytest.approx(reference[1], rel=1e-4)


def check_exact(built, tmp_path, tiny):
    """The gradient of ``--exact`` is the derivative of the objective with the form factors
    predicted again at each geometry by the route's factory, with every other feature in the
    model: on the first 60 reflections, at the start (the form factors predicted at its
    positions, which the rigid groups move from the input's), along one random step of the
    positions and rigid-group rotations, against central differences
    (``helpers.assert_central_differences``), to which the density response contributes well
    above their noise."""
    from formfactory.refine.engine.workflow import form_factor_build, start_engine
    from formfactory.tables.factory import form_factors

    raw = read_hkl(built.hkl)
    write_hkl(tmp_path / "few.hkl", raw.hkl[:60], raw.fo2[:60], raw.sigma[:60])
    spec = resolve(K, built.given)
    engine = start_engine(built.ins, tmp_path / "few.hkl", tmp_path / "a" / "run", spec)
    loss, params = engine.loss, engine.parameters
    response, structure = loss.density_response, params.structure
    build = form_factor_build(
        spec.with_values(radiation=radiation_at(spec["radiation"], structure.wavelength))
    )
    inv_cell = np.linalg.inv(structure.cell)

    def objective(p):
        with torch.no_grad():
            params.p.copy_(p)
            x = params.positions().numpy()
        engine.kernel.set_form_factors(
            form_factors(
                build,
                with_coordinates(structure, x @ inv_cell),
                response.hkl,
                response.density_model,
            )
        )
        return loss.objective(backward=False)

    p0 = params.p.detach().clone()
    objective(p0)
    loss.update_density_response()
    v = loss.linear_term[0]
    params.p.grad = None
    loss.objective()
    gradient = params.p.grad.clone()
    loss.linear_term = None

    rng = np.random.default_rng(5)
    direction = torch.zeros_like(p0)
    for name in ("x", "rot"):
        step = block(params, name, direction)
        step.copy_(torch.as_tensor(rng.normal(size=tuple(step.shape))))
    dx = torch.autograd.functional.jvp(lambda p: params.unpack(p).x, p0, direction)[1]
    direction, dx = direction / dx.norm(), dx / dx.norm()
    scale = float(v.norm())
    assert abs(float((v * dx).sum())) > 1e-2 * scale
    assert_central_differences(objective, p0, [direction], [float(gradient @ direction)], scale)


def check_shelxl(built, tmp_path, tiny):
    """The model of every feature reads as SHELXL reads it, at zero cycles
    (``tools/compare_shelxl.py``)."""
    compare = load_tool("compare_shelxl")
    if "fab" in built.given:
        (tmp_path / "a" / "mask.fab").rename(built.ins.with_suffix(".fab"))
    record = compare.compare_one(built.ins, built.hkl, tmp_path / "work")
    differs = [item["quantity"] for item in record["findings"] if item["status"] == "differs"]
    assert (record["verdict"], differs) == ("agrees", [])


CHECKS = {
    "free_fraction": check_free_set,
    "free_file": check_free_set,
    "released": check_released,
    "free_h_ordered": check_free_hydrogens,
    "free_h_all": check_free_hydrogens,
    "rounds": check_rounds,
    "shelxl_merge": check_shelxl_merge,
    "disorder_steps": check_disorder_steps,
    "table": check_table,
    "ml": check_ml,
    "fragment": check_ml,
    "molecule": check_ml,
    "ml_fab": check_ml_fab,
    "distributed": check_distributed,
    "exact": check_exact,
    "shelxl": check_shelxl,
}


@pytest.mark.exhaustive
@pytest.mark.parametrize(
    ("feature", "others"),
    [
        pytest.param(
            f,
            o,
            id=f"{f}-{o.replace(' ', '+')}",
            marks=pytest.mark.skipif(not SHELXL_BIN, reason=NO_SHELXL)
            if {f, *o.split()} & {"shelxl", "shelxl_merge"}
            else (),
        )
        for f, o in CASES
    ],
)
def test_a_feature_holds_with_the_others(feature, others, tmp_path, tiny_model):
    features = frozenset(others.split()) | ({feature} if feature != "shelxl" else set())
    built = build(features, tmp_path / "a", tiny_model)
    assert built.features >= features
    CHECKS[feature](built, tmp_path, tiny_model)
