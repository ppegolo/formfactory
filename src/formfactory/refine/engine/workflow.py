"""Engine refinement with spherical (IAM), ML Hirshfeld or tabulated form factors.

The procedure behind ``formfactory refine kinematical``: read the inputs
(:mod:`~formfactory.refine.engine.inputs.load`), run the rounds of the HAR loop, write the outputs.
Writes to the run directory: ``refined.res``, ``refined.npz`` (fractional coordinates, Cartesian
U, labels), ``reflections.npz``, ``refined.cif``, ``refined.fcf``, ``geometry.json``, the maps
(``residual.cube``, ``fo.cube``, ``peaks.json``, ``coefficients.npz``), with several HAR
iterations ``iteration_<k>.res``, and last ``result.json`` (a
:class:`~formfactory.refine.run.RunSummary`: statistics, per-cycle history, timings, options,
provenance).
"""

from __future__ import annotations

import json
import logging
import time
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.core.errors import InputError
from formfactory.refine.engine.inputs.load import Inputs, load_inputs, read_inputs
from formfactory.refine.engine.outputs.cif_writer import CifRun, write_cif, write_fcf
from formfactory.refine.engine.outputs.maps import map_coefficients, write_maps
from formfactory.refine.engine.outputs.statistics import shells
from formfactory.refine.engine.refinement import restraint_cards
from formfactory.refine.engine.refinement.parameters import swat_warning
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import (
    Exact,
    SolventSpec,
    TableSpec,
)
from formfactory.refine.minimise import har_loop
from formfactory.refine.options import (
    HAR_MAX_ITERATIONS,
    HAR_MAX_ITERATIONS_EXACT,
    SHIFT_SU_TOLERANCE,
    EngineSpec,
    K,
    recorded,
)
from formfactory.refine.refined import warn_displaced, write_res
from formfactory.refine.run import Run, RunSummary
from formfactory.shelxl.convergence import (
    R1_TOLERANCE,
    TERM_TOLERANCE,
    at_fixed_point,
    atom_shifts,
    term_change,
)
from formfactory.structure.cell import adp_cif_to_cartesian
from formfactory.structure.experiment import default_hkl
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.structure import residue_class
from formfactory.tables.fab import read_fab
from formfactory.tables.factory import FormFactorBuild, form_factors
from formfactory.tables.read import table_labels

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.formfactors.scattering.provider import FormFactorSource
    from formfactory.model.model import DensityModel
    from formfactory.refine.engine.refinement.core import Engine
    from formfactory.refine.engine.refinement.objective import Fit
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)

SOLVENT = ("HOH", "WAT", "DOD", "EOH")

#: atoms above which ``refined.cif`` has no bond and angle tables: the bond search compares all
#: pairs of atoms in each symmetry image, whatever ``--su-parameters`` allows
GEOMETRY_MAX_ATOMS = 2000

#: cell volume (Å^3) above which ``--maps auto`` writes no maps
MAPS_MAX_VOLUME = 20000


def har_rounds(spec: EngineSpec) -> int:
    """Largest number of HAR rounds of a refinement.

    Args:
        spec: The run.

    Returns:
        1 for ``--ff iam`` and ``table``, whose form factors the refined model does not change,
        so that the run is converged after one round whatever ``--har-iterations`` and
        ``--convergence``; for ``--ff ml``, ``--har-iterations``, or if it is not given
        ``HAR_MAX_ITERATIONS`` (``HAR_MAX_ITERATIONS_EXACT`` with ``--exact``). The loop ends
        earlier once ``--convergence`` is met, unless it is ``none``.
    """
    if spec["ff"] != "ml":
        return 1
    if spec["har_iterations"] is not None:
        return spec["har_iterations"]
    return HAR_MAX_ITERATIONS_EXACT if spec["exact"] else HAR_MAX_ITERATIONS


#: The options of ``formfactory refine kinematical`` that ``result.json`` records, in order; the
#: machine and science settings follow under ``settings``.
RECORDED = recorded(K)


def recorded_options(spec: EngineSpec) -> dict[str, Any]:
    """The options of a run as its ``result.json`` records them.

    Args:
        spec: The run.

    Returns:
        ``{name: value}`` of ``RECORDED``, and ``settings``
        (:meth:`~formfactory.core.settings.Settings.record`).
    """
    return {**{name: spec[name] for name in RECORDED}, "settings": spec.settings.record()}


def form_factor_build(spec: EngineSpec) -> FormFactorBuild:
    """How a refinement builds its form factors.

    The ML expansion reaches 0.05 1/Å beyond the largest ``|q|`` of the reflections and is
    evaluated on the run's device, and the dispersion of the model is added.

    Args:
        spec: The run.

    Returns:
        The build.
    """
    return FormFactorBuild(
        spec.settings,
        ff=spec["ff"],
        table=spec["table"],
        lmax=spec["lmax"],
        q_margin=0.05,
        ml_device=spec["device"],
        dispersion=True,
    )


def well_ordered(structure: Structure, ueq_max: float) -> list[int]:
    """Indices of non-H, PART 0, non-solvent atoms with starting U_eq (Å²) below ``ueq_max``.

    Args:
        structure: The model.
        ueq_max: Upper limit of the starting ``U_eq``, Å².

    Returns:
        Indices into ``structure.atoms``.
    """
    out = []
    for k, a in enumerate(structure.atoms):
        if a.atomic_number == 1 or a.part != 0 or residue_class(a.residue) in SOLVENT:
            continue
        ueq = (
            np.trace(adp_cif_to_cartesian(a.aniso, structure.cell)) / 3
            if a.aniso is not None
            else a.uiso
        )
        if ueq is not None and ueq < ueq_max:
            out.append(k)
    return out


def _write_refined_cif(
    engine: Engine,
    refined: RefinedModel,
    table: dict[str, Any],
    run: CifRun,
    summary: RunSummary,
    out: Path,
    name: str,
    spec: EngineSpec,
    covariance: Tensor | None = None,
) -> tuple[Tensor | None, dict[str, np.ndarray] | None]:
    """Write refined.cif (and refined.fcf) with full-matrix standard uncertainties.

    Standard uncertainties are computed up to ``--su-parameters`` parameters (one normal-matrix
    column per parameter; 0 turns them off), unless ``covariance`` of the engine's parameters is
    given; with them, the largest shift over standard uncertainty of the last macrocycle goes to
    the file and to ``summary.details`` (``shift_su``, ``shift_su_parameter``). If the device runs
    out of memory computing them, the files are written without them and
    ``summary.details["su_skipped"]`` and a warning say why. The bond, angle and hydrogen-bond
    tables are written up to ``GEOMETRY_MAX_ATOMS`` atoms, with or without standard uncertainties.
    Returns the covariance the standard uncertainties came from and the standard uncertainties
    (:meth:`~formfactory.refine.engine.refinement.uncertainties.Uncertainties.site_uncertainties`),
    or ``None`` without them.
    """
    import torch

    from formfactory.refine.engine.outputs.geometry import geometry_table

    n_par = engine.parameters.layout.n
    su = None
    if 0 < n_par <= spec["su_parameters"]:
        t = time.perf_counter()
        try:
            if covariance is None:
                covariance = engine.uncertainties.parameter_covariance(
                    max_parameters=spec["su_parameters"]
                )
            su = engine.uncertainties.site_uncertainties(covariance=covariance)
            assert run.fit.cycle_start is not None  # set by Engine.refine
            shift_su, index = engine.uncertainties.shift_over_su(run.fit.cycle_start, covariance)
            run = replace(run, shift_su=shift_su)
            summary.details["shift_su"] = shift_su
            summary.details["shift_su_parameter"] = engine.parameters.parameter_label(index)
            log.info(
                f"standard uncertainties ({n_par} parameters, full matrix): "
                f"{time.perf_counter() - t:.0f} s"
            )
        except torch.cuda.OutOfMemoryError:
            su, covariance = None, None
            torch.cuda.empty_cache()
            reason = (
                f"the device ran out of memory computing the covariance of the {n_par} "
                f"parameters; run on a device with more memory (--device cpu) or set "
                f"--su-parameters below {n_par} to skip them"
            )
            summary.details["su_skipped"] = reason
            log.warning(f"no standard uncertainties: {reason}")
    elif n_par > spec["su_parameters"] > 0:
        log.info(
            f"no standard uncertainties: {n_par} parameters, more than --su-parameters "
            f"{spec['su_parameters']}"
        )
    geometry = None
    if len(refined.structure.atoms) <= GEOMETRY_MAX_ATOMS:
        geometry = geometry_table(
            refined,
            None if covariance is None else engine.uncertainties.position_covariance(covariance),
        )
        (out / "geometry.json").write_text(json.dumps(geometry, indent=1))
    else:
        log.info(
            f"no geometry table: {len(refined.structure.atoms)} atoms, more than "
            f"{GEOMETRY_MAX_ATOMS}"
        )
    write_cif(
        out / "refined.cif", refined, table, run, uncertainties=su, geometry=geometry, name=name
    )
    write_fcf(out / "refined.fcf", refined.structure, table, name=name)
    return covariance, su


def _percent(value: float | None) -> str:
    """``value`` as a percentage, or ``n/a`` when it is not defined (no equivalent observations)."""
    return "n/a" if value is None else f"{value * 100:.2f} %"


def _reflection_file(ins: str | Path, hkl: str | Path | None) -> Path | None:
    """The ``.hkl`` given, or ``NAME.hkl`` beside a ``NAME.ins``; ``None`` for a CIF."""
    hkl = default_hkl(ins, hkl)
    return None if hkl is None else Path(hkl)


def _log_inputs(inputs: Inputs) -> None:
    """Log the size of the model and the reflections, and the agreement of the merge."""
    log.info(
        f"{len(inputs.structure.atoms)} atoms, {len(inputs.data.hkl)} unique reflections, "
        f"{len(inputs.problem.geometry)} restraints"
    )
    log.info(
        f"merge ({inputs.spec['merge']}): {len(inputs.raw.hkl)} observations, R(int) "
        f"{_percent(inputs.data.r_int)}, R(sigma) {_percent(inputs.data.r_sigma)}"
    )


@dataclass(frozen=True)
class _Criteria:
    """What the HAR loop measures of a round to decide whether it has converged.

    Attributes:
        shift: The largest move of an atom in the round, Å.
        term_change: With ``--convergence fc``, the relative root-mean-square change of F_c from
            the round before; ``None`` in the first round.
        term_met: With ``fc``, whether F_c and R1 have stopped changing.
        shift_su: With ``fc``, the largest shift of a parameter in the round over its standard
            uncertainty, and the parameter; ``None`` where it was not measured.
    """

    shift: float
    term_change: float | None = None
    term_met: bool = False
    shift_su: tuple[float, str] | None = None


def _converged(spec: EngineSpec, criteria: _Criteria) -> bool:
    """Whether a round meets ``--convergence``.

    ``shift``: no atom moved by ``--tol`` (Å) or more. ``fc``: F_c and R1 have stopped changing,
    and no parameter moved by ``SHIFT_SU_TOLERANCE`` standard uncertainties or more where that
    was measured.
    """
    if spec["convergence"] == "shift":
        return criteria.shift < spec["tol"]
    return criteria.term_met and (
        criteria.shift_su is None or criteria.shift_su[0] < SHIFT_SU_TOLERANCE
    )


@dataclass
class _Round:
    """One round of the HAR loop.

    Its engine, form factors, final agreement and summary entry, the values of the refined
    parameters it started from (``theta0 + scale * p``), and, once measured, its convergence
    criteria.
    """

    engine: Engine
    form_factors: FormFactorSource
    fit: Fit
    record: dict
    before: Tensor
    criteria: _Criteria | None = None


class _HarRefinement:
    """The rounds of a refinement with form factors rebuilt from the refined model.

    Args:
        run: The run.
        inputs: What the first round starts from.
        model: The density model, for ``--ff ml``.
    """

    def __init__(self, run: Run, inputs: Inputs, model: DensityModel | None) -> None:
        self.run, self.inputs, self.model = run, inputs, model
        self.structure, self.problem = inputs.structure, inputs.problem
        self.source = inputs.source  # the text ``structure`` is read from
        #: the displacement of every atom from the input model before the current round, in
        #: fractional coordinates (a written ``.res`` wraps coordinates, a re-read model forgets)
        self.travel = np.zeros_like(inputs.structure.frac)
        self.rounds = har_rounds(inputs.spec)
        self.previous: tuple[np.ndarray, float] | None = None  # F_c and R1 of the last round
        #: the values of the refined parameters at the end of the previous round: the shift of a
        #: round is measured from them, not from the model written to a ``.res`` file and read
        #: back, which rounds the parameters
        self.theta: Tensor | None = None
        #: the covariance of the last round's parameters, when its shift/s.u. was measured
        self.covariance: Tensor | None = None
        self.start: Fit | None = None
        self.start_iam: Fit | None = None
        #: the atoms whose restraints ``--release-ordered`` drops, chosen from the input model
        self.ordered = (
            None
            if inputs.spec["release_ordered"] is None
            else np.array(well_ordered(inputs.structure, inputs.spec["release_ordered"]))
        )
        self.seconds = {"form_factors": 0.0, "setup": 0.0, "refine": 0.0}

    def refine(self, iteration: int) -> _Round:
        """Build the form factors and the engine of a round from the current model and refine.

        Args:
            iteration: The round, from 0.

        Returns:
            The round.
        """
        from formfactory.refine.engine.refinement.core import Engine

        run, spec, data = self.run, self.inputs.spec, self.inputs.data
        t1 = time.perf_counter()
        build = form_factor_build(spec)
        ff = form_factors(
            build,
            self.structure,
            data.hkl,
            self.model,
            dist=run.comm if run.comm.world > 1 else None,
        )
        t2 = time.perf_counter()
        density_response = None
        if spec["exact"]:
            from formfactory.refine.engine.refinement.density_response import (
                HirshfeldDensityResponse,
                RIDensityResponse,
            )

            assert self.model is not None  # check() requires --ff ml with --exact
            hkl = np.asarray(data.hkl)
            density_response = (
                HirshfeldDensityResponse(
                    self.structure,
                    hkl,
                    self.model,
                    settings=build.settings,
                    lmax=build.lmax,
                    chunk=spec["exact_chunk"],
                )
                if build.settings.partition == "hirshfeld"
                else RIDensityResponse(
                    self.structure,
                    hkl,
                    self.model,
                    settings=build.settings,
                    chunk=spec["exact_chunk"],
                )
            )
        iam = (
            form_factors(replace(build, ff="iam"), self.structure, data.hkl)
            if iteration == 0 and spec["ff"] != "iam"
            else None
        )
        engine = Engine(
            self.problem,
            data,
            ff if iam is None else iam,
            device=spec["device"],
            chunk=spec["chunk"],
            solvent=SolventSpec(
                bounds=spec["swat_bounds"] == "on",
                fab=read_fab(spec["fab"]) if spec["fab"] else None,
            ),
            precision=spec["precision"],
            free=self.inputs.free,
            exact=Exact(density_response, prox=spec["exact_prox"]),
            table=TableSpec(dir=run.dir),
            max_u=spec["max_u"],
            comm=run.comm,
        )
        if self.ordered is not None:
            n = engine.loss.release_restraints(self.ordered)
            if iteration == 0:
                log.info(
                    f"released {n} restraint terms on {len(self.ordered)} well-ordered atoms "
                    f"(U_eq < {spec['release_ordered']})"
                )
        t3 = time.perf_counter()
        if iteration == 0:
            # the first round's engine starts on the IAM table for the start statistics, and
            # refines with the requested form factors
            start_iam = engine.statistics()
            if iam is not None:
                engine.kernel.set_form_factors(ff)
            start = engine.statistics() if iam is not None else start_iam
            self._log_start(engine, start, None if iam is None else start_iam)
            self.start, self.start_iam = start, start_iam
        before = engine.parameters.values() if self.theta is None else self.theta
        fit = engine.refine(
            macrocycles=spec["cycles"],
            iterations=spec["iterations"],
            disorder_steps=spec["disorder_steps"],
        )
        exact_log = []
        if density_response is not None and engine.loss.linear_term is not None:
            v = engine.loss.linear_term[0].detach().cpu().numpy()
            exact_log.append(
                {
                    "norm": float(np.linalg.norm(v)),
                    "max_atom": float(np.linalg.norm(v, axis=1).max()),
                }
            )
            log.info(
                f"density-response term |v| at the last macrocycle: {exact_log[-1]['norm']:.3g}"
            )
        t4 = time.perf_counter()
        for key, seconds in (("form_factors", t2 - t1), ("setup", t3 - t2), ("refine", t4 - t3)):
            self.seconds[key] += seconds
        if self.rounds > 1:
            log.info(f"HAR iteration {iteration}: R1 {_percent(fit.R1)}, wR2 {_percent(fit.wR2)}")
        return _Round(
            engine,
            ff,
            fit,
            {"iteration": iteration, "R1": fit.R1, "wR2": fit.wR2, "exact_term": exact_log},
            before,
        )

    @staticmethod
    def _log_start(engine: Engine, start: Fit, start_iam: Fit | None) -> None:
        """Log the agreement of the first round before any step.

        ``start_iam`` is that of spherical atoms, given when the round refines with others.
        """
        parts = [f"{len(engine.parameters.special)} atoms on special positions"]
        if values := engine.parameters.free_variable_values():
            parts.append("free variables " + ", ".join(f"{k}: {v:.4f}" for k, v in values.items()))
        if engine.loss.adp_cards:
            parts.append(
                "ADP restraints "
                + ", ".join(
                    f"{card} {' '.join(f'{s:g}' for s in esds)}"
                    for card, esds in engine.loss.adp_cards.items()
                )
            )
        log.info("; ".join(parts))
        if start_iam is not None:
            log.info(
                f"start, spherical atoms: R1 {_percent(start_iam.R1)}, "
                f"wR2 {_percent(start_iam.wR2)}"
            )
        log.info(f"start: R1 {_percent(start.R1)}, wR2 {_percent(start.wR2)}")

    def measure(self, done: _Round) -> _Criteria:
        """Measure the convergence criteria of a round, and record them in it.

        The largest move of an atom. With ``--convergence fc`` also the change of F_c of every
        reflection (relative, root mean square) and of R1 from the previous round, which have
        stopped changing below ``TERM_TOLERANCE`` and ``R1_TOLERANCE`` (the first round has none
        to compare with; see ``formfactory.shelxl.convergence.at_fixed_point``), and the largest
        shift over standard uncertainty of a refined parameter in the round. The standard
        uncertainties are computed once F_c and R1 have stopped changing, and in the last round
        for the report; without them (more parameters than ``--su-parameters``) they are not
        measured.

        Args:
            done: The outcome of a round.

        Returns:
            The criteria, also set as ``done.criteria`` and written to ``done.record``.
        """
        refined = parse_shelx(
            write_res(done.engine.snapshot(), self.source), self.source.path or "."
        )
        shift = max_shift(self.structure, refined)
        done.record["shift"] = shift
        done.criteria = _Criteria(shift)
        if self.inputs.spec["convergence"] == "shift":
            return done.criteria
        kernel = done.engine.kernel
        fc = kernel.comm.all_gather(kernel.fc_all()).cpu().numpy()
        before, self.previous = self.previous, (fc, done.fit.R1)
        change = (
            None
            if before is None
            else term_change(self.inputs.data.hkl, before[0], self.inputs.data.hkl, fc)
        )
        met = at_fixed_point(change, None if before is None else before[1], done.fit.R1)
        self.covariance = None
        shift_su = (
            self._shift_over_su(done)
            if met or done.record["iteration"] + 1 >= self.rounds
            else None
        )
        done.record["term_change"] = change
        done.record["shift_su"], done.record["shift_su_parameter"] = shift_su or (None, None)
        done.criteria = _Criteria(shift, change, met, shift_su)
        return done.criteria

    def converged(self, done: _Round) -> bool:
        """Whether the HAR loop needs no further round after ``done``, measured by :meth:`measure`.

        Args:
            done: The outcome of a round.

        Returns:
            True if the round meets ``--convergence``.
        """
        return _converged(self.inputs.spec, self.measure(done))

    def _shift_over_su(self, done: _Round) -> tuple[float, str] | None:
        """The largest shift of a parameter over its standard uncertainty, and the parameter.

        Returns ``None`` when the standard uncertainties are off (``--su-parameters``), too many
        to compute, or the device ran out of memory computing them.
        """
        import torch

        spec, parameters = self.inputs.spec, done.engine.parameters
        if not 0 < parameters.layout.n <= spec["su_parameters"]:
            return None
        try:
            covariance = done.engine.uncertainties.parameter_covariance(spec["su_parameters"])
            value, index = done.engine.uncertainties.shift_over_su(done.before, covariance)
        except torch.cuda.OutOfMemoryError:
            torch.cuda.empty_cache()
            log.warning("no shift over standard uncertainty: the device ran out of memory")
            return None
        self.covariance = covariance
        return value, parameters.parameter_label(index)

    def advance(self, iteration: int, done: _Round) -> None:
        """Start the next round from the refined model of this one.

        The round's engine and form factors are released, so that no finished round holds a
        form-factor table.

        Args:
            iteration: The round that ended.
            done: Its outcome.
        """
        self.covariance = None
        self.theta = done.engine.parameters.values()
        self.source = replace(self.source, text=write_res(done.engine.snapshot(), self.source))
        self.run.write(f"iteration_{iteration}.res", self.source.text)
        self.travel = self.travel + done.engine.parameters.refined()[0] - self.structure.frac
        # read as the input, next to which its ``+name`` includes lie
        self.structure = parse_shelx(self.source.text, self.source.path)
        # the cards are the input's, whose warnings the first round logged
        cards = logging.getLogger(restraint_cards.__name__)
        level = cards.level
        cards.setLevel(logging.ERROR)
        try:
            self.problem = RefinementProblem.of(
                self.structure,
                swat=self.problem.swat,
                refine_h_positions=self.problem.refine_h_positions,
            )
        finally:
            cards.setLevel(level)
        del done.engine, done.form_factors


def _write_outputs(
    run: Run,
    inputs: Inputs,
    har: _HarRefinement,
    rounds: list[_Round],
    model: DensityModel | None,
    argv: list[str] | None,
    digests: dict[str, str] | None,
    har_converged: bool | None,
) -> RunSummary:
    """Write what a refinement leaves in the run directory, rank 0 only.

    ``refined.res``, ``refined.npz``, ``reflections.npz``, the maps, ``refined.cif`` and
    ``refined.fcf``, and last ``result.json``, which marks the run as finished. Returns the
    summary written to ``result.json``.
    """
    spec, out = inputs.spec, run.dir
    engine, fit = rounds[-1].engine, rounds[-1].fit
    assert har.start is not None and har.start_iam is not None  # set by the first round
    measured = rounds[-1].criteria
    shift_su = None if measured is None else measured.shift_su
    structure = har.structure
    too_large = structure.cell.volume > MAPS_MAX_VOLUME
    with_maps = not (spec["maps"] == "off" or (spec["maps"] == "auto" and too_large))
    if spec["maps"] == "auto" and too_large:
        log.info(
            f"no maps: the cell volume, {structure.cell.volume:.0f} Å^3, is above "
            f"{MAPS_MAX_VOLUME} (--maps on writes them)"
        )
    refined = engine.snapshot()
    table: dict[str, Any] = engine.loss.reflection_table()
    run.write("refined.res", write_res(refined, har.source))
    warn_displaced(inputs.structure, har.travel + refined.frac - structure.frac)
    for clamp in engine.parameters.active_clamps():
        log.warning(clamp)
    swat = swat_note = None
    if refined.swat is not None:
        g, u = refined.swat
        held = engine.parameters.swat_at_bound()
        swat = {
            "g": g,
            "U": u,
            "at_bound": [name for name, at in zip(("g", "U"), held, strict=True) if at],
        }
        swat_note = swat_warning(g, u)
    np.savez(
        out / "refined.npz",
        frac=refined.frac,
        u=refined.u_cart,
        labels=np.array(table_labels(structure)),
    )
    maps = (
        write_maps(
            refined,
            map_coefficients(engine.kernel),
            out,
            spacing=spec["map_spacing"],
            label=spec["ff"],
        )
        if with_maps
        else None
    )
    np.savez_compressed(out / "reflections.npz", **table)
    summary = RunSummary(
        ins=str(run.published(inputs.ins)),
        ff=spec["ff"],
        radiation=spec["radiation"],
        R1=fit.R1,
        R1_all=fit.R1_all,
        wR2=fit.wR2,
        goof=fit.goof,
        R1_free=fit.R1_free,
        wR2_free=fit.wR2_free,
        n_refl=fit.n_refl,
        argv=argv,
        inputs=digests,
        options=recorded_options(
            spec.with_values(fab=str(run.published(spec["fab"]))) if spec["fab"] else spec
        ),
        seconds={"read": inputs.seconds, **har.seconds, "total": run.seconds},
        provenance=run.provenance(None if model is None else model.checkpoint, spec.settings),
        details={
            "hkl": str(run.published(inputs.hkl)),
            "merge": {
                "rule": spec["merge"],
                "R_int": inputs.data.r_int,
                "R_sigma": inputs.data.r_sigma,
            },
            "R1_start": har.start.R1,
            "wR2_start": har.start.wR2,
            "R1_start_iam": har.start_iam.R1,
            "wR2_start_iam": har.start_iam.wR2,
            "exti": refined.exti or 0.0,
            "swat": swat,
            "free_variables": refined.free_variables,
            "history": fit.history,
            "har_iterations": [r.record for r in rounds],
            "har_converged": har_converged,
            "har_shift_su": shift_su[0] if shift_su else None,
            "har_shift_su_parameter": shift_su[1] if shift_su else None,
            "charge_shift": model.charge_shifts if model is not None else None,
            "maps": maps,
            "shells": shells(table),
        },
    )
    cif = CifRun(
        fit,
        spec["radiation"],
        spec["ff"],
        spec.settings,
        spec["solvent"],
        len(rounds),
        inputs.data,
        residual=maps and maps["residual"],
    )
    covariance, su = _write_refined_cif(
        engine, refined, table, cif, summary, out, inputs.name, spec, har.covariance
    )
    if refined.basf is not None:
        basf_esd = None if su is None else [float(e) for e in su["twin"][1:]]
        summary.details["basf"], summary.details["basf_esd"] = list(refined.basf), basf_esd
        log.info(
            "BASF "
            + " ".join(f"{v:.4f}" for v in refined.basf)
            + ("" if basf_esd is None else " (esd " + ", ".join(f"{e:.4f}" for e in basf_esd) + ")")
        )
    if swat is not None:
        line = f"SWAT g {swat['g']:.4f} U {swat['U']:.3f}"
        if spec["swat_esd"] > 0:
            esd = engine.uncertainties.swat_esd(
                covariance=covariance, tol=1e-3, max_iter=spec["swat_esd"]
            )
            swat["esd_g"], swat["esd_U"] = esd
            line += " (esd {}, {})".format(*("none" if e is None else f"{e:.4f}" for e in esd))
        log.info(line)
    if swat_note:
        log.warning(swat_note)
        summary.details["swat_warning"] = swat_note
    run.save(summary)
    if fit.wR2_free is not None:
        log.info(f"free set: R1 {_percent(fit.R1_free)}, wR2 {_percent(fit.wR2_free)}")
    log.info(
        f"final, with the weights updated after the last cycle: R1 {_percent(fit.R1)}, "
        f"wR2 {_percent(fit.wR2)}, GooF {fit.goof:.3f}"
    )
    written = sorted([*summary.details["outputs"], "result.json"])
    log.info(f"wrote {run.out} in {run.seconds:.0f} s: {', '.join(written)}")
    return summary


def _describe(spec: EngineSpec, last: _Criteria, rounds: list[_Round]) -> str:
    """The largest shift and each stop criterion of the last round, for the log line."""
    text = f"largest shift {last.shift:.4f} Å"
    if spec["convergence"] == "shift":
        return text + ("" if _converged(spec, last) else f" (limit {spec['tol']:g} Å)")
    change = last.term_change
    r1 = f", R1 by {abs(rounds[-1].fit.R1 - rounds[-2].fit.R1):.2g}" if len(rounds) > 1 else ""
    text += (
        f"; F_c{'' if change is None else f' changed by {change:.2g}'}{r1} "
        f"({'met' if last.term_met else 'not met'}, limits {TERM_TOLERANCE:g} and "
        f"{R1_TOLERANCE:g})"
    )
    if last.shift_su is None:
        return (
            text
            + "; shift/s.u. not measured"
            + ("" if last.term_met else " (F_c criterion not met)")
        )
    value, parameter = last.shift_su
    met = value < SHIFT_SU_TOLERANCE
    return text + (
        f"; largest shift/s.u. {value:.2g} for {parameter} "
        f"({'met' if met else 'not met'}, limit {SHIFT_SU_TOLERANCE:g})"
    )


def start_engine(
    ins: str | Path,
    hkl: str | Path | None,
    out: str | Path,
    spec: EngineSpec,
) -> Engine:
    """The engine of the first round of a refinement, at the input model, before any step.

    The inputs are read, checked and merged as :func:`run_refinement` reads them, and the engine
    is built as its first round builds it; ``--cycles`` is not used and nothing is refined.

    Args:
        ins: SHELX ``.ins``/``.res`` input file, or an Olex2 CIF, as for :func:`run_refinement`.
        hkl: SHELX ``.hkl`` reflection file; ``None`` for a CIF, or for ``NAME.hkl`` beside a
            ``NAME.ins``.
        out: Run directory, for what reading the inputs writes (``input.ins`` with ``DISP``
            cards added, the files of a CIF).
        spec: The run (``resolve("refine kinematical", given)``), on one process
            (not ``distributed``).

    Returns:
        The engine, with the overall scale fitted and the weights set.

    Raises:
        InputError: ``distributed`` is set, or the run is refused
            (:func:`~formfactory.refine.compatibility.check`).
    """
    from formfactory.model.model import load_density_model

    if spec["distributed"]:
        raise InputError("start_engine runs on one process, not with --distributed")
    ins, hkl = Path(ins), _reflection_file(ins, hkl)
    experiment, source = read_inputs(ins, hkl, spec)
    run = Run(out, spec["device"], False, spec["deterministic"])
    spec = spec.with_values(cycles=0, device=run.device)
    inputs = load_inputs(run, ins, hkl, spec, experiment, source)
    model = None
    if inputs.spec["ff"] == "ml":
        model = load_density_model(inputs.spec["model"], run.device)
    return _HarRefinement(run, inputs, model).refine(0).engine


def run_refinement(
    ins: str | Path,
    hkl: str | Path | None,
    out: str | Path,
    spec: EngineSpec,
    *,
    argv: list[str] | None = None,
    digests: dict[str, str] | None = None,
) -> RunSummary | None:
    """Refine a SHELX model against its reflections into a run directory.

    The run writes into a staging directory and moves its files into ``out`` once it has
    finished (:class:`~formfactory.refine.run.Run`); a run that fails leaves ``out`` as it was.

    Args:
        ins: SHELX ``.ins``/``.res`` input file, or an Olex2 CIF with the instructions and the
            reflections embedded (written to ``out`` as ``input.ins`` and ``input.hkl``, with an
            embedded solvent mask as ``input.fab``).
        hkl: SHELX ``.hkl`` reflection file; ``None`` for a CIF, or for ``NAME.hkl`` beside a
            ``NAME.ins``.
        out: Run directory to write into (created if missing).
        spec: The run (``resolve("refine kinematical", given)``).
        argv: Command-line arguments to record in the result.
        digests: SHA-256 of the input files by path, to record in the result.

    Returns:
        The summary, as also written to out/result.json; ``None`` on the ranks other than the
        first of a distributed run.
    """
    from formfactory.model.model import load_density_model
    from formfactory.refine.refined import copy_includes

    ins, hkl = Path(ins), _reflection_file(ins, hkl)
    experiment, source = read_inputs(ins, hkl, spec)
    with Run(out, spec["device"], spec["distributed"], spec["deterministic"]) as run:
        copy_includes(source, run)
        spec = spec.with_values(device=run.device)
        inputs = load_inputs(run, ins, hkl, spec, experiment, source)
        _log_inputs(inputs)
        model = None
        if inputs.spec["ff"] == "ml":
            model = load_density_model(inputs.spec["model"], run.device)
        har = _HarRefinement(run, inputs, model)
        if har.rounds < (spec["har_iterations"] or 1):
            log.info(
                f"one HAR round of the {spec['har_iterations']} of --har-iterations: --ff "
                f"{spec['ff']} form factors do not change between rounds, so one round is "
                "converged"
            )
        until_converged = har.rounds > 1 and spec["convergence"] != "none"
        rounds = har_loop(
            har.rounds, har.refine, har.advance, har.converged if until_converged else None
        )
        measured = rounds[-1].criteria
        har_converged = None if measured is None else _converged(spec, measured)
        if measured is not None:
            log.info(
                f"HAR {'converged' if har_converged else 'not converged'} after {len(rounds)} "
                f"iterations: {_describe(spec, measured, rounds)}"
            )
        rounds[-1].engine.unshard(rounds[-1].form_factors)
        if not run.comm.is_root:
            run.comm.barrier()
            return None
        summary = _write_outputs(run, inputs, har, rounds, model, argv, digests, har_converged)
        run.comm.barrier()
        return summary


def max_shift(before: Structure, after: Structure) -> float:
    """Largest displacement (Å) of an atom between two models of the same structure.

    The pairing is that of ``atom_shifts``.

    Args:
        before: Structure before the shift.
        after: Structure after the shift.

    Returns:
        The largest displacement in Å, or 0.0 if no atom could be paired.
    """
    return max((shift for _, shift in atom_shifts(before, after)), default=0.0)
