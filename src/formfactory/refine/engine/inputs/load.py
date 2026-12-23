"""The model, the reflections and the free set of a ``formfactory refine kinematical`` run.

:func:`read_inputs` reads the model and the reflections and refuses a run that cannot be done;
:func:`load_inputs` makes them what the engine takes: an Olex2 CIF unpacked into the run
directory, SHELXL's ``DISP`` values for an X-ray model without them, the merged reflections and
the free set (:func:`free_flags`).
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import FormfactoryError, InputError, UnsupportedModel
from formfactory.core.settings import radiation_at
from formfactory.core.textfile import write_text
from formfactory.refine.compatibility import check
from formfactory.refine.engine.refinement.parameters import check_dispersion, missing_dispersion
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.shelxl.merge import shelxl_merge
from formfactory.structure.experiment import load_source
from formfactory.structure.reflections import merge_reflections
from formfactory.structure.shelx import rescale_for_hkl, write_hkl

if TYPE_CHECKING:
    from formfactory.refine.options import EngineSpec
    from formfactory.refine.run import Run
    from formfactory.structure.experiment import Experiment
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.source import Source
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)


@dataclass
class Inputs:
    """The model, the reflections and the options a refinement starts from.

    Attributes:
        name: The stem of the file given, which names the data blocks of the outputs.
        ins: The instruction file read: the one with ``DISP``, if SHELXL's defaults were added,
            or ``input.ins`` of a CIF.
        hkl: The reflection file read.
        structure: The model.
        source: The text of ``ins``.
        raw: The reflections as read, unmerged.
        data: The merged reflections without the rejected ones.
        free: The held-out reflections of ``data``, ``None`` without a free set.
        problem: The model with what its instructions add to it.
        spec: The run, with the values the inputs decide (radiation, solvent, ``--fab`` of a
            CIF's mask, ``--disorder-steps`` of a twin).
        seconds: The time reading took, seconds.
    """

    name: str
    ins: Path
    hkl: Path
    structure: Structure
    source: Source
    raw: Reflections
    data: Reflections
    free: np.ndarray | None
    problem: RefinementProblem
    spec: EngineSpec
    seconds: float


def read_inputs(ins: Path, hkl: Path | None, spec: EngineSpec) -> tuple[Experiment, Source]:
    """Read the model and the reflections of a refinement and refuse what the run cannot do.

    A refused run raises the ``InputError`` of :func:`~formfactory.refine.compatibility.check`.

    Args:
        ins: SHELX ``.ins``/``.res`` file, or an Olex2 CIF.
        hkl: SHELX ``.hkl`` file; ``None`` for a CIF.
        spec: The run.

    Returns:
        The model with its reflections, and the text of the model.
    """
    experiment, source = load_source(ins, hkl)
    check(spec, experiment.structure, mask=experiment.mask is not None)
    if spec["fab"] is not None and spec["ff"] in ("ml", "table"):
        log.warning(
            f"--fab {spec['fab']} is taken to be a solvent mask: a .fab with formfactory's "
            f"ML term would add the aspherical term a second time to --ff {spec['ff']}"
        )
    return experiment, source


def _shelx_files(
    run: Run,
    ins: Path,
    hkl: Path | None,
    experiment: Experiment,
    source: Source,
    spec: EngineSpec,
) -> tuple[Path, Path, EngineSpec]:
    """The instruction and reflection files of a run as SHELXL reads them, and the run.

    Those given, or for an Olex2 CIF its instructions, reflections and solvent mask written into
    the run directory as ``input.ins``, ``input.hkl`` and ``input.fab``; the mask becomes
    ``--fab`` unless one is given.
    """
    if hkl is not None and ins.suffix.lower() != ".cif":
        return ins, hkl, spec
    ins, hkl = run.dir / "input.ins", run.dir / "input.hkl"
    raw = experiment.require_data()
    mask = None if spec["fab"] else experiment.mask
    if run.comm.is_root:
        write_text(ins, source.text)
        write_hkl(hkl, raw.hkl, *rescale_for_hkl(raw.fo2, raw.sigma))
        if mask is not None:
            (run.dir / "input.fab").write_text(mask)
    run.comm.barrier()
    if mask is not None:
        spec = spec.with_values(fab=str(run.dir / "input.fab"))
    return ins, hkl, spec


def _with_default_disp(
    run: Run,
    structure: Structure,
    source: Source,
    hkl: Path,
    radiation: str,
) -> tuple[Path | None, Structure, Source]:
    """The model with SHELXL's ``DISP`` values for the elements of an X-ray model that has none.

    The model is written to ``input.ins`` of the run directory; returns that file (``None`` when
    nothing was missing), the model and its text.

    Raises:
        UnsupportedModel: SHELXL gives no values for the missing elements.
    """
    from formfactory.shelxl.dispersion import shelxl_disp

    missing = missing_dispersion(structure, radiation)
    if not missing:
        return None, structure, source
    try:
        cards = [
            c
            for c in shelxl_disp(source.resolved, hkl)
            if c.split()[1].lstrip("$").upper() in missing
        ]
    except FormfactoryError as err:
        raise UnsupportedModel(
            f"X-ray model without DISP for {' '.join(missing)}, and "
            f"no SHELXL default values to take: {err}"
        ) from err
    ins = run.dir / "input.ins"
    source = source.with_disp(cards)
    run.write(ins.name, source.resolved)
    run.comm.barrier()
    structure = replace(
        structure, disp_cards=(*structure.disp_cards, *(tuple(c.split()) for c in cards))
    )
    log.info(
        f"DISP for {' '.join(missing)}: SHELXL's default values, or computed where it "
        f"has none for the wavelength; model written to {ins.name}"
    )
    return ins, structure, source


def load_inputs(
    run: Run,
    ins: Path,
    hkl: Path | None,
    spec: EngineSpec,
    experiment: Experiment,
    source: Source,
) -> Inputs:
    """Make the model and the reflections of a refinement what the engine takes.

    An Olex2 CIF is unpacked into the run directory; an X-ray model without ``DISP`` gets SHELXL's
    default values; the model is refused if the engine cannot refine it; the reflections are
    merged and the held-out ones chosen (:func:`free_flags`). A twinned model with disorder is
    refined without the disorder steps. An X-ray model without ``DISP`` cards for which SHELXL
    gives no values raises ``UnsupportedModel``.

    Args:
        run: The run, whose directory takes the files of a CIF and a model with ``DISP`` added.
        ins: The file :func:`read_inputs` read.
        hkl: The reflection file it read; ``None`` for a CIF.
        spec: The run.
        experiment: The model and reflections :func:`read_inputs` returned.
        source: The text of the model.

    Returns:
        The inputs.
    """
    name, structure, raw = ins.stem, experiment.structure, experiment.require_data()
    ins, hkl, spec = _shelx_files(run, ins, hkl, experiment, source, spec)
    spec = spec.with_values(radiation=radiation_at(spec["radiation"], structure.wavelength))
    with_disp, structure, source = _with_default_disp(
        run, structure, source, hkl, spec["radiation"]
    )
    ins = with_disp or ins
    problem = RefinementProblem.of(
        structure,
        swat={"auto": None, "swat": True, "none": False}[spec["solvent"]],
        refine_h_positions=False if spec["free_h"] == "none" else spec["free_h"],
    )
    spec = spec.with_values(solvent="swat" if problem.swat else "none")
    if structure.twin and spec["disorder_steps"] > 0 and structure.parts.any():
        say = log.warning if spec.origins.get("disorder_steps") == "flag" else log.info
        say(
            f"--disorder-steps {spec['disorder_steps']} skipped: the normal matrix of a disorder "
            "step has no twin term, so the twinned model is refined as with --disorder-steps 0"
        )
        spec = spec.with_values(disorder_steps=0)
    check_dispersion(structure, spec["radiation"])
    if spec["merge"] == "shelxl":
        data = problem.select(shelxl_merge(ins, hkl, problem.merge_group))
    else:
        data = problem.select(merge_reflections(raw.hkl, raw.fo2, raw.sigma, problem.merge_group))
    reference = None if raw.batch is None else raw.hkl[raw.batch == -1]
    free = free_flags(structure, data, spec, reference)
    return Inputs(name, ins, hkl, structure, source, raw, data, free, problem, spec, run.seconds)


def free_flags(
    structure: Structure,
    data: Reflections,
    spec: EngineSpec,
    reference: np.ndarray | None = None,
) -> np.ndarray | None:
    """The held-out reflections of a refinement, for R_free.

    The free set is a deposited one (``--free-file``), the reference set of the ``.hkl`` or a
    random fraction (``--free-fraction``), whose flag of a reflection is drawn from the seed and
    the reflection's Laue orbit alone, so that symmetry and Friedel mates share it.

    Args:
        structure: The model, whose Laue group pairs the reflections.
        data: The merged reflections.
        spec: The run.
        reference: The indices of the observations with batch number -1; they are the free set
            unless ``--free-file`` is given.

    Returns:
        One flag per reflection of ``data``, ``True`` for a held-out one; ``None`` without a
        free set.

    Raises:
        InputError: The ``--free-file`` has no ``hkl.npy`` beside it, a number of flags other
            than of indices or symmetry-equivalent indices with different flags; or the free
            set, from whichever source, holds none or all of the reflections of ``data``.
    """

    def keys(h: np.ndarray) -> list[int]:  # the Laue orbit of each hkl, so merged ones find theirs
        return structure.operations.laue.orbit_key(h).tolist()

    if spec["free_file"] is not None:
        free_file = Path(spec["free_file"])
        hkl_file = free_file.with_name("hkl.npy")
        if not hkl_file.is_file():
            raise InputError(f"{free_file.name}: needs hkl.npy, its indices, beside it")
        src, given = np.load(hkl_file), np.load(free_file)
        if len(src) != len(given):
            raise InputError(
                f"{free_file.name}: {len(given)} flags but {len(src)} indices in {hkl_file.name}"
            )
        if reference is not None and len(reference):
            log.info("--free-file given: the batch -1 reflections of the .hkl are not the free set")
        orbit, flag = np.array(keys(src)), given.astype(bool)
        mixed = np.isin(orbit, orbit[flag]) & np.isin(orbit, orbit[~flag])
        if mixed.any():
            order = np.flatnonzero(mixed)[np.argsort(orbit[mixed], kind="stable")]
            rows = [
                f"{h} {k} {l_} {'free' if flag[i] else 'work'}"
                for i, (h, k, l_) in zip(order[:6], src[order[:6]].tolist(), strict=True)
            ]
            more = f" and {len(order) - 6} more" if len(order) > 6 else ""
            raise InputError(
                f"{free_file.name}: symmetry-equivalent reflections are flagged both free and "
                f"work ({', '.join(rows)}{more}); give all reflections of a Laue orbit one flag"
            )
        flags = dict(zip(orbit.tolist(), flag.tolist(), strict=True))
        free = np.array([flags.get(k, False) for k in keys(data.hkl)])
        source, label = free_file.name, "free set (deposited)"
    elif reference is not None and len(reference):
        free = np.isin(keys(data.hkl), keys(reference))
        source, label = "the batch -1 reflections of the .hkl", "free set (batch -1 of the .hkl)"
    elif spec["free_fraction"] > 0:
        key = keys(data.hkl)  # h and its Friedel mate share the flag
        draw = {k: np.random.default_rng([spec["free_seed"], k]).random() for k in set(key)}
        free = np.array([draw[k] < spec["free_fraction"] for k in key])
        source, label = f"--free-fraction {spec['free_fraction']}", "free set"
    else:
        return None
    if not free.any():
        raise InputError(f"{source}: none of the {len(free)} reflections is in the test set")
    if free.all():
        raise InputError(
            f"{source}: all of the {len(free)} reflections are in the test set, "
            "none is left to refine against"
        )
    log.info(f"{label}: {int(free.sum())} of {len(free)} reflections")
    return free
