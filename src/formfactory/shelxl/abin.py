"""The ``ABIN`` route: ``<name>.fab`` holds ``F_ML - F_IAM`` and ``<name>.ins`` reads it.

:func:`make_fab` evaluates ``Delta(h) = F_ML(h) - F_IAM(h)`` at the geometry of ``<name>.ins``,
writes it to ``<name>.fab`` and adds an ``ABIN`` card after ``UNIT``. Run after every SHELXL
refinement, it makes an outer loop. SHELXL adds the term to its structure factors as a fixed
quantity and differentiates only the spherical part, so the fixed point of the loop is close to
the least-squares solution of the ML model but not on it. A solvent mask
is given as ``<name>.mask.fab`` and added to the term; a ``<name>.fab`` that this module did not
write is refused. ``<name>.fab.json`` records each call.
"""

from __future__ import annotations

import hashlib
import json
import logging
import shutil
import time
from collections.abc import Mapping
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.core.device import Comm, init_distributed, make_deterministic, parse_device
from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.core.provenance import describe
from formfactory.core.settings import Settings, given_settings
from formfactory.core.textfile import replacing, write_text
from formfactory.formfactors.scattering.domain import (
    check_prediction,
    structure_warnings,
)
from formfactory.formfactors.scattering.iam import IT92, check_electron_sfac
from formfactory.shelxl.convergence import SinceLast, compare
from formfactory.shelxl.dispersion import with_computed_disp
from formfactory.shelxl.instructions import (
    EXTI_SWAT,
    NO_UNIT,
    check_plain_abin,
    damp_coordinates,
    with_abin,
    without_abin,
)
from formfactory.structure.cards import is_float, twin_laws
from formfactory.structure.experiment import load_source
from formfactory.structure.geometry import bonded_pairs
from formfactory.structure.scan import instruction_cards
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.source import Source
from formfactory.structure.structure import ATOMIC_NUMBERS, Structure
from formfactory.tables.fab import fab_lookup, fab_text, read_fab
from formfactory.tables.tsc import with_twin_components

if TYPE_CHECKING:
    from formfactory.model.model import DensityModel

log = logging.getLogger(__name__)

_LARGE = 300  # atoms above which the call announces that it will take a while

#: What an interrupted update or SHELXL run leaves, after ``interrupted`` (format with ``name``)
INTERRUPTED = "; {name}.ins is complete, and the same command starts again from it"


def _require_file(path: Path) -> None:
    """Check that ``path`` is a file.

    Args:
        path: An input of ``formfactory fab``.

    Raises:
        InputError: There is no such file; for a missing ``.ins`` beside a ``.res``, the message
            says to copy it.
    """
    if not path.is_file():
        res = path.with_suffix(".res")
        hint = (
            f"; to go on from the refined model, copy {res.name} to {path.name}"
            if path.suffix == ".ins" and res.is_file()
            else ""
        )
        raise InputError(f"{path.name} not found in {path.parent.resolve()}{hint}")


def check_instructions(structure: Structure) -> None:
    """Refuse instructions that an ``ABIN`` term cannot serve.

    Args:
        structure: The model of the instruction file.

    Raises:
        InputError: ``HKLF 5`` (twinned) data, ``HKLF`` with a transformation matrix other than
            the identity, neutron data (``NEUT``), or no ``UNIT``.
    """
    if structure.hklf[1:2] == ("5",):
        raise InputError(
            "this is HKLF 5 (twinned) data, which an ABIN term cannot refine; refine "
            "it with plain SHELXL (set the SHELXL path in ShelXle back to the real "
            "shelxl)"
        )
    if structure.hklf_reindexes:
        raise InputError(
            "HKLF with a transformation matrix reindexes the reflections, which an "
            "ABIN term does not follow; apply the matrix to the .hkl file, or "
            "refine with plain SHELXL"
        )
    keys = {card.key for card in structure.undecoded if not card.included}
    if "UNIT" not in keys:
        raise InputError(NO_UNIT)
    if "NEUT" in keys:
        raise InputError(
            "NEUT: the ML term is for X-ray and electron data; refine neutron data "
            "with plain SHELXL"
        )


def check_fab(settings: Settings, structure: Structure) -> None:
    """Refuse settings and a model that an ``ABIN`` term cannot serve together.

    The settings of the prediction are checked first
    (``formfactory.formfactors.scattering.domain.check_prediction``, whose ``InputError``
    propagates), then the model.

    Args:
        settings: The settings of the run.
        structure: The model of the instruction file.

    Raises:
        UnsupportedModel: The model has both ``SWAT`` and ``EXTI``.
    """
    check_prediction(settings, structure)
    if {"SWAT", "EXTI"} <= {card.key for card in structure.undecoded}:
        raise UnsupportedModel(EXTI_SWAT)


def _record(ins: Path) -> dict[str, Any]:
    """The record of the previous call, ``<name>.fab.json``; empty if there is none.

    Raises:
        InputError: The record is not valid JSON.
    """
    record = ins.with_suffix(".fab.json")
    if not record.is_file():
        return {}
    try:
        return json.loads(record.read_text())
    except ValueError:
        raise InputError(
            f"{record.name} is not valid JSON; delete it and {ins.with_suffix('.fab').name}"
        ) from None


def _user_mask(ins: Path, structure: Structure, record: dict[str, Any]) -> Path | None:
    """The solvent mask the ML term is added to: ``<name>.mask.fab``, if it exists.

    ``record`` is the record of the previous call (:func:`_record`).

    Raises:
        InputError: ``ABIN`` scales its ``.fab`` by free variables, or ``<name>.fab`` is not the
            file that the previous call wrote.
    """
    fab = ins.with_suffix(".fab")
    mask = ins.with_suffix(".mask.fab")
    check_plain_abin(structure)
    if fab.is_file() and record.get("sha256") != _digest(fab):
        raise InputError(
            f"{fab.name} was not written by formfactory (it does not match "
            f"{ins.with_suffix('.fab.json').name}); "
            + (
                "delete it"
                if mask.is_file()
                else f"if it is a solvent mask rename it to {mask.name}, otherwise delete it"
            )
        )
    return mask if mask.is_file() else None


def _digest(path: Path) -> str:
    """SHA-256 of the file's bytes."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True)
class _FabJob:
    """An input that can take an ``ABIN`` term, with its run and the part of the term known.

    ``text`` holds the instructions with the edits the term needs (``DISP``, damping), ``hkl``
    the indices the term is needed at (twin components included) and ``mask`` the solvent mask's
    contribution there. ``current`` is the text of ``<name>.ins`` before damping and ``record``
    the contents of the previous ``<name>.fab.json`` (empty on the first call).
    """

    ins: Path
    text: str
    structure: Structure
    hkl: np.ndarray
    settings: Settings
    checkpoint: str
    mask: np.ndarray
    current: Source
    record: dict[str, Any]


def _prepare_fab(ins: Path, settings: Settings, model: DensityModel | None) -> _FabJob:
    """Check that ``ins`` can take an ``ABIN`` term and gather what the term is computed from.

    Everything that can refuse the input is here, ``check_fab`` among it, before anything is
    written.

    Raises:
        InputError: The input cannot take an ``ABIN`` term, or a file is missing or not valid.
    """
    from formfactory.model.fetch import model_file

    hkl_file = ins.with_suffix(".hkl")
    _require_file(ins)
    experiment, current = load_source(ins)
    structure = experiment.structure
    text = current.text
    check_instructions(structure)
    _require_file(hkl_file)
    check_fab(settings, structure)
    settings = settings.at(structure.wavelength)
    checkpoint = model_file(settings.model) if model is None else model.checkpoint
    if checkpoint is None:
        raise InputError(
            "the density model given has no checkpoint file to record; load it "
            "with load_density_model"
        )

    if settings.radiation == "electron":
        check_electron_sfac(structure)
    else:
        disp_text = with_computed_disp(text)
        if disp_text != text:
            text = disp_text
            structure = parse_shelx(text, ins)
    unknown = [el for el in structure.sfac if ATOMIC_NUMBERS.get(el.upper()) not in IT92]
    if unknown:
        raise InputError(
            f"no scattering data for element {', '.join(unknown)} (SFAC of {ins.name})"
        )
    hkl = np.unique(experiment.require_data().hkl, axis=0)
    try:
        laws = twin_laws(structure)[0]
    except InputError as exc:
        raise InputError(f"{exc}; refine this file with plain SHELXL") from None
    # SHELXL looks up the term of every twin component
    hkl = np.unique(with_twin_components(hkl, laws), axis=0)
    record = _record(ins)
    mask_file = _user_mask(ins, structure, record)
    if settings.damping < 1 and record.get("ins"):
        text = damp_coordinates(text, parse_shelx(record["ins"], ins), settings.damping)
        structure = parse_shelx(text, ins)
    mask = np.zeros(len(hkl), dtype=complex)
    if mask_file is not None:
        try:
            mask += fab_lookup(structure, hkl, read_fab(mask_file))
        except (InputError, ValueError) as exc:
            raise InputError(f"{mask_file.name}: {exc}") from None
    return _FabJob(ins, text, structure, hkl, settings, checkpoint, mask, current, record)


def _write_fab_files(
    job: _FabJob,
    term: np.ndarray,
    *,
    abin: bool,
    made: dict[str, Any],
    warnings: list[str],
    spherical: int = 0,
    since_last: SinceLast | None = None,
) -> None:
    """Write ``<name>.fab``, the instructions (``ABIN`` card if ``abin``) and ``.fab.json``.

    The record holds what ``made`` the term (:func:`~formfactory.core.provenance.describe`), the
    ``warnings`` of the call, the number of ``spherical`` waters (without hydrogens, left out of
    the prediction) and, after the first call, ``since_last``.
    """
    text = with_abin(job.text) if abin else without_abin(job.text)
    record = job.ins.with_suffix(".fab.json")
    with (
        replacing(job.ins.with_suffix(".fab")) as fab,
        replacing(job.ins) as ins,
        replacing(record) as json_file,
    ):
        fab.write_text(fab_text(job.hkl, term))
        write_text(ins, text)
        entry = {
            **made,
            "warnings": warnings,
            "spherical_waters": spherical,
            "sha256": _digest(fab),
            "ins": text,
        }
        if since_last is not None:
            entry["since_last"] = asdict(since_last)
        json_file.write_text(json.dumps(entry, indent=1) + "\n")


def _previous_term(job: _FabJob) -> tuple[np.ndarray, np.ndarray] | None:
    """The ``.fab`` that the previous call wrote, if it is still the file on disk."""
    fab = job.ins.with_suffix(".fab")
    if not (fab.is_file() and job.record.get("sha256") == _digest(fab)):
        return None
    return read_fab(fab)


def make_fab(
    ins: str | Path, settings: Settings | None = None, *, model: DensityModel | None = None
) -> None:
    """Update a SHELXL model and write its aspherical correction.

    This edits ``NAME.ins`` in place. It adds ``ABIN`` and, where needed, ``DISP`` cards.
    With ``damping`` below 1, the coordinates move only partway from the previous
    positions towards the current ones.

    ``NAME.fab`` contains the correction for each reflection and twin component,
    including any solvent contribution from ``NAME.mask.fab``. Check ``NAME.fab.json``
    for the model, settings, warnings and changes since the last update. A structure
    where the density model is weak is reported with one warning line per issue.

    Invalid files, arguments or settings raise ``InputError``. Unsupported inputs
    include ``HKLF 5``, neutron data, missing ``UNIT`` or scattering data, free
    variables on ``ABIN`` and simultaneous ``SWAT`` and ``EXTI``.

    Args:
        ins: Path to ``NAME.ins``, alongside ``NAME.hkl``.
        settings: Pass ``Settings.resolve(ins)`` to include ``NAME.formfactory.yaml``
            as on the command line. The default, ``Settings.resolve()``, uses only
            machine settings and defaults.
        model: Preloaded density model. If omitted, load the configured model.
    """
    from formfactory.model.model import given_model

    if model is not None:
        model = given_model(model)
    _make_fab(_prepare_fab(Path(ins), given_settings(settings), model), model)


def run_fab(
    name: str,
    given: Mapping[str, Any] | None = None,
    *,
    abin: bool = True,
    distributed: bool = False,
) -> bool:
    """Write ``<name>.fab`` and the ``ABIN`` card of ``<name>.ins``: ``formfactory fab``.

    The structure settings are those of ``<name>.formfactory.yaml``. With ``distributed`` the ranks
    of a ``torchrun`` launch build the term together and rank 0 writes the files. The first call
    that writes the term keeps ``<name>.ins`` as it was in ``<name>.ins.orig``.

    Args:
        name: The file name stem: ``<name>.ins`` and ``<name>.hkl`` in the current directory.
        given: Settings from the flags of ``formfactory fab`` (``model``, ``device``,
            ``deterministic``), ``None`` where a flag was not given.
        abin: Add the ``ABIN`` card to ``<name>.ins``; ``False`` removes one it has.
        distributed: Build the term on the ranks of a ``torchrun`` launch.

    Returns:
        Whether the term and R1 have stopped changing since the previous call (``False`` on
        the first), the same on every rank.

    An input that ``make_fab`` refuses is an ``InputError`` here too, before any rank starts.
    """
    ins = Path(f"{name}.ins")
    job = _prepare_fab(ins, Settings.resolve(ins, **(given or {})), None)
    dist = None
    if distributed:
        dist, device = init_distributed(parse_device(job.settings.device))
        job = replace(job, settings=replace(job.settings, device=device))
    original = ins.with_name(f"{ins.name}.orig")
    if (dist is None or dist.is_root) and not job.record and not original.exists():
        shutil.copy2(ins, original)
    return _make_fab(job, None, abin=abin, dist=dist)


def _hfix_parents_without_hydrogens(structure: Structure, text: str) -> int:
    """The number of atoms named on ``HFIX`` cards that have no bonded hydrogen yet."""
    named = {
        token.upper()
        for card in instruction_cards(text)
        if card.key == "HFIX"
        for token in card.tokens[2:]
        if not is_float(token)
    }
    numbers = structure.numbers
    one_two = bonded_pairs(structure, np.arange(len(numbers)))[0]
    bearing = {
        int(j if numbers[i] == 1 else i) for i, j in one_two if 1 in (numbers[i], numbers[j])
    }
    parents = {
        i
        for i, a in enumerate(structure.atoms)
        if a.atomic_number != 1
        and named & {a.label.upper(), "_".join([a.label, *a.residue.split("_")[1:2]]).upper()}
    }
    return len(parents - bearing)


def _make_fab(
    job: _FabJob,
    model: DensityModel | None,
    *,
    abin: bool = True,
    dist: Comm | None = None,
) -> bool:
    """Compute the term of ``job`` and write ``<name>.fab``, its record and the instructions.

    ``model`` is used instead of loading the checkpoint of ``job``. With ``abin`` the instructions
    get the ``ABIN`` card, without it they lose one. Of the ranks in ``dist``, rank 0 writes the
    files and logs. Returns whether the term and R1 have stopped changing since the previous call
    (``False`` on the first), the same on every rank.
    """
    from formfactory.formfactors.scattering.ml import spherical_waters
    from formfactory.model.model import load_density_model
    from formfactory.tables.fab import aspherical_term

    t0 = time.perf_counter()
    structure, settings = job.structure, job.settings
    if settings.deterministic:
        make_deterministic()
    term = job.mask
    warnings: list[str] = []
    spherical = 0
    root = dist is None or dist.is_root
    device = parse_device(settings.device)
    hfix = any(c.key == "HFIX" for c in instruction_cards(job.text))
    lacking = _hfix_parents_without_hydrogens(structure, job.text) if hfix else 0
    if hfix and not any(a.atomic_number == 1 for a in structure.atoms):
        status = (
            "HFIX: SHELXL adds the hydrogens in this run, which is spherical; the "
            "aspherical term starts with the next one"
        )
    elif lacking:
        status = (
            f"HFIX: SHELXL adds the hydrogens of {lacking} atoms in this run, which is "
            "spherical; the aspherical term starts with the next one"
        )
    else:
        if root and len(structure.atoms) > _LARGE:
            log.info(
                f"{len(structure.atoms)} atoms: the aspherical term takes minutes on "
                f"device {device} and a few GB of memory"
            )
        warnings = structure_warnings(structure, settings)
        if root:
            for warning in warnings:
                log.warning(warning)
        if model is None:
            model = load_density_model(job.checkpoint, device)
        logged = len(model.warnings)
        ml = aspherical_term(structure, job.hkl, model, settings=settings, dist=dist)
        if root:
            term = term + ml
        warnings += model.warnings[logged:]
        spherical = spherical_waters(structure, settings)
        values = settings.record()
        chosen = ", ".join(
            f"{k}={values[k]} ({source})"
            for k, source in values["sources"].items()
            if source != "default" and k not in ("model", "device")
        )
        status = (
            f"aspherical term for {len(structure.atoms)} atoms, {len(job.hkl)} reflections "
            f"({settings.radiation}, {Path(job.checkpoint).name}) in "
            f"{time.perf_counter() - t0:.1f} s" + (f"; {chosen}" if chosen else "")
        )
    since_last = None
    if root:
        log.info(status)
        made = describe(job.checkpoint, settings)
        if job.record.get("ins"):
            previous = _previous_term(job)
            since_last = compare(
                Source(job.record["ins"], str(job.ins)),
                job.current,
                term=None if previous is None else (*previous, job.hkl, term),
                mask=job.mask,
                runs=(job.record, made),
            )
            log.info(since_last.line())
        _write_fab_files(
            job,
            term,
            abin=abin,
            made=made,
            warnings=warnings,
            spherical=spherical,
            since_last=since_last,
        )
    converged = since_last is not None and since_last.converged
    if dist is not None and dist.world > 1:
        import torch

        flag = torch.tensor([float(converged)], device=device)
        dist.reduce(flag)
        converged = bool(flag.item())
    return converged
