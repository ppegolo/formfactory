"""Run SHELXL with updated ML form factors and save the results of each round.

From the repository root, try the bundled L-alanine data::

    python examples/shelxl_loop.py docs/tutorials_data/alanine/ALA.res alanine-run

Use the matching formfactory checkout and configure the SHELXL executable first.
The script uses internal modules and lets you control cycles, blocks, free hydrogens,
weights and the final uncertainty calculation.

Each round writes ``s.fab``, adds ``ABIN`` to ``s.ins`` and runs SHELXL. The next round starts
from the resulting ``.res``. Choose ``--weights refit`` to adopt the suggested ``WGHT`` or
``--weights keep`` to retain the input weights. The loop stops when the term and R1 stabilise
(``--convergence term``), the largest shift falls below ``--tol`` (``--convergence shift``),
or it reaches ``--har-iterations``. Use ``--ff iam`` for a single spherical refinement.

Check ``result.json`` for the final fit and ``history.json`` for R1, wR2 and the largest shift
per round. The directory also contains ``refined.res/.lst/.fcf/.cif``, intermediate
``s_cycle<k>.res/.lst`` files, SHELXL inputs, outputs and logs. A repeat run with the
same inputs and settings reuses the saved result unless you pass ``--force``.

SHELXL differentiates only the spherical part of ``F_c``, so the solution can differ slightly
from HAR. A final round (``L.S. 1``, ``ACTA``, ``BOND $H``, blocked full matrix for proteins)
estimates standard uncertainties. When the ``L.S.`` or ``CGLS`` card ends in ``-1``, SHELXL
holds the reflections of batch ``-1`` out and omits the correction on them. For ``R1_free``
the script runs SHELXL again with zero cycles and applies the correction to every reflection.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import logging
import re
import shutil
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

from formfactory.core.errors import FormfactoryError, InputError, UnsupportedModel, to_stream
from formfactory.core.provenance import code_change, model_change, model_record
from formfactory.core.settings import Settings
from formfactory.core.textfile import read_text, write_text
from formfactory.formfactors.scattering.iam import IT92, check_electron_sfac
from formfactory.model.fetch import model_file
from formfactory.model.model import load_density_model
from formfactory.refine.engine.outputs.report import npd_hydrogens, xh_distances
from formfactory.refine.run import Run, RunSummary, earlier_outputs
from formfactory.shelxl.abin import check_instructions, make_fab
from formfactory.shelxl.convergence import R1_TOLERANCE, atom_shifts, r1_from_instructions
from formfactory.shelxl.dispersion import with_computed_disp
from formfactory.shelxl.instructions import check_plain_abin, with_abin, without_abin
from formfactory.shelxl.program import (
    read_fcf_list,
    run_shelxl,
    shelxl_errors,
)
from formfactory.shelxl.reference import holds_out_reference_set
from formfactory.structure.cards import is_float, is_int, twin_laws
from formfactory.structure.experiment import default_hkl, load_source
from formfactory.structure.scan import Card, instruction_cards, lines, rewrite
from formfactory.structure.shelx import (
    hkl_scale,
    parse_shelx,
    read_hkl,
    read_shelx,
    rescale_for_hkl,
    write_hkl,
)
from formfactory.structure.source import Source, read_source
from formfactory.structure.structure import ATOMIC_NUMBERS, Structure
from formfactory.tables.fab import fab_lookup, read_fab, write_fab
from formfactory.tables.tsc import with_twin_components

# a child of the package's logger, so that its lines and the package's are printed alike
log = logging.getLogger("formfactory").getChild("shelxl_loop")

NAME = "s"  # project name of the files SHELXL reads and writes in the run directory
PROTEIN_ATOMS = 500  # atoms above which the esd round is blocked, as for CGLS
PROTEIN_MAX_ATOMS = 6000  # SHELXL -b of a protein-sized run without --max-atoms
R1_PLATEAU_ROUNDS = 3  # rounds at the end of a capped loop over which r1_plateaued looks at R1
SETTINGS = (
    "model",
    "device",
    "radiation",
    "partition",
    "unit",
    "charge",
    "multiplicity",
    "fragment",
    "damping",
    "deterministic",
)


def parser() -> argparse.ArgumentParser:
    """The command line of the script, with its defaults."""
    p = argparse.ArgumentParser(
        prog="python examples/shelxl_loop.py", description=__doc__.split("\n")[0]
    )
    p.add_argument(
        "ins",
        type=Path,
        help="SHELX .ins/.res, or an Olex2 CIF (embedded instructions and reflections)",
    )
    p.add_argument(
        "hkl", nargs="?", type=Path, help="SHELX .hkl (HKLF 4) (default: NAME.hkl beside NAME.ins)"
    )
    p.add_argument("out", type=Path, help="run directory")
    p.add_argument("--json", action="store_true", help="print the result summary as JSON")
    p.add_argument("--force", action="store_true", help="refine again over an existing result.json")
    p.add_argument(
        "--ff",
        choices=("ml", "iam"),
        default="ml",
        help="ML form factors through ABIN, or spherical atoms alone (one SHELXL run)",
    )
    p.add_argument(
        "--free-h",
        choices=("none", "ordered", "all"),
        default="none",
        help="free the riding hydrogens (all), or those of PART 0 atoms with a PART 0 "
        "pivot (ordered)",
    )
    p.add_argument(
        "--har-iterations",
        type=at_least("har_iterations", int, 1),
        default=10,
        help="most rounds of form-factor update and SHELXL",
    )
    p.add_argument(
        "--ls-cycles",
        type=at_least("ls_cycles", int, 0),
        help="SHELXL least-squares cycles per round (default: the file's L.S. or CGLS)",
    )
    p.add_argument(
        "--weights",
        choices=("refit", "keep"),
        default="refit",
        help="WGHT of the next round: the one SHELXL recommends, or the input's throughout",
    )
    p.add_argument(
        "--convergence",
        choices=("term", "shift", "none"),
        default="term",
        help="stop when the ABIN term and R1 stop changing, when the shift falls below "
        "--tol, or never",
    )
    p.add_argument(
        "--tol",
        type=at_least("tol", float, 0, strict=True),
        default=1e-3,
        help="with --convergence shift, the largest coordinate shift that ends the loop, Å",
    )
    p.add_argument(
        "--refinement",
        choices=("L.S.", "CGLS"),
        help="full matrix or conjugate gradient (default: the file's own)",
    )
    p.add_argument(
        "--bloc-atoms",
        type=at_least("bloc_atoms", int, 1),
        default=200,
        help="atoms per BLOC block of the esd round of a protein",
    )
    p.add_argument(
        "--max-atoms",
        type=at_least("max_atoms", int, 0, strict=True),
        help=f"SHELXL's -b (default {PROTEIN_MAX_ATOMS} for a protein, SHELXL's own otherwise)",
    )
    p.add_argument("--model", help="density model: a name (pet-rho-omol-l) or a checkpoint file")
    p.add_argument("--device", help="cpu, cuda, cuda:N or auto")
    p.add_argument("--radiation", choices=("auto", "xray", "electron"))
    p.add_argument("--partition", choices=("hirshfeld", "ri"))
    p.add_argument("--unit", choices=("cell", "molecule"))
    p.add_argument("--charge", type=int)
    p.add_argument("--multiplicity", type=int)
    p.add_argument("--fragment", action="append", metavar="ATOMS:CHARGE:MULTIPLICITY")
    p.add_argument(
        "--damping", type=float, help="fraction of the move kept between form-factor updates"
    )
    p.add_argument(
        "--deterministic",
        action="store_true",
        default=None,
        help="deterministic arithmetic, and SHELXL on one thread",
    )
    return p


def at_least(name: str, kind: type, minimum: float, strict: bool = False) -> Any:
    """An argparse type that refuses a value below ``minimum`` (or equal to it, if ``strict``)."""

    def convert(text: str) -> Any:
        try:
            value = kind(text)
        except ValueError:
            raise argparse.ArgumentTypeError(
                f"{name}={text}: not {'an integer' if kind is int else 'a number'}"
            ) from None
        if value < minimum or (strict and value == minimum):
            raise argparse.ArgumentTypeError(
                f"{name}={text}: "
                + (
                    "must be positive"
                    if strict
                    else "must not be negative"
                    if minimum == 0
                    else f"must be at least {minimum}"
                )
            )
        return value

    return convert


def main(argv: list[str] | None = None) -> None:
    """Refine, or reuse the result in the run directory, and print the summary."""
    argv = list(sys.argv[1:] if argv is None else argv)
    args = parser().parse_args(argv)
    try:
        with to_stream(sys.stderr if args.json else sys.stdout):
            refine_or_reuse(args, argv)
    except FormfactoryError as err:
        raise SystemExit(f"shelxl_loop: {err}") from err


# ------------------------------------------------------------ the command: inputs, reuse, summary


def refine_or_reuse(args: argparse.Namespace, argv: list[str]) -> None:
    """Read the input, then refine into ``args.out`` or reuse the ``result.json`` already there."""
    args.hkl = default_hkl(args.ins, args.hkl)
    if any(
        f.resolve().is_relative_to(args.out.resolve())
        for f in (args.ins, args.hkl)
        if f is not None
    ):
        raise InputError(
            f"{args.out} holds the input files, and a run directory is emptied "
            "first; choose another"
        )
    experiment, source = load_source(args.ins, args.hkl)
    cif = args.ins.suffix.lower() == ".cif"
    extra_files = include_files(args.ins, source)
    data = experiment.require_data()
    mask, args.mask_file = experiment.mask, None
    if not cif:
        args.mask_file = user_mask(args.ins, experiment.structure)
        mask = None if args.mask_file is None else read_text(args.mask_file)

    result = args.out / "result.json"
    if result.exists() and not args.force:
        stored = RunSummary.read(result)
        changed = changed_since(args, argv, stored, run_settings(args, experiment.structure))
        if changed:
            raise InputError(
                f"{result} was made with a different command; it differs in: "
                f"{', '.join(changed)}; --force refines again and overwrites it"
            )
        summary = stored
        print(
            f"{result} exists with the same arguments, input files, density model, device and "
            "formfactory version (use --force to refine again)",
            file=sys.stderr,
        )
    else:
        settings = run_settings(args, experiment.structure)
        model = None if args.ff == "iam" else load_density_model(settings.model, settings.device)
        summary = refine(
            args,
            settings,
            source.text,
            data.hkl,
            data.fo2,
            data.sigma,
            model=model,
            argv=argv,
            inputs=digests(args),
            extra_files=extra_files,
            batch=data.batch,
            mask=mask,
        )
        print(
            f"done: R1 = {summary.R1}  wR2 = {summary.wR2}  "
            + ("" if summary.R1_free is None else f"R_free = {summary.R1_free:.4f}  ")
            + f"GooF = {summary.goof}  after {summary.details['cycles']} cycle(s); "
            + ("" if summary.details["esd_cycle_completed"] else "no standard uncertainties; ")
            + f"result in {args.out}/result.json"
        )
    if args.json:
        print(
            json.dumps(
                {
                    "run": str(args.out),
                    **summary.brief("cycles", "converged", "esd_cycle_completed"),
                }
            )
        )


def run_settings(args: argparse.Namespace, structure: Structure) -> Settings:
    """The machine and science settings of the run, as ``formfactory fab`` resolves them.

    A flag first, then ``NAME.formfactory.yaml`` beside the input for a science setting, the
    environment (``FORMFACTORY_<KEY>``) and the formfactory settings file for a machine setting,
    then the default.
    """
    return Settings.resolve(
        args.ins,
        wavelength=structure.wavelength,
        **{name: getattr(args, name) for name in SETTINGS},
    )


def check_run(args: argparse.Namespace, settings: Settings, structure: Structure) -> None:
    """Refuse the combinations of settings and instructions that the loop does not run."""
    if args.free_h != "none" and not any(a.atomic_number == 1 for a in structure.atoms):
        raise InputError(
            "--free-h needs hydrogen atoms in the instructions; with HFIX cards "
            "SHELXL adds them in its first run, so start from that run's .res"
        )
    if args.ff == "ml" and settings.fragment and settings.unit == "molecule":
        raise InputError("fragment needs unit=cell")
    if args.ff == "ml" and settings.unit == "molecule" and structure.parts.any():
        raise InputError("unit=molecule does not handle disorder (PART); use unit=cell")
    undecoded = {card.key for card in structure.undecoded}
    if {"SWAT", "EXTI"} <= undecoded:
        raise UnsupportedModel("EXTI and SWAT may not be used together")


def user_mask(ins: Path, structure: Structure) -> Path | None:
    """The solvent mask ``NAME.mask.fab`` beside ``ins``, if there is one.

    Raises:
        InputError: ``ABIN`` scales its ``.fab`` by free variables, or a ``NAME.fab`` lies beside
            ``ins`` that ``formfactory fab`` did not write (its ``NAME.fab.json`` does not match).
    """
    fab, record, mask = (
        ins.with_suffix(".fab"),
        ins.with_suffix(".fab.json"),
        ins.with_suffix(".mask.fab"),
    )
    check_plain_abin(structure)
    if fab.is_file() and not (
        record.is_file()
        and json.loads(record.read_text()).get("sha256")
        == hashlib.sha256(fab.read_bytes()).hexdigest()
    ):
        raise InputError(
            f"{fab.name} was not written by formfactory (it does not match "
            f"{record.name}); "
            + (
                "delete it"
                if mask.is_file()
                else f"if it is a solvent mask rename it to {mask.name}, otherwise delete it"
            )
        )
    return mask if mask.is_file() else None


def input_files(args: argparse.Namespace) -> list[Path]:
    """The input files.

    The structure, its settings file, the ``.hkl``, the mask and the included files.
    """
    named = [
        args.ins,
        args.ins.with_suffix(".formfactory.yaml"),
        args.ins.with_suffix(".formfactory.yml"),
        args.hkl,
        args.mask_file,
    ]
    included = (
        []
        if args.ins.suffix.lower() == ".cif"
        else include_files(args.ins, read_source(args.ins)).values()
    )
    return [Path(p) for p in named if p] + list(included)


def include_files(ins: Path, source: Source) -> dict[Path, Path]:
    """Map each literal SHELXL include path to the file formfactory read.

    SHELXL may open only the literal name in ``+a``, even when formfactory found ``a.rests``.
    """
    files = {}
    for name, file in source.include_references:
        if ins.suffix.lower() == ".cif":
            raise InputError("save the embedded instructions as an .ins before using includes")
        if file is None:
            raise InputError(f"{ins} includes {name}, which is missing")
        files[Path(name)] = ins.parent / file
    return files


def copy_includes(
    work: Path, directory: Path, files: dict[Path, Path], copies: dict[str, str]
) -> None:
    """Copy literal include paths and record only the files we create."""
    for name, source in files.items():
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(source, target)
            copies[target.relative_to(work).as_posix()] = hashlib.sha256(
                target.read_bytes()
            ).hexdigest()
        elif target.read_bytes() != source.read_bytes():
            raise InputError(f"{target} conflicts with +{name}; choose another run directory")


def digests(args: argparse.Namespace) -> dict[str, str]:
    """The SHA-256 of the input files that exist, by the path given."""
    return {
        str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in input_files(args) if p.is_file()
    }


def changed_since(
    args: argparse.Namespace, argv: list[str], stored: RunSummary, settings: Settings
) -> list[str]:
    """What differs between this command and the one that wrote ``stored``.

    The arguments (but ``--force`` and ``--json``), the content of the input files, the density
    model (``--ff ml``), the device (``auto`` counted as the device it stands for here) and the
    formfactory code (version, commit and uncommitted changes to its source).
    """
    if stored.argv is None or stored.inputs is None:
        return ["the result records no command line or input digests"]
    before, now = (
        [a for a in given if a not in ("--force", "--json")] for given in (stored.argv, argv)
    )
    changed = [f"{a} (new)" for a in sorted(set(now) - set(before))]
    changed += [f"{a} (no longer given)" for a in sorted(set(before) - set(now))]
    if not changed and before != now:
        changed.append("the order of the arguments")
    files = digests(args)
    changed += [
        f"{p} (content)"
        for p in sorted(set(files) | set(stored.inputs))
        if files.get(p) != stored.inputs.get(p)
    ]
    device, was_device = (
        auto_device() if d == "auto" else d
        for d in (settings.device, stored.options.get("settings", {}).get("device"))
    )
    if was_device is not None and was_device != device:
        changed.append(f"the device (was {was_device})")
    if args.ff == "ml":
        model = model_record(model_file(settings.model, download=False))
        if change := model_change(stored.provenance.get("model", {}), model):
            changed.append(f"the density model {settings.model} ({change})")
    if change := code_change(stored.provenance.get("formfactory", {})):
        changed.append(change)
    return changed


def auto_device() -> str:
    """The device ``auto`` stands for: ``cuda`` with a GPU, else ``cpu``."""
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"


# ---------------------------------------------------------------- the refinement


@dataclass
class CycleResult:
    """One round's statistics, as ``history.json`` lists them."""

    cycle: int
    R1: float | None
    wR2: float | None
    max_shift_A: float
    t_predict_s: float
    t_refine_s: float
    npd_h: list[str] = field(default_factory=list)
    xh: dict[str, float] = field(default_factory=dict)
    term_change: float | None = None


def save_history(work: Path, cycles: list[CycleResult]) -> None:
    """Write the rounds so far to ``work/history.json``."""
    (work / "history.json").write_text(json.dumps([asdict(c) for c in cycles], indent=1))


def refine(
    args: argparse.Namespace,
    settings: Settings,
    instructions: str,
    hkl: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray,
    *,
    model: Any,
    argv: list[str],
    inputs: dict[str, str],
    extra_files: dict[Path, Path],
    batch: np.ndarray | None,
    mask: str | None,
) -> RunSummary:
    """The loop, the esd round, ``R1_free`` and ``result.json``.

    Args:
        args: The command line.
        settings: The settings (:func:`run_settings`).
        instructions: The starting ``.ins``/``.res`` text.
        hkl: Miller indices, ``(n, 3)``.
        intensity: ``F_o^2``, ``(n,)``.
        sigma: Its standard uncertainty, ``(n,)``.
        model: The density model, ``None`` for ``--ff iam``.
        argv: The command line, recorded.
        inputs: SHA-256 of the input files by path, recorded.
        extra_files: Files the instructions include, copied beside them.
        batch: Batch number of each reflection; ``-1`` marks the reference set.
        mask: The text of a solvent-mask ``.fab``, or ``None``.

    Returns:
        The summary, as written to ``result.json``.
    """
    structure = parse_shelx(instructions)
    check_run(args, settings, structure)
    resolved = settings.at(structure.wavelength)
    run = Run(args.out, resolved.device, False, resolved.deterministic)
    instructions = free_hydrogen_instructions(instructions, args.free_h)
    cgls = args.refinement == "CGLS" or (
        args.refinement is None
        and any(card.key == "CGLS" for card in instruction_cards(instructions))
    )
    protein = cgls or len(parse_shelx(instructions).atoms) > PROTEIN_ATOMS
    max_atoms = PROTEIN_MAX_ATOMS if args.max_atoms is None and protein else args.max_atoms

    work = args.out
    copies: dict[str, str] = {}
    cycles, converged, fo2_scale = refine_loop(
        args,
        resolved,
        instructions,
        hkl,
        intensity,
        sigma,
        work,
        model=model,
        max_atoms=max_atoms,
        extra_files=extra_files,
        copies=copies,
        batch=batch,
        mask=mask,
    )
    esd_cycle, esd_failure = esd_round(work, resolved, model, args, protein, announced=bool(cycles))
    recorded = json.loads((work / f"{NAME}.fab.json").read_text()) if model is not None else {}
    last = f"{NAME}_cycle{len(cycles) - 1}"
    refined = (
        {suffix: f"{NAME}.{suffix}" for suffix in ("res", "lst", "fcf", "cif")}
        if esd_failure is None
        else {"res": f"{last}.res", "lst": f"{last}.lst"}
    )
    for suffix, source in refined.items():
        if (work / source).exists():
            shutil.copy(work / source, work / f"refined.{suffix}")
    if esd_failure is not None:
        log.warning(
            f"no standard uncertainties: {esd_failure} (shelxl_{NAME}_su.log); "
            "the model and statistics are those of the last cycle of the loop"
        )
    lst = work / "refined.lst"
    stats = parse_lst(lst)
    r1_free = stats["R_free"]
    if batch is not None and (np.asarray(batch) == -1).any():
        if not holds_out_reference_set(read_text(lst.with_suffix(".res"))):
            log.warning(
                "no R_free: the reflections of batch -1 were refined on, as the L.S. or CGLS "
                "card does not end in -1"
            )
        elif model is not None or mask is not None:
            if esd_failure is None:
                r1_free = reference_set_r1(
                    work,
                    hkl,
                    batch,
                    PROTEIN_MAX_ATOMS
                    if args.max_atoms is None and esd_cycle["protein"]
                    else args.max_atoms,
                    extra_files,
                    copies,
                    stats["R1"],
                    resolved.deterministic,
                )
            else:
                r1_free = None
                log.warning(
                    "no R_free: the last SHELXL run, whose model it would belong to, refined "
                    "nothing"
                )
    options = {
        name: getattr(args, name)
        for name in (
            "ff",
            "free_h",
            "har_iterations",
            "ls_cycles",
            "weights",
            "convergence",
            "tol",
            "refinement",
            "bloc_atoms",
            "max_atoms",
        )
    }
    summary = RunSummary(
        ff=args.ff,
        radiation=resolved.radiation,
        R1=stats["R1"],
        R1_all=stats["R1_all"],
        wR2=stats["wR2"],
        goof=stats["GooF"],
        R1_free=r1_free,
        n_refl=stats["n_refl"],
        argv=argv,
        inputs=inputs,
        options={**options, "settings": settings.record()},
        seconds={"total": run.seconds},
        provenance=run.provenance(None if model is None else model.checkpoint, resolved),
        details={
            "include_copies": copies,
            "cycles": len(cycles),
            "refinement": args.refinement,
            "esd_cycle": esd_cycle,
            "esd_cycle_completed": esd_failure is None,
            "goof_restrained": stats["GooF_restrained"],
            "converged": converged,
            "fo2_scale": fo2_scale,
            "r1_plateau": (
                None if model is None or converged else r1_plateaued([c.R1 for c in cycles])
            ),
            "warnings": recorded.get("warnings", []),
            "spherical_waters": recorded.get("spherical_waters", 0),
            "history": [asdict(c) for c in cycles],
            "xh_esd": bond_esds(lst.read_text(errors="replace")),
        },
    )
    run.save(summary)
    return summary


def fresh_directory(work: Path, inputs: dict[Path, Path]) -> None:
    """``work``, with the files of a previous run in it removed.

    The files removed are those of project ``s``, the copies of ``inputs``, ``history.json``,
    ``result.json``, ``refined.*``, the SHELXL logs and their counterparts in ``reference_set``.

    Raises:
        InputError: ``work`` holds other files, or is the current directory, or holds ``inputs``.
    """
    if any(work.iterdir()) and not (work / "history.json").exists():
        raise InputError(
            f"{work} exists and is not a previous run directory; remove it or choose another"
        )
    if any(f.resolve().is_relative_to(work.resolve()) for f in [Path.cwd(), *inputs.values()]):
        raise InputError(
            f"{work} is the current directory or holds the input files, and a "
            "previous run's files in it are removed first; choose another"
        )
    written = [
        "history.json",
        "result.json",
        "refined.*",
        f"{NAME}.*",
        f"{NAME}_cycle*",
        "shelxl*.log",
    ]
    reference = work / "reference_set"
    if reference.is_symlink() or (reference.exists() and not reference.is_dir()):
        raise InputError(f"{reference} must be a directory, not a link or file")
    result = work / "result.json"
    previous = (
        RunSummary.read(result).details.get("include_copies", {})
        if inputs and result.is_file()
        else {}
    )
    replace = []
    for name, source in inputs.items():
        top = Path(name.parts[0])
        if top == Path("reference_set") or any(top.match(pattern) for pattern in written):
            raise InputError(f"include {name} conflicts with a run file")
        for directory in (work, reference):
            target = directory / name
            if target.is_symlink() or any((directory / p).is_symlink() for p in name.parents):
                raise InputError(f"cannot copy an include through a link: {target}")
            if not target.exists():
                continue
            if target.is_file():
                content = target.read_bytes()
                if (
                    previous.get(target.relative_to(work).as_posix())
                    == hashlib.sha256(content).hexdigest()
                ):
                    replace.append(target)
                    continue
                if content == source.read_bytes():
                    continue
            raise InputError(f"{target} conflicts with +{name}; choose another run directory")
    for target in replace:
        target.unlink()
    reference_files = [
        "shelxl.log",
        *(f"{NAME}.{ext}" for ext in ("ins", "hkl", "fab", "res", "lst", "fcf", "cif")),
    ]
    patterns = [*written, *(f"reference_set/{p}" for p in reference_files)]
    for p in earlier_outputs(work, patterns=patterns, marker="history.json"):
        p.unlink()
    if reference.is_dir() and not any(reference.iterdir()):
        reference.rmdir()


def refine_loop(
    args: argparse.Namespace,
    settings: Settings,
    instructions: str,
    hkl: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray,
    work: Path,
    *,
    model: Any,
    max_atoms: int | None,
    extra_files: dict[Path, Path],
    copies: dict[str, str],
    batch: np.ndarray | None,
    mask: str | None,
) -> tuple[list[CycleResult], bool, float]:
    """The rounds of form-factor update and SHELXL, written to ``work``.

    Instructions with a ``SWAT`` card and no ``REM R1`` line (not refined by SHELXL) get one
    spherical round first, outside the history: refined against a term at an unrefined geometry,
    ``SWAT``'s ``g`` and ``U`` can run to ``U = 0`` and lose the bulk solvent.

    Returns:
        The rounds, whether the loop met its criterion, and the factor ``F_o^2`` and ``sigma``
        were multiplied by to fit the ``.hkl`` format.
    """
    preflight(instructions, model)
    fresh_directory(work, extra_files)
    cycles: list[CycleResult] = []
    save_history(work, cycles)
    fo2_scale = hkl_scale(intensity, sigma)
    if fo2_scale != 1.0:
        log.info(
            f"F_o^2 and sigma multiplied by {fo2_scale:g} to fit the .hkl; the refined scale "
            "factor absorbs it"
        )
    write_hkl(work / f"{NAME}.hkl", hkl, *rescale_for_hkl(intensity, sigma), batch)
    copy_includes(work, work, extra_files, copies)
    if mask is not None:
        write_text(work / f"{NAME}.mask.fab", mask)
    text = set_refinement(instructions, args.refinement, args.ls_cycles)
    if model is None:
        text = without_abin(text)
    ins = work / f"{NAME}.ins"
    if settings.radiation == "electron":
        check_electron_sfac(parse_shelx(text))
    write_text(ins, text if settings.radiation == "electron" else with_computed_disp(text))
    if model is None and mask is not None:
        mask_alone_fab(ins)

    if (
        model is not None
        and r1_from_instructions(text) is None
        and any(card.key == "SWAT" for card in instruction_cards(text))
    ):
        write_text(ins, without_abin(read_text(ins)))
        spherical = shelxl_round(
            "the spherical round before the first term",
            ins,
            work / f"shelxl_{NAME}_spherical.log",
            max_atoms,
            settings.deterministic,
        )
        log.info(f"spherical round (SWAT, no refined model): R1 = {spherical['R1']}")
        res = read_text(work / f"{NAME}.res")
        write_text(ins, refitted_weights(res)[0] if args.weights == "refit" else res)

    converged = False
    for cycle in range(args.har_iterations if model is not None else 1):
        t0 = time.perf_counter()
        if model is not None:
            update_term(ins, settings, model, quiet=cycle > 0)
        t_predict = time.perf_counter() - t0 if model is not None else 0.0
        change, fixed = since_last_update(ins)
        structure = read_shelx(ins)
        t0 = time.perf_counter()
        stats = shelxl_round(
            f"cycle {cycle}", ins, work / f"shelxl_{NAME}.log", max_atoms, settings.deterministic
        )
        t_refine = time.perf_counter() - t0
        res = work / f"{NAME}.res"
        refined = read_shelx(res)
        shifts = atom_shifts(structure, refined)
        shift = max((moved for _, moved in shifts), default=0.0)
        left_out = len(structure.atoms) + len(refined.atoms) - 2 * len(shifts)
        cycles.append(
            CycleResult(
                cycle,
                stats["R1"],
                stats["wR2"],
                shift,
                t_predict,
                t_refine,
                npd_hydrogens(refined),
                xh_distances(refined),
                change,
            )
        )
        for suffix in ("res", "lst"):
            shutil.copy(work / f"{NAME}.{suffix}", work / f"{NAME}_cycle{cycle}.{suffix}")
        save_history(work, cycles)
        log.info(
            f"cycle {cycle}: R1 = {stats['R1']}  wR2 = {stats['wR2']}  shift = {shift:.4f} A  "
            f"predict {t_predict:.0f} s  refine {t_refine:.0f} s  NPD H: {cycles[-1].npd_h}"
        )
        write_text(
            ins,
            refitted_weights(read_text(res))[0]
            if model is not None and args.weights == "refit"
            else read_text(res),
        )
        if (
            fixed
            if args.convergence == "term"
            else (args.convergence == "shift" and shift < args.tol and not left_out)
        ):
            converged = True
            break
    if model is not None and not converged:
        plateau = r1_plateaued([c.R1 for c in cycles])
        log.info(
            (
                f"ran the {args.har_iterations} rounds of --convergence none; "
                if args.convergence == "none"
                else f"stopped at the cap of {args.har_iterations} rounds without meeting the "
                "criterion; "
            )
            + (
                "R1 has plateaued (changed by at most 0.0001 over the last 3 rounds)"
                if plateau
                else "R1 was still changing"
            )
        )
    return cycles, converged, fo2_scale


def r1_plateaued(r1: list[float | None]) -> bool:
    """Whether R1 has stopped changing over the last ``R1_PLATEAU_ROUNDS`` rounds.

    True when each of these rounds has an R1 (``None`` where SHELXL printed none) and their largest
    minus smallest is at most ``R1_TOLERANCE`` at the four decimals SHELXL prints.
    """
    last = [value for value in r1[-R1_PLATEAU_ROUNDS:] if value is not None]
    if len(last) < R1_PLATEAU_ROUNDS:
        return False
    return round(max(last) - min(last), 4) <= R1_TOLERANCE


def update_term(ins: Path, settings: Settings, model: Any, quiet: bool) -> None:
    """``make_fab`` on ``ins``.

    With ``quiet`` the warnings about where the density model is weak are not logged, and stay in
    ``NAME.fab.json``.
    """
    logger = logging.getLogger("formfactory.shelxl.abin")

    def unwarned(record: logging.LogRecord) -> bool:
        return record.levelno != logging.WARNING

    if quiet:
        logger.addFilter(unwarned)
    try:
        make_fab(ins, settings, model=model)
    finally:
        logger.removeFilter(unwarned)


def mask_alone_fab(ins: Path) -> None:
    """``NAME.fab`` with the solvent mask ``NAME.mask.fab`` alone, for spherical atoms.

    The ``ABIN`` card of ``ins`` and the record ``NAME.fab.json``, as ``make_fab``
    writes them for an ML term, are written with it.

    The mask is given at the indices of ``NAME.hkl`` and of their twin components, which SHELXL
    looks up.

    Raises:
        InputError: ``ins`` cannot take an ``ABIN`` term, an element has no scattering data, the
            ``TWIN`` card is not one the term can follow, or the mask misses an index.
    """
    text = read_text(ins)
    structure = parse_shelx(text, ins)
    check_instructions(structure)
    unknown = [el for el in structure.sfac if ATOMIC_NUMBERS.get(el.upper()) not in IT92]
    if unknown:
        raise InputError(
            f"no scattering data for element {', '.join(unknown)} (SFAC of {ins.name})"
        )
    hkl = np.unique(read_hkl(ins.with_suffix(".hkl")).hkl, axis=0)
    try:
        laws = twin_laws(structure)[0]
    except InputError as exc:
        raise InputError(f"{exc}; refine this file with plain SHELXL") from None
    hkl = np.unique(with_twin_components(hkl, laws), axis=0)
    mask_file, fab = ins.with_suffix(".mask.fab"), ins.with_suffix(".fab")
    try:
        # added to zeros, a -0.0 is written as 0.00000
        mask = np.zeros(len(hkl), dtype=complex) + fab_lookup(structure, hkl, read_fab(mask_file))
    except (InputError, ValueError) as exc:
        raise InputError(f"{mask_file.name}: {exc}") from None
    log.info(f"spherical atoms: {fab.name} holds the solvent mask alone")
    text = with_abin(text)
    write_fab(fab, hkl, mask)
    write_text(ins, text)
    record = {
        "warnings": [],
        "spherical_waters": 0,
        "sha256": hashlib.sha256(fab.read_bytes()).hexdigest(),
        "ins": text,
    }
    ins.with_suffix(".fab.json").write_text(json.dumps(record, indent=1) + "\n")


def preflight(instructions: str, model: Any) -> None:
    """Refuse instructions the loop cannot refine.

    The loop refuses a line over 80 characters, input an ``ABIN`` term cannot serve, and
    ``HKLF 5`` data without the term (the loop does not keep the batch numbers).
    """
    for card in lines(instructions):
        for number, raw in enumerate(card.raw, card.first + 1):
            if len(raw) > 80:
                raise InputError(
                    f"line {number} ({raw[:20].strip()}...) is {len(raw)} characters "
                    "long; SHELXL stops on a line over 80, so shorten it"
                )
    structure = parse_shelx(instructions)
    if model is not None:
        check_instructions(structure)
    elif structure.hklf[1:2] == ("5",):
        raise InputError(
            "this is HKLF 5 (twinned) data; the batch numbers of its .hkl are not "
            "kept by the loop, so refine it with plain SHELXL"
        )


def since_last_update(ins: Path) -> tuple[float | None, bool]:
    """The relative change of the term since the previous round and its verdict.

    Both come from the record ``make_fab`` wrote; the verdict is whether the term has
    converged. ``(None, False)`` on the first round.
    """
    record = ins.with_suffix(".fab.json")
    last = json.loads(record.read_text()).get("since_last") if record.is_file() else None
    if last is None:
        return None, False
    return last["term_change"], last["verdict"] == "converged"


def shelxl_round(
    round_name: str, ins: Path, shelxl_log: Path, max_atoms: int | None, deterministic: bool
) -> dict[str, Any]:
    """Run SHELXL on ``ins`` and return the statistics of its listing.

    Raises:
        InputError: There is no SHELXL to run, or it stopped on a bad ``AFIX`` group.
        FormfactoryError: SHELXL failed, or wrote no ``.res`` or no refined statistics.
    """
    try:
        run_shelxl(ins, shelxl_log, max_atoms=max_atoms, deterministic=deterministic)
    except InputError:
        raise
    except FormfactoryError as err:
        raise FormfactoryError(f"{round_name}: {err}") from None
    lst = ins.with_suffix(".lst")
    stats = parse_lst(lst) if lst.exists() else {"R1": None, "errors": []}
    printed = shelxl_errors(shelxl_log.read_text(errors="replace")) if shelxl_log.exists() else []
    errors = list(dict.fromkeys(stats["errors"] + printed))
    if message := bad_afix_message(errors):
        raise InputError(f"{round_name}: {message}")
    if not ins.with_suffix(".res").exists():
        raise FormfactoryError(f"{round_name}: SHELXL wrote no .res; " + "; ".join(errors[:3]))
    if stats["R1"] is None:  # SHELXL leaves an empty .res when it stops early
        raise FormfactoryError(f"{round_name}: SHELXL refined nothing; " + "; ".join(errors[:3]))
    return stats


def esd_round(
    work: Path,
    settings: Settings,
    model: Any,
    args: argparse.Namespace,
    protein: bool,
    announced: bool,
) -> tuple[dict[str, Any], str | None]:
    """One more SHELXL round at the converged geometry, with the esd cards.

    The form factors are updated first, so that the final ``.fab`` belongs to the final geometry.
    The round is full matrix (``L.S.``), the only one with an inverse to read esds from; a
    protein-sized structure (``CGLS``, or more than ``PROTEIN_ATOMS`` atoms in the converged
    ``.ins``) gets ``BLOC`` cards, one block per cycle, unless the ``.res`` carries its own.

    Returns:
        ``protein``, ``bloc_generated`` and ``bloc_atoms``, and why the round failed (``None`` if
        it did not).
    """
    ins = work / f"{NAME}.ins"
    if model is not None:
        update_term(ins, settings, model, quiet=announced)
    source = read_source(ins)
    structure = parse_shelx(source.text, ins)
    protein = protein or len(structure.atoms) > PROTEIN_ATOMS
    generate_bloc = protein and not any(
        card.key == "BLOC" for card in instruction_cards(source.resolved)
    )
    if generate_bloc:
        text, blocks = bloc_cards(source.text, structure, args.bloc_atoms)
        write_text(ins, set_refinement(esd_instructions(text), "L.S.", blocks))
    else:
        write_text(ins, esd_instructions(source.text))
    max_atoms = PROTEIN_MAX_ATOMS if args.max_atoms is None and protein else args.max_atoms
    try:
        shelxl_round(
            "the esd round", ins, work / f"shelxl_{NAME}_su.log", max_atoms, settings.deterministic
        )
        failure = None
    except FormfactoryError as err:
        failure = str(err)
    return {
        "protein": protein,
        "bloc_generated": generate_bloc,
        "bloc_atoms": args.bloc_atoms if generate_bloc else None,
    }, failure


def reference_set_r1(
    work: Path,
    hkl: np.ndarray,
    batch: np.ndarray,
    max_atoms: int | None,
    extra_files: dict[Path, Path],
    copies: dict[str, str],
    reported_r1: float | None,
    deterministic: bool,
) -> float | None:
    """R1 on the reference set (batch ``-1``) of the final model, with the term it was refined with.

    SHELXL is run once more in ``work/reference_set``, for no cycles and with every reflection in
    the working set, on ``s.res`` with ``s.fab``. R1 is SHELXL's (``F_o > 4 sigma(F_o)``) from the
    ``.fcf``; over the other reflections it must reproduce ``reported_r1`` to its four decimals,
    or a warning gives both.

    Returns:
        R1, or ``None`` when SHELXL fails, writes no ``.fcf`` or lists no reference reflection.
    """
    scratch = work / "reference_set"
    scratch.mkdir(exist_ok=True)
    for suffix in ("hkl", "fab"):
        shutil.copy(work / f"{NAME}.{suffix}", scratch / f"{NAME}.{suffix}")
    copy_includes(work, scratch, extra_files, copies)
    final = read_text(work / f"{NAME}.res")
    ins = scratch / f"{NAME}.ins"
    write_text(ins, zero_cycle_instructions(final))
    try:
        run_shelxl(ins, scratch / "shelxl.log", max_atoms=max_atoms, deterministic=deterministic)
    except FormfactoryError as err:
        log.warning(f"no R_free: the reference-set run: {err}")
        return None
    fcf = scratch / f"{NAME}.fcf"
    if not fcf.exists():
        log.warning("no R_free: SHELXL wrote no .fcf for the reference set")
        return None
    data = read_fcf_list(fcf)
    orbit = parse_shelx(final).operations.laue.orbit_key  # the listing may name an equivalent
    reference = np.isin(
        orbit(data[:, :3].astype(int)), orbit(np.asarray(hkl)[np.asarray(batch) == -1])
    )

    def r1(chosen: np.ndarray) -> float | None:
        fc, fo2, sigma = np.sqrt(np.clip(chosen[:, 3], 0, None)), chosen[:, 4], chosen[:, 5]
        fo = np.sqrt(np.clip(fo2, 0, None))
        kept = (fo2 > 0) & (fo > 4 * sigma / (2 * np.maximum(fo, 1e-12)))
        return float(np.abs(fo[kept] - fc[kept]).sum() / fo[kept].sum()) if kept.any() else None

    working = r1(data[~reference])
    if reported_r1 is not None and working is not None and abs(working - reported_r1) > 5.001e-5:
        log.warning(
            f"the reference-set run does not reproduce the reported R1: {working:.5f} "
            f"against {reported_r1:.4f}; R_free may not belong to the reported model "
            "and term"
        )
    free = r1(data[reference])
    if free is None:
        log.warning("no R_free: the reference reflections are not in the SHELXL listing")
    return free


# ------------------------------------------------------------ instruction edits and listing parsers


def set_refinement(text: str, refinement: str | None, cycles: int | None) -> str:
    """``text`` with its ``L.S.``/``CGLS`` card changed, or added after ``UNIT`` if it has none.

    SHELXL refuses ``CGLS`` together with ``ACTA``, so ``ACTA`` is dropped when ``CGLS`` is asked
    for.

    Args:
        text: Instruction file text.
        refinement: ``"L.S."`` or ``"CGLS"``, or ``None`` to keep the file's own.
        cycles: Least-squares cycles, or ``None`` to keep the file's own count.

    Returns:
        The instructions.

    Raises:
        InputError: The text has no refinement card and a change is asked for without the
            cycles to write, or no ``UNIT`` card to add one after.
    """
    done = False
    if refinement == "CGLS":
        text = rewrite(text, lambda card: [] if card.key == "ACTA" else None)

    def edit(card: Card) -> list[str] | None:
        nonlocal done
        if (
            done
            or not card.instruction
            or card.key not in ("L.S.", "CGLS")
            or not is_int(card.tokens[1] if len(card.tokens) > 1 else "")
        ):
            return None
        done = True
        head = re.match(r"\S+[ \t]+\S+", card.raw[0])
        assert head is not None  # the card has a count
        new = f"{refinement or card.key} {card.tokens[1] if cycles is None else cycles}"
        return [new + card.raw[0][head.end() :], *card.raw[1:]]

    edited = rewrite(text, edit)
    if done or (refinement is None and cycles is None):
        return edited
    if cycles is None:
        raise InputError(
            f"the instructions have no L.S. or CGLS card: give the number of cycles "
            f"of {refinement} with --ls-cycles"
        )
    unit = next((card for card in instruction_cards(text) if card.key == "UNIT"), None)
    if unit is None:
        raise InputError("the instructions have no UNIT instruction")
    return rewrite(
        text,
        lambda card: (
            [*card.raw, f"{refinement or 'L.S.'} {cycles}"] if card.first == unit.first else None
        ),
    )


def free_hydrogen_instructions(instructions: str, free_h: str) -> str:
    """Release the riding constraints of hydrogens so that they refine their own position.

    With ``"all"`` every riding hydrogen whose pivot is not in a rigid group (``AFIX m6, m9``) is
    freed, with ``"ordered"`` those of them that are ``PART 0`` and ride on a ``PART 0`` atom.
    Each is wrapped in ``AFIX 0`` / ``AFIX <n>`` (``n`` the code riding it); every other atom keeps
    its grouping. ``"all"`` also drops the ``HFIX`` cards. ``U_iso`` keeps riding.

    Args:
        instructions: The ``.ins``/``.res`` text, with hydrogen atoms.
        free_h: ``"none"``, ``"ordered"`` or ``"all"``.

    Returns:
        The instructions with the riding constraints of those hydrogens released.
    """
    if free_h == "none":
        return instructions
    if free_h == "all":
        instructions = rewrite(instructions, lambda card: [] if card.key == "HFIX" else None)
    structure = parse_shelx(instructions)
    resume = {
        (a.residue, a.label): 10 * a.afix_m + a.afix_n
        for a in structure.atoms
        if a.atomic_number == 1
        and a.pivot is not None
        and structure.atoms[a.pivot].group is None
        and (free_h == "all" or (a.part == 0 and structure.atoms[a.pivot].part == 0))
    }

    def edit(card: Card) -> list[str] | None:
        key = (card.residue, card.tokens[0]) if card.tokens else None
        if not card.is_atom or key not in resume:
            return None
        return ["AFIX 0", *card.raw, *([f"AFIX {resume[key]}"] if resume[key] else [])]

    # an AFIX card that opens a group and is followed at once by another stops SHELXL
    # (CONFLICTING AFIX BEFORE END OF FITTED GROUP); freeing every hydrogen of a group leaves one
    text = rewrite(instructions, edit)
    cards = list(lines(text))
    empty = {
        card.first
        for card, following in zip(cards, cards[1:], strict=False)
        if card.key == "AFIX" and card.afix and following.key == "AFIX"
    }
    return rewrite(text, lambda card: [] if card.first in empty else None)


def bloc_cards(text: str, structure: Structure, block_size: int = 200) -> tuple[str, int]:
    """Add ``BLOC`` cards that refine the atom list block by block, one block per cycle.

    ``BLOC n -n first > last`` refines the coordinates (``n``) and the occupancies and
    displacement parameters (``-n``) of the atoms from ``first`` to ``last`` in cycle ``n``.
    Block ``n`` starts at atom ``(n - 1) * block_size`` and reaches a tenth of ``block_size`` into
    the next, so that a bond across the boundary has both atoms in one block, as SHELXL needs for
    its esd. The ends are moved outwards to atoms whose name (``LABEL`` or ``LABEL_RESNUMBER``) is
    unique and that keep every ``AFIX`` group whole.

    Args:
        text: The instructions, without ``BLOC`` cards.
        structure: The model of ``text``.
        block_size: Atoms per block.

    Returns:
        ``text`` with the ``BLOC`` cards before ``FVAR``, and the number of blocks.

    Raises:
        InputError: No atom outside the ``AFIX`` groups has a unique name.
    """
    names = ["_".join([a.label, *a.residue.split("_")[1:2]]) for a in structure.atoms]
    counts = Counter(name.upper() for name in names)
    atoms = structure.atoms
    unique = [i for i, name in enumerate(names) if counts[name.upper()] == 1]
    firsts = [i for i in unique if not (atoms[i].afix_m or atoms[i].afix_n)]
    lasts = [
        i for i in unique if i + 1 == len(atoms) or not (atoms[i + 1].afix_m or atoms[i + 1].afix_n)
    ]
    if not (firsts and lasts):
        raise InputError(
            "BLOC: no atom name is unique outside the AFIX groups, so no block can be named"
        )
    reach = block_size + -(-block_size // 10)
    blocks = []
    for n, start in enumerate(range(0, len(names), block_size), 1):
        first = max((i for i in firsts if i <= start), default=firsts[0])
        end = min(start + reach, len(names)) - 1
        last = min((i for i in lasts if i >= end), default=lasts[-1])
        blocks.append(f"BLOC {n} -{n} {names[first]} > {names[last]}")
    inserted = False

    def edit(card: Card) -> list[str] | None:
        nonlocal inserted
        if card.key != "FVAR" or inserted:
            return None
        inserted = True
        return [*blocks, *card.raw]

    return rewrite(text, edit), len(blocks)


def esd_instructions(text: str) -> str:
    """``text`` for a final full-matrix cycle that reports esds: ``L.S. 1``, ``ACTA``, ``BOND $H``.

    SHELXL refuses ``L.S. 0`` together with ``ACTA``, so this is one more shift cycle. The cards go
    before ``FVAR``, since ``ACTA`` must come before the atom list; the file's own ``ACTA``,
    ``BOND`` and ``CONF`` cards are dropped.
    """
    inserted = False

    def edit(card: Card) -> list[str] | None:
        nonlocal inserted
        if card.key in ("ACTA", "BOND", "CONF"):
            return []
        if card.key == "FVAR" and not inserted:
            inserted = True
            return ["ACTA", "BOND $H", "CONF", *card.raw]
        return None

    return rewrite(set_refinement(text, "L.S.", 1), edit)


def zero_cycle_instructions(text: str) -> str:
    """``text`` for a run that refines nothing and lists ``F_o^2``, ``F_c^2`` and ``sigma``.

    The listing is of every reflection. ``L.S. 0`` without the reference-set flag (every
    reflection, batch ``-1`` included, is in the working set and gets the ``ABIN`` term) and
    ``LIST 4``; ``ACTA`` and the old ``LIST`` are dropped.
    """
    inserted = False

    def edit(card: Card) -> list[str] | None:
        nonlocal inserted
        if card.key in ("ACTA", "LIST"):
            return []
        if card.key in ("L.S.", "CGLS") and is_int(card.tokens[1] if len(card.tokens) > 1 else ""):
            return ["L.S. 0"]
        if card.key == "FVAR" and not inserted:
            inserted = True
            return ["LIST 4", *card.raw]
        return None

    return rewrite(text, edit)


def refitted_weights(text: str) -> tuple[str, str]:
    """The text with the last ``WGHT`` card moved to the place of the first, and that card.

    SHELXL writes its recommendation after ``END``, where it is not read; the card is ``""`` if
    there is none.
    """
    cards = list(lines(text, past_end=True))
    weights = [card for card in cards if card.key == "WGHT"]
    if len(weights) < 2:
        return text, weights[0].raw[0] if weights else ""
    refitted = " ".join(weights[-1].tokens)
    first, later = weights[0].first, {card.first for card in weights[1:]}
    out = [
        line
        for card in cards
        for line in ([refitted] if card.first == first else [] if card.first in later else card.raw)
    ]
    return "\n".join(out) + ("\n" if text.endswith("\n") else ""), refitted


_BAD_AFIX = re.compile(
    r"\*\* BAD AFIX\s+(\d+)\s+CONNECTIVITY OR PART NUMBERS:\s+(\S+)"
    r"\s+BONDS TO\s+(.+)"
)


def bad_afix_message(errors: list[str]) -> str | None:
    """What to do about a SHELXL stop on an ``AFIX`` group whose connectivity changed.

    The stop is the ``BAD AFIX`` error.

    Args:
        errors: The ``**`` lines of a listing and of SHELXL's output.

    Returns:
        The message, or ``None`` when no line is a ``BAD AFIX`` stop.
    """
    for line in errors:
        found = _BAD_AFIX.search(line)
        if found:
            mode, atom, bonded = found.group(1), found.group(2), found.group(3).split()
            cards = "; ".join(f"FREE {atom} {other}" for other in bonded)
            return (
                f"SHELXL stopped on a bad AFIX {mode}: it bonds {atom} to {', '.join(bonded)}. "
                f"If some of these are not bonded to {atom} in the structure, add a FREE card "
                f"for each to the instruction file, before the restraints ({cards}; keep "
                "only the cards of the atoms that are not bonded), or BIND/CONN to change "
                "the connectivity, and run again"
            )
    return None


def parse_lst(path: str | Path) -> dict[str, Any]:
    """The statistics and errors of a ``.lst``, from its last occurrence of each.

    ``R1`` is that of the reflections with ``Fo > 4 sigma(Fo)``, ``R1_all`` that of the ``n_refl``
    reflections of the refinement (the working set, without those of batch ``-1``), ``GooF`` the
    unrestrained ``S`` and ``GooF_restrained`` the one over the data and the restraints.

    Args:
        path: A SHELXL ``.lst`` file.

    Returns:
        ``{"R1", "R1_all", "n_refl", "wR2", "GooF", "GooF_restrained", "R_free", "errors"}``;
        all but the last are ``None`` when not found.
    """
    text = Path(path).read_text(errors="replace")
    stats: dict[str, Any] = {
        key: None for key in ("R1", "R1_all", "n_refl", "wR2", "GooF", "GooF_restrained", "R_free")
    }
    for match in re.finditer(r"R1\(Free\)\s*=\s*([0-9.]+)", text):
        stats["R_free"] = float(match.group(1))
    for match in re.finditer(
        r"R1\s*=\s*([0-9.]+)\s+for\s+\d+\s+Fo\s*>\s*4sig\(Fo\)\s+and"
        r"\s+([0-9.]+)\s+for\s+all\s+(\d+)\s+data",
        text,
    ):
        stats["R1"], stats["R1_all"] = float(match.group(1)), float(match.group(2))
        stats["n_refl"] = int(match.group(3))
    for match in re.finditer(r"wR2\s*=\s*([0-9.]+)", text):
        stats["wR2"] = float(match.group(1))
    for match in re.finditer(r"GooF\s*=\s*S\s*=\s*([0-9.]+)", text):
        stats["GooF"] = float(match.group(1))
    for match in re.finditer(r"Restrained GooF\s*=\s*([0-9.]+)", text):
        stats["GooF_restrained"] = float(match.group(1))
    stats["errors"] = shelxl_errors(text)
    return stats


_BOND_HEADER = re.compile(r"^\s*(\S+)\s*-\s+Distance\s+Angles\s*$")
_BOND_ROW = re.compile(r"^\s*(\S+)\s+([\d.]+)\s+\(([\d.]+)\)")
_ECHO_ATOM = re.compile(r"^\s*([A-Za-z]\w*)\s+(\d+)\s+(?:-?\d+\.\d+\s+){3}")


def bond_esds(lst_text: str) -> dict[str, tuple[float, float]]:
    """X--H distances and their esds from the ``Bond lengths and angles`` table.

    The table is that of a full-matrix listing.

    Args:
        lst_text: A SHELXL ``.lst``.

    Returns:
        ``(distance, esd)`` in Å by ``"parent-H"``, for hydrogen and deuterium neighbours; the
        element of a label is the one the listing's echo of ``SFAC`` and the atom lines gives it,
        else hydrogen if the label starts with ``H``.
    """
    sfac: list[str] = []
    elements: dict[str, str] = {}
    for line in lst_text.splitlines():
        tokens = line.split()
        if tokens[:1] == ["SFAC"]:
            numeric = len(tokens) > 2 and is_float(tokens[2])
            sfac += [tokens[1].upper()] if numeric else [t.upper() for t in tokens[1:]]
            continue
        atom = _ECHO_ATOM.match(line)
        if atom and 0 < int(atom.group(2)) <= len(sfac):
            elements.setdefault(atom.group(1).upper(), sfac[int(atom.group(2)) - 1])
    out: dict[str, tuple[float, float]] = {}
    parent: str | None = None
    in_table = False
    for line in lst_text.splitlines():
        if "Bond lengths and angles" in line:
            in_table = True
            parent = None
            continue
        if not in_table:
            continue
        header = _BOND_HEADER.match(line)
        if header:
            parent = header.group(1)
            continue
        row = _BOND_ROW.match(line)
        if row and parent is not None:
            label = row.group(1).upper().split("_")[0]
            if elements.get(label, "H" if label.startswith("H") else "") not in ("H", "D"):
                continue
            out[f"{parent}-{row.group(1)}"] = (float(row.group(2)), float(row.group(3)))
    return out


if __name__ == "__main__":
    main()
