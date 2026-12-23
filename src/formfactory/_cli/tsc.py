"""The ``formfactory tsc`` command: the ML table for ``olex2.refine`` as a NoSpherA2 ``.tsc`` file.

Olex2 sums the per-atom form factors itself, so the command only builds the table and writes it
(:func:`formfactory.tables.tsc.write_ml_tsc`).
"""

from __future__ import annotations

import argparse
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from formfactory._cli.parser import (
    GROUPS,
    add_distributed_flag,
    add_model_flags,
    structure_settings_epilog,
)
from formfactory.core.device import ranks
from formfactory.core.errors import InputError
from formfactory.core.provenance import describe, table_title
from formfactory.core.settings import Settings
from formfactory.structure.experiment import load
from formfactory.tables.tsc import solvent_mask_evidence, write_ml_tsc


def _structure(text: str) -> Path:
    """The structure file of ``tsc``, refused when it is not a ``.ins``, ``.res`` or ``.cif``."""
    if Path(text).suffix.lower() not in (".ins", ".res", ".cif"):
        raise argparse.ArgumentTypeError(
            f"{text} is not a structure file: give NAME.ins, NAME.res or NAME.cif"
        )
    return Path(text)


def _table(text: str) -> Path:
    """The output file of ``tsc``: a ``.tsc`` or ``.tscb``, ``.tsc`` added to a name without one."""
    path = Path(text)
    if not path.suffix:
        return path.with_suffix(".tsc")
    if path.suffix.lower() not in (".tsc", ".tscb"):
        raise argparse.ArgumentTypeError(
            f"{text}: a table is a .tsc (text) or a .tscb (binary) file"
        )
    return path


def add_parsers(sub: Any) -> None:
    """Add ``tsc`` to the subparsers of ``formfactory``.

    Args:
        sub: The subparsers of the ``formfactory`` parser.
    """
    tb = sub.add_parser(
        "tsc",
        help="NoSpherA2 form-factor table (.tsc or .tscb) for Olex2",
        description="Write the ML form factors of each atom at the symmetry images of the "
        "reflections, for olex2.refine. A named --model that is not cached yet is downloaded "
        "on first use.",
        epilog=structure_settings_epilog(),
    )
    files = tb.add_argument_group("input files and table")
    files.add_argument(
        "structure",
        type=_structure,
        help="SHELX .ins/.res, or an Olex2 CIF (embedded instructions and reflections)",
    )
    files.add_argument(
        "hkl",
        nargs="?",
        type=Path,
        help="reflections, with a .ins (default: NAME.hkl beside NAME.ins); their "
        "symmetry images are tabulated",
    )
    files.add_argument(
        "output",
        type=_table,
        help=".tsc (text) or .tscb (binary); .tsc is added to a name without one",
    )
    files.add_argument(
        "--complete",
        action="store_true",
        help="fill the resolution sphere; Olex2's solvent mask needs it, and the "
        "command does so itself when the input has a mask (an Olex2 CIF with mask "
        "data, or a mask .fab beside the .ins), so this forces it for any input",
    )
    files.add_argument(
        "--no-olex2-labels",
        dest="olex2_labels",
        action="store_false",
        help="write every column under its own atom's label; by default the "
        "columns of the riding hydrogens that Olex2 pairs with each other's are "
        "written under each other's labels, which the title line records",
    )
    add_model_flags(tb.add_argument_group(GROUPS["model"]))
    add_distributed_flag(tb, "the table")
    tb.set_defaults(
        handler=_run,
        log_prefix="formfactory tsc: ",
        interrupted="; a table is written only when it is complete",
    )


def _run(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Build the ML table of ``formfactory tsc`` from its parsed arguments and report it.

    The table's title records the checkpoint; the format has no place for warnings, which are
    only printed. With ``--distributed`` every rank builds its share and only rank 0 writes.
    """
    from formfactory.model.model import load_density_model

    experiment = load(args.structure, args.hkl)
    hkl = experiment.require_data().hkl
    structure = experiment.structure
    if structure.hklf_reindexes:
        raise InputError(
            "HKLF with a transformation matrix reindexes the reflections, which the "
            "table does not follow; apply the matrix to the .hkl file"
        )
    settings = Settings.resolve(
        args.structure,
        wavelength=structure.wavelength,
        model=args.model,
        device=args.device,
        deterministic=args.deterministic,
    )
    binary = args.output.suffix.lower() == ".tscb"
    comm, device = ranks(settings.device, args.distributed, settings.deterministic)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    complete = args.complete
    if not complete:
        evidence = solvent_mask_evidence(args.structure, experiment)
        if evidence is not None:
            if comm.is_root:
                print(
                    f"formfactory tsc: filling the resolution sphere, because {evidence} and "
                    "Olex2's solvent mask asks for every index in it"
                )
            complete = True
    model = load_density_model(settings.model, device)
    assert model.checkpoint is not None  # loaded from a file
    title = table_title(args.structure.stem, describe(model.checkpoint, settings))
    t0 = time.perf_counter()
    write_ml_tsc(
        args.output,
        structure,
        hkl,
        model,
        settings=settings,
        title=title,
        complete=complete,
        binary=binary,
        olex2_labels=args.olex2_labels,
        dist=comm if args.distributed else None,
    )
    if comm.is_root:
        print(
            f"wrote {args.output} ({len(structure.atoms)} scatterers, "
            f"{time.perf_counter() - t0:.1f} s)"
        )
    comm.barrier()
