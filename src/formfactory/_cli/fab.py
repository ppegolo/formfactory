"""The ``formfactory fab`` command."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from typing import Any

from formfactory._cli.parser import (
    GROUPS,
    add_distributed_flag,
    add_model_flags,
    name_stem,
    structure_settings_epilog,
)
from formfactory.shelxl.abin import INTERRUPTED, run_fab


def add_parsers(sub: Any) -> None:
    """Add ``fab`` to the subparsers of ``formfactory``.

    Args:
        sub: The subparsers of the ``formfactory`` parser.
    """
    fb = sub.add_parser(
        "fab",
        help="write NAME.fab, the aspherical term at the current geometry, and the ABIN card "
        "that makes SHELXL read it",
        description="Write NAME.fab, the aspherical part of the structure factors at the "
        "current geometry, and add the ABIN card that makes SHELXL read it; formfactory-shelxl "
        "does the same before each SHELXL run. The settings of the structure are read from "
        "NAME.formfactory.yaml, as formfactory-shelxl reads them. A named --model that is not "
        "cached yet is downloaded on first use.",
        epilog=structure_settings_epilog(),
    )
    files = fb.add_argument_group("input files")
    files.add_argument(
        "name",
        type=name_stem,
        help="file name stem: NAME.ins and NAME.hkl in the current directory "
        "(NAME.ins is taken as NAME)",
    )
    files.add_argument(
        "--no-abin", dest="abin", action="store_false", help="leave NAME.ins without an ABIN card"
    )
    add_model_flags(fb.add_argument_group(GROUPS["model"]))
    add_distributed_flag(fb, "NAME.fab")
    fb.set_defaults(handler=_run_fab, log_prefix="formfactory fab: ", interrupted=INTERRUPTED)


def _run_fab(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Run ``formfactory fab``: write ``NAME.fab`` and the ``ABIN`` card of ``NAME.ins``."""
    run_fab(
        args.name,
        {"model": args.model, "device": args.device, "deterministic": args.deterministic},
        abin=args.abin,
        distributed=args.distributed,
    )
