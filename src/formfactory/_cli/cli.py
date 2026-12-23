"""The ``formfactory`` command: the table commands, the SHELXL route and the refinement.

Each command module (:mod:`formfactory._cli.fab`, :mod:`formfactory._cli.tsc`,
:mod:`formfactory._cli.refine`) registers its own subcommands, and every leaf command names the
function that runs it with ``set_defaults(handler=...)``; this module adds the shared commands and
dispatches.

``formfactory fab`` is the SHELXL route, ``formfactory tsc`` the
NoSpherA2 table for Olex2. ``formfactory refine`` holds the experimental least-squares engine
(``kinematical``, ``dynamical``, ``prepare``, ``report`` and ``map``).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Sequence
from pathlib import Path

from formfactory import __version__
from formfactory._cli.configure import add_configure_arguments, configure
from formfactory._cli.fab import add_parsers as add_shelxl_parsers
from formfactory._cli.parser import Parser, needs_subcommand
from formfactory._cli.refine import EXPERIMENTAL, add_subcommands
from formfactory._cli.tsc import add_parsers as add_tsc_parsers
from formfactory.core.errors import reported, to_stream
from formfactory.core.provenance import file_sha256, package_info
from formfactory.core.settings import DEFAULT_MODEL

DESCRIPTION = "Machine-learned aspherical form factors for crystal-structure refinement."

EPILOG = """\
the main commands, by task:
  first run   formfactory configure
              find SHELXL, download the density model, write the settings
  tables      formfactory fab NAME
              SHELXL and ShelXle: NAME.fab and its ABIN card
              formfactory tsc STRUCTURE OUT
              Olex2 and NoSpherA2: the .tsc table
  refinement  formfactory refine kinematical INS HKL OUT   (experimental)

formfactory COMMAND --help describes a command."""


CONFIGURE = """\
Set up this machine. Without options: find SHELXL (on the path, beside ShelXle or in the usual \
install folders) unless one is set, download the density model into the Hugging Face cache \
unless it is there, write the settings file and print each setting with where it comes from. \
An option stores that setting instead, and a model given by name is downloaded."""


def _version() -> str:
    """Format the ``--version`` string from the package's version and git commit."""
    git = package_info().get("git") or {}
    commit = (git.get("commit") or "")[:8] + ("+dirty" if git.get("dirty") else "")
    return f"formfactory {__version__}" + (f" ({commit})" if commit else "")


def _run_configure(args: argparse.Namespace, argv: Sequence[str]) -> None:
    configure(args)


def _run_fetch_model(args: argparse.Namespace, argv: Sequence[str]) -> None:
    from formfactory.model.fetch import model_file

    path = Path(model_file(args.name, local_dir=args.to and str(args.to)))
    print(f"{path} ({path.stat().st_size / 1e6:.0f} MB, sha256 {file_sha256(str(path))})")


def build_parser() -> argparse.ArgumentParser:
    """The ``formfactory`` argument parser with all subcommands, also used by the documentation.

    Returns:
        The parser.
    """
    parser = Parser(prog="formfactory", description=DESCRIPTION, epilog=EPILOG)
    parser.add_argument("--version", action="version", version=_version())
    sub = parser.add_subparsers(dest="command")

    add_shelxl_parsers(sub)
    add_tsc_parsers(sub)

    cf = sub.add_parser(
        "configure",
        help="first-run setup: find SHELXL, download the density model and write "
        "this machine's settings",
        description=CONFIGURE,
    )
    add_configure_arguments(cf)
    cf.set_defaults(handler=_run_configure)

    fm = sub.add_parser("fetch-model", help="download a density model and print where it is")
    fm.add_argument(
        "name",
        nargs="?",
        default=DEFAULT_MODEL,
        help="model name, pet-rho-omol-l or pet-rho-omol-l:1.0.0 for a fixed version",
    )
    fm.add_argument(
        "--to",
        type=Path,
        help="directory to download into (default: the Hugging "
        "Face cache, where every command finds a named model)",
    )
    fm.set_defaults(handler=_run_fetch_model)

    en = sub.add_parser(
        "refine",
        help="the least-squares engine of formfactory "
        "(experimental): kinematical, dynamical, prepare, report, map",
        description=EXPERIMENTAL,
    )
    add_subcommands(en)

    parser.set_defaults(handler=needs_subcommand(parser, list(sub.choices)))
    return parser


def write_peak_memory(path: str) -> None:
    """Write PyTorch's peak CUDA memory of this process (bytes) to a JSON file.

    Args:
        path: Output file; nothing is written when PyTorch is not loaded or CUDA is not in use.
    """
    torch = sys.modules.get("torch")
    if torch is None or not torch.cuda.is_available() or not torch.cuda.is_initialized():
        return
    peak = {
        "max_memory_allocated": torch.cuda.max_memory_allocated(),
        "max_memory_reserved": torch.cuda.max_memory_reserved(),
    }
    Path(path).write_text(json.dumps(peak))


def main(argv: list[str] | None = None) -> None:
    """Parse the arguments and dispatch to the ``formfactory`` subcommand.

    A failure ends the command in ``SystemExit`` with one line that names it
    (:func:`formfactory.core.errors.reported`). When ``FORMFACTORY_PEAK_MEMORY`` names a file, the
    command writes its peak CUDA memory there on exit (:func:`write_peak_memory`).

    Args:
        argv: Command-line arguments, excluding the program name (default ``sys.argv[1:]``).
    """
    argv = list(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(argv)
    command = " ".join(filter(None, (args.command, getattr(args, "refine", None))))
    try:
        with (
            reported(
                f"formfactory {command}: ", getattr(args, "interrupted", "").format(**vars(args))
            ),
            to_stream(
                sys.stderr if getattr(args, "json", False) else sys.stdout,
                getattr(args, "log_prefix", ""),
            ),
        ):
            args.handler(args, argv)
    finally:
        if path := os.environ.get("FORMFACTORY_PEAK_MEMORY"):
            write_peak_memory(path)


if __name__ == "__main__":
    main()
