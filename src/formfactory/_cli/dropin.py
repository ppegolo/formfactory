"""``formfactory-shelxl``: a drop-in for the SHELXL executable that adds the ML ``ABIN`` term.

Programs that drive SHELXL as an external command (ShelXle, WinGX, a shell script) run
``<shelxl> <name> [options]`` in the directory holding ``<name>.ins`` and ``<name>.hkl``. Set
``formfactory-shelxl`` as that command: each call writes ``<name>.fab`` and the ``ABIN`` card
(:func:`formfactory.shelxl.abin.run_fab`, the same step as ``formfactory fab <name>``)
and then runs the real SHELXL with the same arguments, so its output and its
``.res``/``.lst``/``.fcf`` are exactly what the calling program expects. One call is one update
of the aspherical form factors; refine again until the shifts stop changing. From a terminal,
``--rounds N`` repeats the update and the SHELXL run, each from the ``.res`` of the one before,
and ends with the run whose update finds the term and R1 unchanged since the round before, so
that ``<name>.res`` is refined with the ``<name>.fab`` on disk; ``--distributed`` builds the term
on the processes of a ``torchrun`` launch.

Radiation follows the ``CELL`` wavelength (below 0.1 Å: electrons) unless
``<name>.formfactory.yaml`` says otherwise; the file also sets the partition, the molecular unit
and the damping (:func:`formfactory.core.settings.read_settings`). The machine settings are the
flags ``--model`` and ``--device``, as for ``formfactory fab``, else ``FORMFACTORY_MODEL``,
``FORMFACTORY_SHELXL`` and ``FORMFACTORY_DEVICE``, else the settings file that
``formfactory-shelxl --configure`` writes (a program started from a menu has no shell
variables). A named density model (default ``pet-rho-omol-l``) is downloaded into the Hugging
Face cache on the first call, with one status line, and read from the cache afterwards;
``formfactory-shelxl --configure`` alone does that ahead of the first click.
"""

from __future__ import annotations

import argparse
import logging
import os
import shutil
import sys
import warnings
from pathlib import Path
from typing import Any

from formfactory._cli.configure import add_configure_arguments, configure
from formfactory._cli.parser import (
    Parser,
    add_distributed_flag,
    name_stem,
    structure_settings_epilog,
)
from formfactory.core.errors import FormfactoryError, reported, to_stream
from formfactory.core.settings import KEYS
from formfactory.core.textfile import replacing
from formfactory.shelxl.abin import INTERRUPTED, run_fab

log = logging.getLogger("formfactory._cli.dropin")  # the module also runs as __main__


def _parser() -> argparse.ArgumentParser:
    """The parser of ``formfactory-shelxl``; other single-dash arguments go to SHELXL."""
    parser = Parser(
        prog="formfactory-shelxl",
        allow_abbrev=False,
        description="Write NAME.fab and the ABIN card of NAME.ins, then run SHELXL with the "
        "same arguments. The settings of the structure are read from NAME.formfactory.yaml. "
        "--configure, given first, does what formfactory configure does: it stores the settings "
        "below, finds SHELXL and downloads the density model.",
        epilog=structure_settings_epilog(),
    )
    parser.add_argument(
        "name",
        nargs="?",
        type=name_stem,
        help="file name stem, the first argument not starting with -; every "
        "other argument starting with a single - goes to SHELXL (NAME.ins is "
        "taken as NAME)",
    )
    parser.add_argument(
        "--rounds",
        type=int,
        default=1,
        metavar="N",
        help="repeat the update of the term and the SHELXL run up to N times, "
        "each round from the .res of the round before; from the second round on, "
        "a round whose update reports 'converged' is the last (default: 1)",
    )
    parser.add_argument("--deterministic", action="store_true", help=KEYS["deterministic"].help)
    parser.add_argument(
        "--configure",
        action="store_true",
        help="set this machine's settings instead of running SHELXL",
    )
    add_configure_arguments(
        parser, "machine settings (stored with --configure; --model and --device also per call)"
    )
    add_distributed_flag(parser, "NAME.fab and runs SHELXL")
    return parser


def _is_root(distributed: bool) -> bool:
    """Whether this process writes the files and runs SHELXL: rank 0 of a ``--distributed`` call."""
    if not distributed:
        return True
    import torch

    return torch.distributed.get_rank() == 0


def _reference_line(name: str, options: list[str]) -> None:
    """Log R1 of the reference set with the term on it, if the SHELXL run held one out."""
    from formfactory.shelxl.reference import reference_r1

    try:
        found = reference_r1(name, options)
    except FormfactoryError as exc:
        log.warning(f"no R1(Free) with the aspherical term: {exc}")
        return
    if found is not None:
        log.info(
            f"R1(Free) = {found[0]:.4f} for {found[1]} Fo > 4sig(Fo) with the aspherical "
            f"term on the reference reflections; the R1(Free) of {name}.lst leaves the "
            "term out of them"
        )


def _refine(name: str, options: list[str], more: bool, distributed: bool) -> None:
    """Run SHELXL as a child process and, if ``more`` rounds follow, copy ``.res`` to ``.ins``.

    Of the ranks of a ``--distributed`` call, rank 0 does this and the others wait for it. After
    the last run, a refinement that holds a reference set out gets its R1 with the term on it.

    Raises:
        SystemExit: SHELXL exits with a non-zero status.
        FormfactoryError: SHELXL runs out of arrays after the retry of
            :func:`~formfactory.shelxl.program.shelxl_child`, or writes no ``.res`` to go on
            from.
    """
    from formfactory.shelxl.program import shelxl_child

    if _is_root(distributed):
        status = shelxl_child(Path(f"{name}.ins").absolute(), options)
        if status:
            raise SystemExit(status)
        res = Path(f"{name}.res")
        if not more:
            _reference_line(name, options)
        elif res.is_file() and res.stat().st_size:
            with replacing(f"{name}.ins") as ins:
                shutil.copyfile(res, ins)
        else:
            raise FormfactoryError(f"SHELXL wrote no {res.name} to go on from")
    if distributed and more:
        import torch

        torch.distributed.barrier()


def _rounds(
    name: str, given: dict[str, Any], options: list[str], rounds: int, distributed: bool
) -> None:
    """Update the term and run SHELXL as a child process, up to ``rounds`` times.

    From the second round on, a round whose update reports ``converged`` is the last. With more
    than one round, each SHELXL run is announced, and a closing line says how the loop ended.
    """
    for done in range(1, rounds + 1):
        converged = run_fab(name, given, distributed=distributed)
        last = (converged and done > 1) or done == rounds
        root = _is_root(distributed)
        if root and rounds > 1:
            log.info(f"round {done} of {rounds}: SHELXL refines with this term")
        _refine(name, options, not last, distributed)
        if last:
            break
    if not root or rounds == 1:
        return
    if converged and done > 1:
        log.info(
            f"converged in round {done} of {rounds}: {name}.res is refined with the term in "
            f"{name}.fab"
        )
    else:
        log.info(
            f"not converged in {rounds} rounds; copy {name}.res to {name}.ins and run the "
            "same command to go on"
        )


def main(argv: list[str] | None = None) -> None:
    """Write ``<name>.fab``, add ``ABIN`` to ``<name>.ins``, then run SHELXL with ``argv``.

    The status lines of the step and every failure are printed as ``formfactory-shelxl: ...`` on
    standard output, where ShelXle shows them (:func:`formfactory.core.errors.reported`).
    ``FORMFACTORY_DEBUG=1`` shows the traceback of an unexpected failure instead, and the warnings
    of other libraries, which are otherwise left out.

    One call without ``--rounds`` or ``--distributed`` ends as SHELXL itself, which takes over
    the process. Otherwise, and for a refinement that holds a reference set out (``L.S. n -1``),
    SHELXL runs as a child process after each update, and the last run is followed by the line
    with R1 of the reference set (:func:`formfactory.shelxl.reference.reference_r1`).

    Args:
        argv: SHELXL's own arguments (default ``sys.argv[1:]``): the first that does not start
            with ``-`` is the file name stem, the options of ``--help`` are the drop-in's, and
            the other single-dash options go to SHELXL in their order.

    The call ends in ``SystemExit`` for an unknown double-dash option (status 2), a step that
    fails (1), Ctrl-C (130), or SHELXL failing between rounds (its status); with
    ``FORMFACTORY_DEBUG`` set, an error other than a
    :class:`~formfactory.core.errors.FormfactoryError` goes on as it is.
    """
    argv = sys.argv[1:] if argv is None else argv
    parser = _parser()
    if not argv or argv[0] in ("-h", "--help"):
        parser.print_help()
        return
    args, options = (
        (parser.parse_args(argv), []) if argv[0] == "--configure" else parser.parse_known_args(argv)
    )
    if args.name is None and not args.configure:
        parser.print_help()
        return
    unknown = [option for option in options if option.startswith("--")]
    if unknown:
        parser.error(
            f"unrecognized arguments: {' '.join(unknown)} (SHELXL's own options start "
            "with a single -)"
        )
    if args.rounds < 1:
        parser.error("--rounds must be at least 1")
    if args.shelxl and not args.configure:
        parser.error(
            "--shelxl is a setting: store it with formfactory-shelxl --configure --shelxl PATH"
        )
    from formfactory.shelxl.program import run_shelxl, shelxl_binary
    from formfactory.shelxl.reference import holds_out_reference_set

    interrupted = INTERRUPTED.format(name=args.name) if args.name else ""
    with (
        reported("formfactory-shelxl: ", interrupted, sys.stdout),
        to_stream(sys.stdout, "formfactory-shelxl: "),
    ):
        if args.configure:
            configure(args)
            return
        shelxl_binary()
        if not os.environ.get("FORMFACTORY_DEBUG"):
            warnings.simplefilter("ignore")
        given = {"model": args.model, "device": args.device, "deterministic": args.deterministic}
        ins = Path(f"{args.name}.ins")
        reference_set = ins.is_file() and holds_out_reference_set(ins.read_text(errors="replace"))
        if args.rounds == 1 and not args.distributed and not reference_set:
            run_fab(args.name, given)
            run_shelxl(ins, args=options, replace=True)
            return
        _rounds(args.name, given, options, args.rounds, args.distributed)


if __name__ == "__main__":
    main()
