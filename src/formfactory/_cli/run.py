"""A command's run directory: reuse the result already there, or refine into it."""

from __future__ import annotations

import argparse
import hashlib
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING

from formfactory.core.device import parse_device
from formfactory.core.errors import InputError
from formfactory.core.provenance import code_change, model_change, model_record
from formfactory.refine.options import OPTIONS
from formfactory.refine.run import RunSummary, json_text
from formfactory.structure.source import included_files

if TYPE_CHECKING:
    from formfactory.refine.options import EngineSpec


def input_files(args: argparse.Namespace) -> list[Path]:
    """The input files of a run.

    The files the command line names: the structure, the reflection or data files and the value
    of every option the option table marks as a file (``--config``, ``--table``, ``--fab``,
    ``--free-file``, the Jana files). Then the files a run reads that no argument names: the
    structure's ``NAME.formfactory.yaml``, the ``hkl.npy`` beside a ``--free-file`` and the
    files the ``+name`` lines of the structure include.

    Args:
        args: The parsed command line.

    Returns:
        The paths, as given.
    """
    named = [
        args.ins,
        getattr(args, "hkl", None),
        *getattr(args, "data", []),
        *(getattr(args, name, None) for name, option in OPTIONS.items() if option.file),
    ]
    free_file = getattr(args, "free_file", None)
    unnamed = [
        args.ins.with_suffix(".formfactory.yaml"),
        args.ins.with_suffix(".formfactory.yml"),
        free_file and Path(free_file).with_name("hkl.npy"),
        *(
            []
            if args.ins.suffix.lower() == ".cif"
            else [args.ins.parent / name for name in included_files(args.ins)]
        ),
    ]
    return [Path(p) for p in (*named, *unnamed) if p]


def _digests(args: argparse.Namespace) -> dict[str, str]:
    """The SHA-256 of the input files that exist, by the path given, each read in chunks."""
    digests = {}
    for p in input_files(args):
        if p.is_file():
            with p.open("rb") as f:
                digests[str(p)] = hashlib.file_digest(f, "sha256").hexdigest()
    return digests


def _arguments(argv: Sequence[str]) -> list[str]:
    """The command-line arguments, each option together with the values that follow it."""
    out: list[str] = []
    for token in argv:
        if out and out[-1].startswith("--") and not token.startswith("--"):
            out[-1] += f" {token}"
        else:
            out.append(token)
    return out


def _changed_since(
    args: argparse.Namespace,
    argv: Sequence[str],
    stored: RunSummary,
    spec: EngineSpec,
) -> list[str]:
    """What differs between this command and the one that wrote ``stored``.

    ``spec`` is the run of this command: its density model setting counts for ``--ff ml``, and
    its device setting, which the environment or the settings file may give, always; ``auto``
    counts as the device it stands for on this machine, as the run records it.

    Returns:
        The command-line arguments, an option with its values, that only one of the two
        commands has (or their order, if only that differs), the input files and the density
        model whose content differs from the record (or that the record has no hash of the
        model), the device if it is another, and the formfactory code if it is another: its
        version, git commit or uncommitted changes to its source; a message that the result
        records neither if it lacks the command line or the input digests.
    """
    if stored.argv is None or stored.inputs is None:
        return ["the result records no command line or input digests"]
    ignored = {"--force", "--json"}
    before, now = (
        [a for a in _arguments(given) if a.split()[0] not in ignored]
        for given in (stored.argv, argv)
    )
    changed = [f"{a} (new)" for a in sorted(set(now) - set(before))]
    changed += [f"{a} (no longer given)" for a in sorted(set(before) - set(now))]
    if not changed and before != now:
        changed.append("the order of the arguments")
    digests = _digests(args)
    files = sorted(set(digests) | set(stored.inputs))
    changed += [f"{p} (content)" for p in files if digests.get(p) != stored.inputs.get(p)]
    device, was_device = (
        parse_device(d) if d == "auto" else d
        for d in (spec["device"], stored.options.get("settings", {}).get("device"))
    )
    if was_device is not None and was_device != device:
        changed.append(f"the device (was {was_device})")
    if spec["ff"] == "ml":
        from formfactory.model.fetch import model_file

        model = model_record(model_file(spec["model"], download=False))
        if change := model_change(stored.provenance.get("model", {}), model):
            changed.append(f"the density model {spec['model']} ({change})")
    if change := code_change(stored.provenance.get("formfactory", {})):
        changed.append(change)
    return changed


def refine_or_reuse(
    args: argparse.Namespace,
    argv: Sequence[str],
    resolve: Callable[[], EngineSpec],
    refine: Callable[[EngineSpec, dict[str, str]], RunSummary | None],
    extra: Sequence[str],
) -> None:
    """Refine into ``args.out``, or reuse the ``result.json`` already there, and print the summary.

    ``refine(spec, digests)`` returns ``None`` on a rank that does not write a summary;
    ``extra`` names the details ``--json`` prints besides the statistics. An existing result is
    reused if it was made with the same command-line arguments, input files, density model,
    device and formfactory code. ``--force`` refines regardless; the route replaces the earlier
    run only once the new one has finished (:class:`~formfactory.refine.run.Run`). The route
    records ``digests``, the SHA-256 of the input files (:func:`input_files`) taken before it
    starts, in the result it writes.

    Args:
        args: The parsed command line, with ``out``, ``force`` and ``json``.
        argv: The command-line arguments, recorded in the result and compared with its record.
        resolve: The run specification of the command, from ``args`` and its input.
        refine: Runs the route with the specification and the digests of the input files, and
            returns its summary.
        extra: Details of the route that ``--json`` prints.

    Raises:
        InputError: ``args.out`` holds a result made with other arguments, input files, density
            model, device or formfactory code, or one that records neither arguments nor input
            files, and ``--force`` is not given.
    """
    result_path = args.out / "result.json"
    if result_path.exists() and not args.force:
        stored = RunSummary.read(result_path)
        changed = _changed_since(args, argv, stored, resolve())
        if changed:
            raise InputError(
                f"{result_path} was made with a different command; it differs in: "
                f"{', '.join(changed)}; --force refines again and overwrites it"
            )
        summary: RunSummary | None = stored
        print(
            f"{result_path} exists with the same arguments, input files, density model, device "
            "and formfactory code (use --force to refine again)",
            file=sys.stderr,
        )
    else:
        summary = refine(resolve(), _digests(args))
    if args.json and summary:
        print(json_text({"run": str(args.out), **summary.brief(*extra)}))
