"""The argument parsers, and the groups of options, flags and help texts the commands share."""

from __future__ import annotations

import argparse
import itertools
import textwrap
from collections.abc import Callable, Sequence
from typing import Any

from formfactory.core.settings import KEYS, KINDS, structure_keys

#: The titles of the groups of options in ``--help``, in the order they are shown, by the name an
#: option gives as its ``group``.
GROUPS = {
    "structure": "structure settings (a flag overrides NAME.formfactory.yaml)",
    "model": "density model and hardware",
    "distributed": "several GPUs (experimental)",
}

#: A ``NAME.formfactory.yaml``, as the help of the structure settings shows it.
_EXAMPLE = """\
  radiation: electron
  fragment:
    - {atoms: [FE_54~1], charge: -1, multiplicity: 6}"""


def structure_settings_epilog() -> str:
    """The end of the help of a command that reads the structure settings from the file alone.

    One line per key of :func:`~formfactory.core.settings.structure_keys`, with the values it
    takes, its default and its help, then an example file.

    Returns:
        The text.
    """
    lines = []
    for name in structure_keys():
        key = KEYS[name]
        if key.several:
            values = "a list, as in the example"
        elif key.choices:
            values = f"{', '.join(key.choices[:-1])} or {key.choices[-1]}"
        else:
            values = KINDS[key.type]
        default = key.default if key.default != () else "none"
        lines.append(
            textwrap.fill(
                f"{name}: {values} (default: {default}); {key.help}",
                79,
                initial_indent="  ",
                subsequent_indent="      ",
                break_on_hyphens=False,
            )
        )
    return "\n".join(
        [
            "NAME.formfactory.yaml beside the structure file gives the settings of the structure, "
            "one key: value line each:",
            *lines,
            "for example:",
            _EXAMPLE,
        ]
    )


def name_stem(name: str) -> str:
    """The file name stem of a structure, given as ``NAME`` or as ``NAME.ins``.

    Args:
        name: The name on the command line.

    Returns:
        ``NAME``.
    """
    return name.removesuffix(".ins")


def add_distributed_flag(parser: Any, writes: str) -> None:
    """Add ``--distributed``, in a group of its own.

    Args:
        parser: The parser of the command.
        writes: What the first process writes.
    """
    parser.add_argument_group(GROUPS["distributed"]).add_argument(
        "--distributed",
        action="store_true",
        help="use several GPUs, one process per GPU started with torchrun: the atoms are split "
        "over the processes (not with partition ri, which every process builds in full) and the "
        f"first process writes {writes}",
    )


def add_model_flags(group: Any) -> None:
    """Add ``--model``, ``--device`` and ``--deterministic`` with the help text of their settings.

    Every flag defaults to ``None`` or ``False`` (not given), and the help text of ``--model``
    and ``--device`` states the default that :meth:`~formfactory.core.settings.Settings.resolve`
    takes.

    Args:
        group: The group of options the flags are listed in.
    """
    for name in ("model", "device"):
        default = f"(default: the setting of this machine, else {KEYS[name].default})"
        group.add_argument(f"--{name}", help=f"{KEYS[name].help} {default}")
    group.add_argument("--deterministic", action="store_true", help=KEYS["deterministic"].help)


class _HelpFormatter(argparse.ArgumentDefaultsHelpFormatter):
    """Append ``(default: X)`` to the help of options that have one, unless the help states it.

    A description or epilog is filled to the terminal width line run by line run: indented
    lines and blank lines are kept as written, the lines between them filled as one paragraph.
    """

    def _fill_text(self, text: str, width: int, indent: str) -> str:
        runs = itertools.groupby(text.splitlines(), key=lambda line: not line[:1].strip())
        return "\n".join(
            "\n".join(indent + line for line in lines)
            if kept
            else super(_HelpFormatter, self)._fill_text(" ".join(lines), width, indent)
            for kept, lines in runs
        )

    def _get_help_string(self, action: argparse.Action) -> str | None:
        unset = (
            action.default is None
            or action.default is False
            or action.default == ""
            or action.default == []
            or action.nargs == 0
        )
        if unset or "default" in (action.help or ""):
            return action.help
        return super()._get_help_string(action)


class Parser(argparse.ArgumentParser):
    """An argument parser, and its subcommand parsers, that show option defaults in ``--help``.

    A ``ConfigAction`` changes the defaults of its parser once it has read its file; the
    command line is then parsed again, so that flags override the file wherever they stand.

    Args:
        *args: Passed to :class:`argparse.ArgumentParser`.
        **kwargs: Passed to :class:`argparse.ArgumentParser`.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        kwargs.setdefault("formatter_class", _HelpFormatter)
        super().__init__(*args, **kwargs)
        self.configured = False

    def parse_known_args(  # type: ignore[override]
        self,
        args: Sequence[str] | None = None,
        namespace: argparse.Namespace | None = None,
    ) -> tuple[argparse.Namespace, list[str]]:
        """Parse the arguments, a second time when a ``--config`` file changed the defaults.

        Args:
            args: The arguments (default ``sys.argv[1:]``).
            namespace: Where to store them.

        Returns:
            The namespace and the arguments no option took.
        """
        parsed = super().parse_known_args(args, namespace)
        if self.configured:
            self.configured = False
            parsed = super().parse_known_args(args, namespace)
            self.configured = False
        return parsed


def needs_subcommand(
    parser: argparse.ArgumentParser,
    names: Sequence[str],
) -> Callable[[argparse.Namespace, Sequence[str]], None]:
    """The handler of a command group that was named without one of its subcommands.

    Args:
        parser: The group's parser.
        names: Its subcommands.

    Returns:
        A handler that ends the command with the usage and the subcommands.
    """

    def handler(args: argparse.Namespace, argv: Sequence[str]) -> None:
        parser.error(f"a subcommand is required: {', '.join(names)}")

    return handler
