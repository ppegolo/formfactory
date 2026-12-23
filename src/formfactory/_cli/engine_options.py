"""The parsers of the ``refine`` commands, generated from the option table, and ``--config``."""

from __future__ import annotations

import argparse
import tomllib
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from formfactory._cli.parser import GROUPS, Parser
from formfactory.core.errors import InputError
from formfactory.core.settings import KINDS
from formfactory.refine.options import (
    COMMANDS,
    OPTIONS,
    at,
    default,
    parse_option,
    resolve,
)

if TYPE_CHECKING:
    from formfactory.refine.options import EngineSpec
    from formfactory.structure.structure import Structure


def _flag(command: str, name: str) -> dict[str, Any]:
    """The ``add_argument`` keywords of one option of a command.

    Every flag defaults to ``None`` (not given); the resolver supplies the default, which the
    help text states. A flag that takes several values takes every argument up to the next flag,
    so a value it refuses says to give the positional arguments first.
    """
    option = OPTIONS[name]
    text = at(option.help, command)
    fallback = default(name, command)
    kwargs: dict[str, Any] = {"help": argparse.SUPPRESS if option.hidden else text, "default": None}
    if option.type is bool:
        return {**kwargs, "action": "store_true" if fallback is False else "store_false"}
    if name == "config":
        return {**kwargs, "type": option.type, "action": ConfigAction}
    choices = at(option.choices, command)
    if choices is not None:
        kwargs["choices"] = list(choices)
    if option.several == "append":
        kwargs["action"] = _Append
    elif option.several:
        kwargs["nargs"] = "+"
    if at(option.valid, command) is not None or option.several == "+":

        def convert(text: str) -> Any:
            try:
                return parse_option(name, text, command)
            except InputError as err:
                hint = (
                    f"; the values of --{name.replace('_', '-')} run up to the next flag, so "
                    "give the input files and the run directory first"
                    if option.several == "+"
                    else ""
                )
                raise argparse.ArgumentTypeError(f"{err}{hint}") from None

        kwargs["type"] = convert
    elif option.type is not str:
        kwargs["type"] = option.type
    if at(option.metavar, command):
        kwargs["metavar"] = at(option.metavar, command)
    if not (option.hidden or fallback is None or fallback == "" or "default" in text):
        kwargs["help"] = f"{text} (default: {fallback})"
    return kwargs


def option_group(parser: argparse.ArgumentParser, key: str) -> Any:
    """The group of options of ``parser`` that ``GROUPS`` names ``key``.

    The groups of ``GROUPS`` are created together, in their order, the first time one is asked
    for; a group that stays empty is not shown in ``--help``.

    Args:
        parser: The parser.
        key: A key of ``GROUPS``.

    Returns:
        The argument group.
    """
    groups = getattr(parser, "option_groups", None)
    if groups is None:
        groups = {k: parser.add_argument_group(title) for k, title in GROUPS.items()}
        setattr(parser, "option_groups", groups)  # noqa: B010
    return groups[key]


def add_options(parser: argparse.ArgumentParser, command: str) -> None:
    """Add the flags of a command, in the order of ``COMMANDS``, from the option table.

    A flag with a ``group`` is listed in that group of options (``option_group``).

    Args:
        parser: The parser of the command.
        command: A key of ``COMMANDS``.
    """
    for name in COMMANDS[command]:
        group = at(OPTIONS[name].group, command)
        target = option_group(parser, group) if group else parser
        target.add_argument(f"--{name.replace('_', '-')}", dest=name, **_flag(command, name))


class _FromConfig(list):
    """The values a ``--config`` file gives a flag that is given once per value."""


class _Append(argparse._AppendAction):
    """A flag given once per value; the first one given replaces a ``--config`` file's list."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        """Add the value to those of the flag, or replace the file's list with it.

        Args:
            parser: The parser that owns the flag.
            namespace: Where the arguments are stored.
            values: The value given.
            option_string: The flag as written.
        """
        if isinstance(getattr(namespace, self.dest, None), _FromConfig):
            setattr(namespace, self.dest, None)
        super().__call__(parser, namespace, values, option_string)


def resolve_args(
    command: str,
    args: argparse.Namespace,
    path: Path,
    structure: Structure,
) -> EngineSpec:
    """The run specification of a command from its parsed arguments and its input.

    Args:
        command: A key of ``COMMANDS``.
        args: The parsed arguments; a ``--config`` file's values are among them, as flags.
        path: The structure file, whose ``NAME.formfactory.yaml`` gives the structure settings.
        structure: The input model, whose ``CELL`` wavelength the specification takes into
            account.

    Returns:
        The specification.
    """
    given = {name: getattr(args, name, None) for name in COMMANDS[command]}
    return resolve(command, given, structure=path, wavelength=structure.wavelength)


def _config_value(action: argparse.Action, value: Any) -> Any:
    """A value of a ``--config`` file, checked and converted as the flag's text would be.

    Args:
        action: The flag.
        value: The value the TOML file gives.

    Returns:
        The value as the flag gives it.

    Raises:
        TypeError: The value is not of the option's type (an integer, a number, text, true or
            false, or a list of them for a flag that takes several values).
        argparse.ArgumentTypeError: The value is not one of the choices, or fails the option's
            test.
    """
    name = action.dest
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise TypeError(f"{name} = {value!r}: not true or false")
        return value
    several = action.nargs == "+" or isinstance(action, argparse._AppendAction)
    if several and not isinstance(value, list):
        raise TypeError(f"{name} = {value!r}: not a list")
    kind = OPTIONS[name].type
    out = []
    for item in value if several else [value]:
        expected = (int, float) if kind is float else kind if kind in KINDS else str
        if isinstance(item, bool) is not (kind is bool) or not isinstance(item, expected):
            raise TypeError(f"{name} = {item!r}: not {KINDS.get(kind, 'text')}")
        choices = None if action.choices is None else [str(c) for c in action.choices]
        if choices is not None and str(item) not in choices:
            raise argparse.ArgumentTypeError(f"{name} = {item!r}: not one of {', '.join(choices)}")
        out.append(action.type(str(item)) if callable(action.type) else item)
    return out if several else out[0]


class ConfigAction(argparse.Action):
    """``--config FILE``: a TOML file whose keys are options of the parser, as their defaults."""

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: str | Sequence[Any] | None,
        option_string: str | None = None,
    ) -> None:
        """Read the file and make its values the defaults of the parser.

        Args:
            parser: The parser that owns the option.
            namespace: Where the arguments are stored.
            values: The file.
            option_string: The flag as written.
        """
        assert isinstance(values, str | Path)
        path = Path(values)
        try:
            config = tomllib.loads(path.read_text())
        except (OSError, tomllib.TOMLDecodeError) as err:
            parser.error(f"--config {path}: {err}")
        config = {key.replace("-", "_"): value for key, value in config.items()}
        known = {a.dest for a in parser._actions if a.option_strings and a.dest != "help"}
        unknown = sorted(set(config) - known - {self.dest})
        if unknown:
            parser.error(f"--config {path}: unknown option {', '.join(unknown)}")
        for action in parser._actions:
            if action.dest in config and action.dest != self.dest:
                try:
                    config[action.dest] = _config_value(action, config[action.dest])
                    if isinstance(action, _Append):
                        config[action.dest] = _FromConfig(config[action.dest])
                except (TypeError, argparse.ArgumentTypeError) as err:
                    parser.error(f"--config {path}: {err}")
        parser.set_defaults(**config)
        for action in parser._actions:
            if action.dest in config:
                action.required = False
        setattr(namespace, self.dest, path)
        assert isinstance(parser, Parser)
        parser.configured = True
