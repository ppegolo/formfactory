"""Parsers of single commands for the ``argparse_cli`` blocks of the command-line reference."""

from argparse import ArgumentParser, _SubParsersAction
from functools import partial

from formfactory._cli.cli import build_parser

COMMANDS = {
    "fab": "fab",
    "tsc": "tsc",
    "configure": "configure",
    "fetch_model": "fetch-model",
    "refine_kinematical": "refine kinematical",
    "refine_dynamical": "refine dynamical",
    "refine_prepare_cif": "refine prepare cif",
    "refine_report": "refine report",
    "refine_map": "refine map",
}


def _command(path: str) -> ArgumentParser:
    parser = build_parser()
    for name in path.split():
        action = next(a for a in parser._actions if isinstance(a, _SubParsersAction))
        parser = action.choices[name]
    return parser


for _attr, _path in COMMANDS.items():
    globals()[_attr] = partial(_command, _path)
