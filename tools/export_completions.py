"""Write the shell completions of ``formfactory`` and ``formfactory-shelxl`` into ``completions/``.

The completions are generated with shtab from the argparse parsers of the two commands. The wheel
installs the files into ``share/bash-completion/completions``, ``share/zsh/site-functions`` and
``share/fish/vendor_completions.d`` of the environment (``wheel.force-include`` in
``pyproject.toml``). ``tests/test_development_scripts.py`` fails when they no longer match the
parsers.

Usage: ``python tools/export_completions.py`` (needs shtab, in the ``dev`` group).
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import shtab

from formfactory._cli.cli import build_parser
from formfactory._cli.dropin import _parser as dropin_parser
from formfactory.model.fetch import MODEL_FILES
from formfactory.refine.options import OPTIONS

OUT = Path(__file__).resolve().parents[1] / "completions"
#: File name of the completion of a command, for each shell
NAMES = {"bash": "{}", "zsh": "_{}", "fish": "{}.fish"}


def with_completions(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    """Annotate a parser used only for completion, leaving CLI validation unchanged."""
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                with_completions(sub)
        elif action.dest == "device":
            action.choices = ("auto", "cpu", "cuda", "mps")
        elif parser.prog == "formfactory fetch-model" and action.dest == "name":
            action.choices = tuple(MODEL_FILES)
        elif (
            action.type is Path
            or action.dest in {"model", "shelxl", "name", "structure", "output"}
            or (action.dest in OPTIONS and OPTIONS[action.dest].file)
        ):
            action.complete = shtab.FILE  # type: ignore[attr-defined]
    return parser


def _zsh_commands(text: str) -> str:
    """Remove the spurious entry for 'prepare cif' directly under 'refine'."""
    start = text.index("_shtab_formfactory_refine_commands()")
    end = text.index("_shtab_formfactory_refine_prepare_commands()", start)
    commands = re.sub(r"^    cif:.*\n", "", text[start:end], flags=re.MULTILINE)
    text = text[:start] + commands + text[end:]
    return re.sub(r"^ +cif\) .*_formfactory_refine_cif_options ;;\n", "", text, flags=re.MULTILINE)


def scripts() -> dict[Path, str]:
    """The completion scripts, by path relative to ``completions/``."""
    out = {}
    for parser in (with_completions(build_parser()), with_completions(dropin_parser())):
        for shell, name in NAMES.items():
            text = shtab.complete(parser, shell)
            if shell == "zsh" and parser.prog == "formfactory":
                text = _zsh_commands(text)
            out[Path(shell) / name.format(parser.prog)] = text
    return out


def main() -> None:
    """Write the completion scripts."""
    for path, text in scripts().items():
        (OUT / path).parent.mkdir(parents=True, exist_ok=True)
        (OUT / path).write_text(text, encoding="utf-8", newline="\n")
        print(f"wrote {OUT / path}")


if __name__ == "__main__":
    main()
