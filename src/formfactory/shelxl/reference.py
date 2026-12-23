"""R1 on the reference set of a SHELXL refinement that reads the ``ABIN`` term.

SHELXL holds the reflections with batch number ``-1`` out of the refinement when the ``L.S.`` or
``CGLS`` card ends in ``-1``, and it leaves the ``.fab`` term out of them. The ``R1(Free)`` of its
listing is then that of the spherical atoms on a model refined with the term.
:func:`reference_r1` runs SHELXL once more, for no cycles and with the two sets exchanged, so that
the reference reflections get the term and SHELXL prints their R1 as that of a working set.
"""

from __future__ import annotations

import re
import shutil
import tempfile
from pathlib import Path

from formfactory.core.errors import FormfactoryError
from formfactory.core.textfile import read_text, write_text
from formfactory.shelxl import program
from formfactory.structure.cards import is_int
from formfactory.structure.scan import Card, instruction_cards, rewrite
from formfactory.structure.source import read_source

_R1 = re.compile(r"^ R1 = +([\d.]+) for +(\d+) Fo > 4sig\(Fo\)", re.M)


def holds_out_reference_set(text: str) -> bool:
    """Whether the ``L.S.`` or ``CGLS`` card of ``text`` ends in ``-1``.

    Args:
        text: Instruction or ``.res`` text.

    Returns:
        ``True`` when SHELXL holds the reflections with batch number ``-1`` out.
    """
    return any(
        card.key in ("L.S.", "CGLS") and card.tokens[2:3] == ["-1"]
        for card in instruction_cards(text)
    )


def _zero_cycles(text: str) -> str:
    """``text`` for a run that refines nothing and holds a reference set out, without ``ACTA``."""

    def edit(card: Card) -> list[str] | None:
        if card.key == "ACTA":
            return []
        if card.key in ("L.S.", "CGLS") and is_int(card.tokens[1] if len(card.tokens) > 1 else ""):
            return ["L.S. 0 -1"]
        return None

    return rewrite(text, edit)


def _exchanged(hkl: str) -> tuple[str, int]:
    """An ``HKLF 4`` file with batch number ``-1`` on the working reflections, 1 on the others.

    Returns:
        The text, and the number of lines that had batch number ``-1``.
    """
    lines = hkl.splitlines()
    count = 0
    for k, line in enumerate(lines):
        if not line[:12].replace("0", "").strip():
            break
        reference = line[28:32].strip() == "-1"
        count += reference
        lines[k] = line[:28].ljust(28) + ("   1" if reference else "  -1")
    return "\n".join(lines) + "\n", count


def reference_r1(name: str, options: list[str]) -> tuple[float, int] | None:
    """R1 of the reference reflections of ``<name>.res``, with the term of ``<name>.fab`` on them.

    Args:
        name: The file name stem: ``<name>.res``, ``<name>.hkl`` and ``<name>.fab`` in the
            current directory, as the SHELXL run that read the term left them.
        options: The options that run gave SHELXL; all but ``-t`` are given again.

    Returns:
        SHELXL's R1 over the reference reflections with ``F_o > 4 sigma(F_o)`` and their number;
        ``None`` when ``<name>.res`` holds no reference set out or ``<name>.hkl`` has no batch
        number ``-1``.

    Raises:
        FormfactoryError: SHELXL fails, or its listing has no R1.
    """
    source = read_source(Path(f"{name}.res"))
    exchanged, count = _exchanged(read_text(f"{name}.hkl"))
    if not holds_out_reference_set(source.text) or not count:
        return None
    with tempfile.TemporaryDirectory() as tmp:
        shutil.copy(f"{name}.fab", Path(tmp) / "r.fab")
        write_text(Path(tmp) / "r.hkl", exchanged)
        write_text(Path(tmp) / "r.ins", _zero_cycles(source.resolved))
        program.run_shelxl(
            Path(tmp) / "r.ins",
            Path(tmp) / "shelxl.log",
            args=[option for option in options if not option.startswith("-t")],
        )
        listing = Path(tmp) / "r.lst"
        found = _R1.search(listing.read_text(errors="replace")) if listing.is_file() else None
    if found is None:
        raise FormfactoryError("SHELXL's listing of the reference-set run has no R1")
    return float(found[1]), int(found[2])
