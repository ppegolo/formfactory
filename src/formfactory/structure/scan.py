"""The SHELX line scanner: logical lines and the RESI, PART, AFIX and FRAG state.

Every reader and editor of ``.ins``/``.res`` text goes through ``lines``, which joins the
continuation lines (a trailing ``=``) and tracks the state the cards set, so that none of them
re-implements either. ``rewrite`` is the editing side: it replaces the physical lines of some
logical lines and keeps every other line byte for byte.
"""

from __future__ import annotations

import functools
import re
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path

from formfactory.core.errors import InputError
from formfactory.core.textfile import read_text
from formfactory.structure.cards import number

#: every SHELXL instruction name; SHELXL reads a line that starts with none of them as an atom
SHELX_CARDS = {
    "TITL",
    "CELL",
    "ZERR",
    "LATT",
    "SYMM",
    "SFAC",
    "DISP",
    "UNIT",
    "L.S.",
    "CGLS",
    "PLAN",
    "SIZE",
    "TEMP",
    "CONF",
    "BOND",
    "MORE",
    "LIST",
    "WGHT",
    "FVAR",
    "ACTA",
    "FMAP",
    "ANIS",
    "SADI",
    "DFIX",
    "DANG",
    "ISOR",
    "RIGU",
    "DELU",
    "SIMU",
    "EADP",
    "EXYZ",
    "AFIX",
    "HFIX",
    "EQIV",
    "OMIT",
    "SHEL",
    "TWIN",
    "BASF",
    "EXTI",
    "SWAT",
    "MERG",
    "SUMP",
    "FREE",
    "BIND",
    "FLAT",
    "CHIV",
    "NCSY",
    "DEFS",
    "SAME",
    "BUMP",
    "STIR",
    "ABIN",
    "ANSR",
    "NEUT",
    "WPDB",
    "HTAB",
    "MPLA",
    "RTAB",
    "GRID",
    "MOLE",
    "SPEC",
    "LAUE",
    "REM",
    "PART",
    "HKLF",
    "END",
    "RESI",
    "XNPD",
    "DAMP",
    "WIGL",
    "SLIM",
    "PRIG",
    "MOVE",
    "BLOC",
    "FRAG",
    "FEND",
    "CONN",
    "LONE",
    "ANSC",
    "BEDE",
    "EGEN",
    "TWST",
    "DIRE",
    "PAIR",
    "TDS",
}

#: the instructions SHELXL refuses in an include file; it refuses atoms there too
NOT_IN_INCLUDES = {
    "AFIX",
    "ANIS",
    "BASF",
    "EXTI",
    "FVAR",
    "HFIX",
    "MOVE",
    "PART",
    "RESI",
    "SWAT",
    "WGHT",
}


def residue_key(fields: list[str]) -> str:
    """Build the ``Atom.residue`` key of a ``RESI`` card from its tokens after ``RESI``.

    ``CLASS_NUMBER`` whichever order SHELX was given them in (``RESI 201 GLN`` and
    ``RESI GLN 201`` are the same residue), an alias (``A:1``) appended.

    Args:
        fields: The tokens after ``RESI``.

    Returns:
        The key; ``""`` for a bare ``RESI`` or residue 0.
    """
    number = next((f for f in fields if f.lstrip("-").isdigit()), None)
    klass = next((f for f in fields if not f.lstrip("-").isdigit() and ":" not in f), None)
    rest = [f for f in fields if f not in (number, klass)]
    if number in (None, "0") and klass is None:
        return ""
    return "_".join(f for f in (klass, number, *rest) if f)


def _is_atom_line(tokens: list[str]) -> bool:
    """Whether SHELXL reads a logical line as an atom: it names no instruction and no file."""
    return (
        bool(tokens)
        and not tokens[0].startswith("+")
        and tokens[0].upper().split("_", 1)[0] not in SHELX_CARDS
    )


@dataclass(frozen=True)
class Card:
    """One logical SHELX line: an instruction or an atom, its continuation lines joined.

    The state fields (``residue``, ``part``, ``afix``, ``frag``, ``part_sof``) are those in force
    once the line has been read: an atom carries the ``RESI``/``PART``/``AFIX`` before it, and a
    ``PART`` card the part it opens.
    """

    raw: tuple[str, ...]  # the physical lines, continuations included
    first: int  # index of the first physical line
    tokens: list[str]  # the joined line split on whitespace, ``!`` comments cut
    key: str  # upper-case first token without its residue scope; "" for a blank line
    scope: str  # the residue scope of ``SIMU_ALA``: ``"ALA"``; "" without one
    residue: str  # ``Atom.residue`` key of the RESI block
    part: int  # PART number, absolute: the sign only matters to SHELXL's connectivity
    afix: int  # AFIX code, 0 for none
    frag: bool  # between FRAG and FEND, where atom lines are fragment coordinates
    is_atom: bool  # SHELXL reads the line as an atom, whether or not inside a FRAG
    negative_part: bool = False  # the PART number in force is negative
    part_sof: float | None = None  # the sof of the PART in force, which replaces the atoms' own

    @property
    def last(self) -> int:
        """Index of the last physical line."""
        return self.first + len(self.raw) - 1

    @property
    def indented(self) -> bool:
        """Whether the line starts with a blank, which SHELXL reads as a comment."""
        return self.raw[0][:1] in (" ", "\t")

    @property
    def instruction(self) -> bool:
        """Whether SHELXL reads the line as an instruction (not blank, indented or an atom)."""
        return bool(self.key) and not self.indented and not self.is_atom


def _conf_echo(physical: list[str]) -> set[int]:
    """Indices of the two un-prefixed lines SHELXL writes after ``CONF``, when a file has them."""
    echo: set[int] = set()
    for i, line in enumerate(physical):
        tokens = line.split()
        if not tokens or tokens[0].upper() != "CONF" or line[0] in " \t":
            continue
        following = [
            j
            for j in range(i + 1, len(physical))
            if physical[j].strip() and physical[j][0] not in " \t"
        ][:2]
        if len(following) == 2 and re.match(
            r"created by SHELXL", physical[following[1]], re.IGNORECASE
        ):
            echo.update(following)
    return echo


def lines(text: str, *, past_end: bool = False) -> Iterator[Card]:
    """The logical lines of SHELX text, with the state the cards set.

    Reading stops after the ``HKLF`` or ``END`` card, as SHELXL's does. An indented line is a
    comment, as are the two un-prefixed lines SHELXL writes after ``CONF`` (the project name and
    ``created by SHELXL ...``): their key is ``REM``, they set no state, and a comment ending in
    ``=`` continues only into indented lines, which SHELXL reads as comments too.

    Args:
        text: The ``.ins``/``.res`` contents.
        past_end: Read on past ``HKLF``/``END``.

    Yields:
        A ``Card`` per logical line, blank lines included.
    """
    physical = text.splitlines()
    echo = _conf_echo(physical)
    residue, part, afix, frag = "", 0, 0, False
    negative, sof = False, None
    i = 0
    while i < len(physical):
        first = i
        block = [physical[i]]
        body = [block[0].split("!", 1)[0].rstrip()]
        indented = block[0][:1] in (" ", "\t") and bool(body[0].strip())
        comment = indented or block[0][:3].upper() == "REM" or first in echo
        while (
            body[-1].endswith("=")
            and i + 1 < len(physical)
            and not (comment and physical[i + 1][:1] not in (" ", "\t"))
        ):
            i += 1
            block.append(physical[i])
            body.append(physical[i].split("!", 1)[0].rstrip())
        i += 1
        body[:-1] = [b.removesuffix("=") for b in body[:-1]]
        tokens = " ".join(body).split()
        key = tokens[0].upper() if tokens else ""
        name, _, scope = key.partition("_")
        if comment:
            name = "REM"
        if name == "RESI":
            residue = residue_key(tokens[1:])
        elif name == "PART":
            n = int(number(tokens, 1, "part number")) if len(tokens) > 1 else 0
            part, negative = abs(n), n < 0
            sof = number(tokens, 2, "sof") if len(tokens) > 2 else None
        elif name == "AFIX":
            afix = int(number(tokens, 1, "code")) if len(tokens) > 1 else 0
        elif name in ("FRAG", "FEND"):
            frag = name == "FRAG"
        yield Card(
            tuple(block),
            first,
            tokens,
            name,
            scope,
            residue,
            part,
            afix,
            frag,
            _is_atom_line(tokens) and not comment,
            negative,
            sof,
        )
        if name in ("HKLF", "END") and not past_end:
            return


def rewrite(text: str, edit: Callable[[Card], list[str] | None]) -> str:
    """``text`` with the logical lines ``edit`` replaces; what follows ``HKLF``/``END`` is kept.

    Args:
        text: The ``.ins``/``.res`` contents.
        edit: Called on every card in file order; returns the physical lines that replace it
            (none to delete it), or ``None`` to keep it.

    Returns:
        The edited text, ending in a newline if ``text`` does; the lines not replaced are the
        input's own.
    """
    out: list[str] = []
    done = 0
    for card in lines(text):
        new = edit(card)
        out += card.raw if new is None else new
        done = card.last + 1
    out += text.splitlines()[done:]
    return "\n".join(out) + ("\n" if text.endswith("\n") else "")


@functools.lru_cache(maxsize=8)
def instruction_cards(text: str) -> tuple[Card, ...]:
    """The instruction cards of SHELX text up to ``HKLF``/``END``, without atoms and comments.

    Args:
        text: The ``.ins``/``.res`` contents.

    Returns:
        The cards in file order, the ``HKLF``/``END`` card last.
    """
    return tuple(card for card in lines(text) if card.instruction)


def _included_name(base: Path, name: str) -> str | None:
    """The file ``+name`` pulls in from ``base``: ``name``, else ``name.rests``, else ``None``."""
    return next((c for c in (name, f"{name}.rests") if (base / c).is_file()), None)


def _expand(
    text: str, path: Path, found: list[tuple[str, str | None]], within: tuple[str, ...]
) -> list[tuple[str, bool]]:
    """The lines of ``text`` with those of its include files in place, each with whether it is one.

    Every include line met adds ``(name, file)`` to ``found``, ``file`` ``None`` when it is not
    next to ``path``, in which case the line is kept.
    """
    out = []
    for line in text.splitlines():
        double = line.startswith("++")
        tokens = line[2 if double else 1 :].split() if line.startswith("+") else []
        if not tokens:
            out.append((line, bool(within)))
            continue
        name = tokens[0]
        if double and within:
            raise InputError(
                f"{within[-1]} includes ++{name}, which SHELXL refuses in an include file"
            )
        file = _included_name(path.parent, name)
        found.append((name, file))
        if file is None:
            out.append((line, bool(within)))
            continue
        if file in within:
            raise InputError(f"{file} includes itself")
        included = read_text(path.parent / file)
        for card in lines(included, past_end=True):
            if card.is_atom and not card.frag or card.instruction and card.key in NOT_IN_INCLUDES:
                raise InputError(
                    f"{file} holds {card.tokens[0]}, which SHELXL refuses in an include file"
                )
        out += _expand(included, path, found, (*within, file))
    return out


def expand_includes(text: str, path: str | Path) -> list[tuple[str, bool]]:
    """Follow SHELX ``+name`` and ``++name`` include lines, as SHELXL does when it reads the file.

    A refined protein usually keeps its restraints in a file pulled in this way, which a parser
    that only sees the instruction text would silently miss. As for SHELXL, the ``+`` must be in
    the first column, an include file may include further files with ``+name`` but not with
    ``++name``, and every file is looked up next to ``path``. An include that is not found keeps
    its line; an include file that holds an atom or an instruction SHELXL refuses there
    (``NOT_IN_INCLUDES``), includes itself or uses ``++name`` is refused (``InputError``).

    Args:
        text: The ``.res``/``.ins`` contents.
        path: The file ``text`` was read from; includes are looked up next to it.

    Returns:
        The lines of ``text`` with every included file's lines in place of its include line,
        each with whether it comes from an included file.
    """
    return _expand(text, Path(path), [], ())


def resolve_includes(text: str, path: str | Path) -> str:
    """``text`` with its include files in place, as :func:`expand_includes` follows them.

    Args:
        text: The ``.res``/``.ins`` contents.
        path: The file ``text`` was read from; includes are looked up next to it.

    Returns:
        The text with every included file's contents in place of its include line.
    """
    return "\n".join(line for line, _ in expand_includes(text, path))


def includes(text: str, path: str | Path) -> list[tuple[str, str | None]]:
    """Every include line of ``text``, those of its include files followed.

    An include that :func:`expand_includes` refuses raises its ``InputError``.

    Args:
        text: The ``.res``/``.ins`` contents.
        path: The file ``text`` was read from; includes are looked up next to it.

    Returns:
        ``(name, file)`` per include line in file order, ``file`` the name of the file it pulls
        in next to ``path`` (``name`` or ``name.rests``), ``None`` when there is none.
    """
    found: list[tuple[str, str | None]] = []
    _expand(text, Path(path), found, ())
    return found


def check_includes(text: str, path: str | Path) -> None:
    """Refuse an include SHELXL would not find.

    Args:
        text: The ``.res``/``.ins`` contents.
        path: The file ``text`` was read from; includes are looked up next to it.

    Raises:
        InputError: An included file is not found next to ``path``, which stops SHELXL, or an
            include that :func:`expand_includes` refuses.
    """
    path = Path(path)
    if missing := next((n for n, file in includes(text, path) if file is None), None):
        raise InputError(f"{path.name} includes {missing}, which is not in {path.parent}")
