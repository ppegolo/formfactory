"""SHELX instruction (.ins/.res) and reflection (.hkl) files.

The cell, the lattice and symmetry cards, free variables, ``ZERR``, the ``AFIX`` cards and every
atom with its fractional coordinates, occupancy, PART membership, displacement parameters and
``AFIX`` code are decoded; the ``SFAC``, ``DISP``, ``TWIN``, ``BASF`` and ``HKLF`` cards are kept
as written, for the routes that read them (:data:`DECODED`).
The other cards are kept as their tokens in
:attr:`~formfactory.structure.structure.Structure.undecoded`.
"""

from __future__ import annotations

import re
from pathlib import Path

import numpy as np

from formfactory.core.errors import InputError
from formfactory.core.textfile import read_text
from formfactory.structure import scan as _scan
from formfactory.structure.cards import is_float, is_int, number
from formfactory.structure.cell import Cell
from formfactory.structure.constants import DEFAULT_UISO
from formfactory.structure.reflections import Reflections, given_hkl
from formfactory.structure.structure import (
    Afix,
    Atom,
    Instruction,
    Structure,
    code_parts,
    unreadable,
)
from formfactory.structure.symmetry import CENTRING, SymOps

# hydrogens one "AFIX mn" places, by m; a further atom needs an AFIX card first
_AFIX_HYDROGENS = {1: 1, 2: 2, 3: 3, 4: 1, 8: 1, 9: 2, 12: 6, 13: 3, 14: 1, 15: 1, 16: 1}
_ANISO = ("U11", "U22", "U33", "U23", "U13", "U12")
#: the cards the reader decodes or keeps as written; every other instruction is an ``Instruction``
DECODED = {
    "CELL",
    "LATT",
    "SYMM",
    "SFAC",
    "DISP",
    "FVAR",
    "ZERR",
    "TWIN",
    "BASF",
    "RESI",
    "PART",
    "AFIX",
    "HKLF",
    "REM",
    "END",
}
# a number in exponent notation, which SHELXL splits at the "e" ("EXTI 5.8e-05" is EXTI 5.8)
# or refuses
_EXPONENT = re.compile(r"[-+]?(\d+\.?\d*|\.\d+)[eE][-+]?\d+")


def _check_occupancy(label: str, code: float, free_variables: list[float]) -> None:
    """Refuse a SHELX occupancy code that SHELXL refuses (overall scale first in ``FVAR``).

    With ``(m, p) = code_parts(code)``, the occupancy is ``code`` for ``m = 0``, ``p·fv(m)`` for
    ``m > 0`` and ``p·(fv(-m) - 1)`` for ``m < 0``, with ``fv(1) = 1``
    (:func:`~formfactory.structure.structure.occupancy_terms`).

    Raises:
        InputError: The occupancy is negative, or a free variable ``FVAR`` lacks.
    """
    m, p = code_parts(code)
    occupancy = code
    if m != 0:
        fv = 1.0 if abs(m) == 1 else _free_variable(abs(m), free_variables)
        occupancy = p * (fv if m > 0 else fv - 1.0)
    if occupancy < 0:
        raise InputError(
            f"atom {label}: occupancy code {code:g} is a negative occupancy "
            f"({occupancy:g}), which SHELXL refuses"
        )


def _free_variable(m: int, free_variables: list[float]) -> float:
    """The value of ``FVAR`` ``m`` (1-based); an ``InputError`` when the card does not list it."""
    if m > len(free_variables):
        raise InputError(f"free variable {m} is used but FVAR lists {len(free_variables)}")
    return free_variables[m - 1]


def _split_code(value: float, free_variables: list[float]) -> tuple[float, int]:
    """Split a coordinate or displacement parameter written ``10 m + a`` into ``(value, m)``.

    ``m`` is 0 for a refined value (``|value| < 5``), +-1 for one held at ``a`` (SHELX writes
    -0.4 held as 9.6, Olex2 as -10.4) and larger for a free variable, whose value is
    ``a fv(m)``.

    Raises:
        InputError: A negative code on a free variable, or a free variable ``FVAR`` lacks.
    """
    m, a = code_parts(value)
    if m == 0:
        return value, 0
    if abs(m) == 1:
        return a, m
    if m < 0:
        raise InputError(
            f"{value}: a negative free-variable code on a coordinate or "
            "displacement parameter is not supported"
        )
    return a * _free_variable(m, free_variables), m


def _zerr(tokens: tuple[str, ...]) -> tuple[float, ...]:
    """The cell esds of a ``ZERR Z esd(a) ... esd(gamma)`` card, zeros when one is not a number."""
    try:
        return tuple(float(t) for t in tokens[2:8])
    except ValueError:
        return (0.0,) * 6


def _refuse_exponent(card: _scan.Card) -> None:
    """Refuse an instruction with a number in exponent notation, which SHELXL misreads or refuses.

    Raises:
        InputError: A field after the first of an instruction or atom line is such a number.
    """
    if card.key not in ("", "REM", "TITL") and (
        number := next((t for t in card.tokens[1:] if _EXPONENT.fullmatch(t)), None)
    ):
        raise InputError(
            f"{card.tokens[0]} has {number} in exponent notation, which SHELXL "
            "does not read as that number; write it in fixed notation"
        )


class _Afix:
    """The riding and rigid-group state that the ``AFIX`` cards read so far leave in force.

    ``pivot`` is the atom the next atoms ride on, ``placed`` the number of atoms read since the
    last ``AFIX`` card, ``group`` the pivot of the open rigid group, ``opens`` whether the next
    atom with ``n`` in (5, 6, 9) is the pivot of a new group, and ``d`` the distance of the last
    ``AFIX`` card; atoms are indices into the atoms read so far.
    """

    def __init__(self) -> None:
        self.pivot: int | None = None
        self.placed = 0
        self.group: int | None = None
        self.opens = False
        self.d: float | None = None

    def card(self, card: _scan.Card, atoms: list[Atom]) -> Afix:
        """Read an ``AFIX`` card; the group it ends is checked first.

        Args:
            card: The ``AFIX`` card.
            atoms: The atoms read so far.

        Returns:
            The card's ``AFIX`` record.

        Raises:
            InputError: The rigid group it ends has the wrong number of atoms, or ``n = 5``
                follows no rigid group.
        """
        # SHELX: the atoms after "AFIX mn" (n != 0) ride on the last atom before the card that is
        # not itself riding ("AFIX 3 / H22 / AFIX 3 / H23" puts both on the parent)
        self.pivot, self.placed = None, 0
        self.d = number(card.tokens, 2, "distance") if len(card.tokens) > 2 else None
        m, n = divmod(card.afix, 10)
        if n in (0, 6, 9):
            self.close(atoms)
            self.group, self.opens = None, n != 0
        elif n == 5 and self.group is None:
            raise InputError(
                f"AFIX {card.afix} continues no rigid group (an AFIX 0, or "
                "no AFIX with n = 6 or 9, before it)"
            )
        elif n != 5:
            self.pivot = next(
                (i for i in range(len(atoms) - 1, -1, -1) if atoms[i].pivot is None), None
            )
        return Afix(m, n, self.d, tuple(card.tokens[3:]))

    def atom(self, card: _scan.Card, atoms: list[Atom]) -> tuple[int | None, int | None]:
        """Place the atom of an atom line in the riding and rigid groups.

        Args:
            card: The atom line.
            atoms: The atoms read so far, to which the atom is appended next.

        Returns:
            ``(pivot, group)`` of the atom, ``Atom.pivot`` and ``Atom.group``.

        Raises:
            InputError: The ``AFIX`` card in force has placed all its hydrogens.
        """
        if self.placed == _AFIX_HYDROGENS.get(card.afix // 10):
            raise InputError(
                f"missing AFIX 0 (or other AFIX) before atom {card.tokens[0]}: "
                f"AFIX {card.afix} places {self.placed} hydrogens (SHELXL stops too)"
            )
        self.placed += 1
        if card.afix % 10 not in (5, 6, 9):
            return self.pivot, None
        if self.opens:
            self.group, self.opens = len(atoms), False
        return self.pivot, self.group

    def close(self, atoms: list[Atom]) -> None:
        """Check the open rigid group fitted to a regular pentagon or hexagon, if any.

        Args:
            atoms: The atoms read so far.

        Raises:
            InputError: Its number of atoms other than hydrogen is not 5 or 6, as ``m`` says.
        """
        if self.group is None or atoms[self.group].afix_m not in (5, 6):
            return
        first = atoms[self.group]
        heavy = [
            a.label for a in atoms[self.group :] if a.group == self.group and a.atomic_number != 1
        ]
        if len(heavy) != first.afix_m:
            raise InputError(
                f"AFIX {10 * first.afix_m + first.afix_n} on {first.label} fits "
                f"{first.afix_m} atoms other than hydrogen, the group has "
                f"{len(heavy)} ({' '.join(heavy)}); is an AFIX 0 missing or "
                "misplaced?"
            )


def _atom(
    card: _scan.Card,
    sfac: list[str],
    fvar: list[float],
    *,
    pivot: int | None,
    group: int | None,
    afix_d: float | None,
) -> Atom:
    """The atom of an atom line, given the ``SFAC``, ``FVAR`` and ``AFIX`` cards read so far.

    Missing ``sof`` and ``U`` take SHELXL's defaults (11 and :data:`DEFAULT_UISO`), and the ``sof``
    of the ``PART`` in force replaces the atom's own. As in SHELXL, the line holds three to six
    numbers after the scattering factor number (one beyond ``U`` is ignored), or ten, or seven
    on a Q peak (``sof``, ``U`` and the peak height).

    Raises:
        InputError: The line is not an atom of that form, names a scattering factor ``SFAC``
            does not list, or has a code that names a free variable ``FVAR`` lacks or a negative
            occupancy.
    """
    tokens = card.tokens
    count = len(tokens) - 2
    if not (3 <= count <= 6 or count == 10 or count == 7 and tokens[0].upper().startswith("Q")):
        raise InputError(
            unreadable(
                tokens,
                f"{tokens[0]} is not an instruction, and an atom has "
                "a scattering factor number and then 3 to 6 numbers or 10, "
                f"not {max(count, 0)}",
            )
        )
    if not sfac:
        raise InputError(unreadable(tokens, "an atom before any SFAC card"))
    if not is_int(tokens[1]) or not 1 <= int(tokens[1]) <= len(sfac):
        raise InputError(
            unreadable(
                tokens,
                f"scattering factor {tokens[1]} is not one of the "
                f"{len(sfac)} that SFAC lists before it ({' '.join(sfac)})",
            )
        )
    names = ("x", "y", "z", "sof", *(_ANISO if count == 10 else ("U", "number after U")))
    values = [number(tokens, i + 2, names[min(i, len(names) - 1)]) for i in range(count)]
    values += [11.0, DEFAULT_UISO][count - 3 :]
    if card.part_sof is not None:
        values[3] = card.part_sof
    aniso = None
    uiso = None
    # A fixed parameter is written as 10 + value (SHELX: -0.4 held is 9.6; Olex2 writes the same
    # as -10.4). No physical U or coordinate reaches 5, so |v| >= 5 marks a code.
    coordinates = [_split_code(v, fvar) for v in values[:3]]
    adp_values = [_split_code(v, fvar) for v in values[4 : 10 if count == 10 else 5]]
    adps = [a for a, _ in adp_values]
    if count == 10:
        u11, u22, u33, u23, u13, u12 = adps
        aniso = np.array([[u11, u12, u13], [u12, u22, u23], [u13, u23, u33]])
    else:
        uiso = adps[0]
    _check_occupancy(tokens[0], values[3], fvar)
    return Atom(
        label=tokens[0],
        element=sfac[int(tokens[1]) - 1],
        frac=np.array([a for a, _ in coordinates]),
        part=card.part,
        aniso=aniso,
        uiso=uiso,
        occupancy_code=values[3],
        residue=card.residue,
        frac_code=tuple(m for _, m in coordinates),
        adp_code=tuple(m for _, m in adp_values),
        afix_m=card.afix // 10,
        afix_n=card.afix % 10,
        pivot=pivot,
        group=group,
        afix_d=afix_d,
        negative_part=card.negative_part,
    )


def read_shelx(path: str | Path) -> Structure:
    """Parse a ``.ins``/``.res`` file into a :class:`~formfactory.structure.structure.Structure`.

    Args:
        path: Path to the file.

    Returns:
        The parsed model, as :func:`formfactory.structure.shelx.parse_shelx` reads it.
    """
    return parse_shelx(read_text(path), path)


def parse_shelx(text: str, path: str | Path | None = None) -> Structure:
    """Parse ``.ins``/``.res`` text into a :class:`~formfactory.structure.structure.Structure`.

    Args:
        text: The instruction file's contents.
        path: Where the text was read from, which ``+name`` includes are looked up against.

    Returns:
        The parsed model.

    The atoms after ``AFIX mn`` with ``n = 6`` or ``9`` form a rigid group whose first atom is
    its pivot (``Atom.group``) until ``AFIX 0`` or the next ``AFIX`` with ``n = 6`` or ``9``;
    ``n = 5`` continues the group after the riding hydrogens of an interposed ``AFIX`` card. The
    atoms after any other ``AFIX mn`` with ``n != 0`` ride (``Atom.pivot``) on the last atom
    before the card that does not ride itself, which may be an atom of a rigid group.
    The ``sof`` of a ``PART n sof`` card replaces that of every atom up to the next ``PART``.
    As in SHELXL, two atoms of one residue and one ``PART`` may not share a name.
    ``zerr`` holds the values of the first ``ZERR`` card.

    Raises:
        InputError: A card SHELXL refuses or that cannot be read, a name given to two atoms,
            or no ``CELL`` card; the
            message names the file ``path``.
    """
    cell = None
    wavelength = None
    latt = 1
    symops: list[str] = []
    sfac: list[str] = []
    fvar: list[float] = []
    atoms: list[Atom] = []
    names: set[tuple[str, str, int]] = set()
    cards: dict[str, list[tuple[str, ...]]] = {
        key: [] for key in ("SFAC", "DISP", "TWIN", "BASF", "ZERR", "HKLF")
    }
    afix_cards: list[Afix] = []
    undecoded: list[Instruction] = []
    afix = _Afix()
    try:
        expanded = _scan.expand_includes(text, path or ".")
        for card in _scan.lines("\n".join(line for line, _ in expanded)):
            key, tokens = card.key, card.tokens
            _refuse_exponent(card)
            if card.instruction and key not in DECODED:
                undecoded.append(
                    Instruction(key, card.scope, tuple(tokens), expanded[card.first][1])
                )
            if key in cards:
                cards[key].append(tuple(tokens))
            if key == "CELL":
                wavelength, *parameters = (
                    number(tokens, i, name)
                    for i, name in enumerate(
                        ("wavelength", "a", "b", "c", "alpha", "beta", "gamma"), 1
                    )
                )
                cell = Cell.from_parameters(*parameters)
            elif key == "LATT":
                latt = int(number(tokens, 1, "lattice type"))
            elif key == "SYMM":
                symops.append("".join(tokens[1:]))
            elif key == "SFAC":
                sfac += [t for t in tokens[1:] if not is_float(t)]
            elif key == "FVAR":
                fvar += [number(tokens, i, "free variable") for i in range(1, len(tokens))]
            elif key == "AFIX":
                afix_cards.append(afix.card(card, atoms))
            elif card.is_atom and not card.frag:
                name = (tokens[0].upper(), card.residue, card.part)
                if name in names:
                    raise InputError(
                        f"two atoms named {tokens[0]} in PART {card.part}"
                        + (f" of residue {card.residue}" if card.residue else "")
                        + ", which SHELXL refuses"
                    )
                names.add(name)
                pivot, group = afix.atom(card, atoms)
                atoms.append(_atom(card, sfac, fvar, pivot=pivot, group=group, afix_d=afix.d))
        afix.close(atoms)
        if cell is None:
            raise InputError("no CELL card")
        if abs(latt) not in CENTRING:
            raise InputError(f"LATT {latt} is not a lattice type (1 to 7, or negative)")
        operations = SymOps.from_shelx(latt, symops)
    except InputError as err:
        if not path:
            raise
        raise InputError(f"{Path(path).name}: {err}") from None
    return Structure(
        cell=cell,
        operations=operations,
        atoms=tuple(atoms),
        sfac=tuple(sfac),
        wavelength=wavelength,
        fvar=tuple(fvar),
        sfac_cards=tuple(cards["SFAC"]),
        disp_cards=tuple(cards["DISP"]),
        twin=tuple(cards["TWIN"]),
        basf=tuple(cards["BASF"]),
        hklf=cards["HKLF"][-1] if cards["HKLF"] else (),
        afix=tuple(afix_cards),
        zerr=_zerr(cards["ZERR"][0]) if cards["ZERR"] else (0.0,) * 6,
        undecoded=tuple(undecoded),
    )


def _f8(value: float) -> str:
    """An 8-character SHELX field: two decimals, fewer when the value would overflow them.

    Raises:
        InputError: The value is not finite or does not fit eight characters.
    """
    if not np.isfinite(value):
        raise InputError(f"cannot write {value} to an hkl file")
    for decimals in (2, 1, 0):
        field = f"{value:8.{decimals}f}"
        if len(field) == 8:
            return field
    raise InputError(f"{value} does not fit an 8-character hkl field; rescale the data")


def hkl_scale(intensity: np.ndarray, sigma: np.ndarray) -> float:
    """The factor ``rescale_for_hkl`` multiplies the intensities and their uncertainties by.

    Args:
        intensity: Intensity or ``F^2`` values, ``(n,)``.
        sigma: Standard uncertainties of ``intensity``, ``(n,)``.

    Returns:
        The factor, 1 for data of ordinary scale.
    """
    largest = max(np.abs(intensity).max(initial=0), np.abs(sigma).max(initial=0))
    positive = sigma[sigma > 0]
    if largest > 99000:
        return float(99000 / largest)
    if positive.size and positive.min() < 0.1:
        return float(min(99000 / largest, 1 / positive.min()))
    return 1.0


def rescale_for_hkl(intensity: np.ndarray, sigma: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scale intensities and their uncertainties to the precision of an ``HKLF 4`` field.

    A smallest positive uncertainty below 0.1 has fewer than two significant digits in two
    decimals (and is zero below 0.005), so the data are scaled up to make it 1, as far as the
    largest magnitude of either array stays within 99000. The largest is scaled down to 99000
    when it exceeds that. The data of ordinary scale are left alone, since the refined scale
    factor, which the common factor divides, is stored with a fixed number of digits. The
    refined scale factor absorbs the common factor.

    Args:
        intensity: Intensity or ``F^2`` values, ``(n,)``.
        sigma: Standard uncertainties of ``intensity``, ``(n,)``.

    Returns:
        ``(intensity, sigma)``, unchanged when the largest magnitude of either is at most 99000
        and every positive uncertainty is at least 0.1.
    """
    scale = hkl_scale(intensity, sigma)
    if scale == 1.0:
        return intensity, sigma
    return intensity * scale, sigma * scale


def write_hkl(
    path: str | Path,
    hkl: np.ndarray,
    intensity: np.ndarray,
    sigma: np.ndarray,
    batch: np.ndarray | None = None,
) -> None:
    """Write a zero-terminated SHELX ``HKLF 4`` file (``3I4, 2F8``, optional ``I4`` batch).

    SHELXL uses fixed-width fields. Large intensities may lose decimal places,
    and positive uncertainties below 0.01 are written as 0.01. Rescale small
    intensities and uncertainties together before writing to avoid this rounding.

    Args:
        path: Output path.
        hkl: Miller indices, ``(n, 3)``.
        intensity: Intensity or ``F^2`` values, ``(n,)``.
        sigma: Standard uncertainties of ``intensity``, ``(n,)``.
        batch: Batch number of each reflection, ``(n,)``; the column is left out without it.

    Raises:
        InputError: Invalid array shapes, Miller indices outside their four-character fields,
            a ``(0, 0, 0)`` reflection, or intensities or uncertainties that are nonfinite or
            too large for their eight-character fields.
    """
    columns = {"intensity": intensity, "sigma": sigma} | ({} if batch is None else {"batch": batch})
    hkl = given_hkl(hkl, **columns)
    if ((hkl < -999) | (hkl > 9999)).any():
        raise InputError("Miller indices must fit the four-character HKLF 4 fields (-999 to 9999)")
    if (hkl == 0).all(axis=1).any():
        raise InputError("HKLF 4 reserves the Miller indices (0, 0, 0) for the terminating record")
    tags = [""] * len(hkl) if batch is None else [f"{int(b):4d}" for b in batch]
    with Path(path).open("w") as f:
        for (h, k, l_), i, s, tag in zip(hkl, intensity, sigma, tags, strict=True):
            s = max(s, 0.01) if s > 0 else s
            f.write(f"{int(h):4d}{int(k):4d}{int(l_):4d}{_f8(i)}{_f8(s)}{tag}\n")
        f.write("   0   0   0    0.00    0.00" + ("   0" if batch is not None else "") + "\n")


def _finite(values: np.ndarray) -> np.ndarray:
    """``values``, all finite, or a ``ValueError``."""
    if not np.isfinite(values).all():
        raise ValueError("not a finite number")
    return values


def read_hkl(path: str | Path) -> Reflections:
    """Read a SHELX HKLF 4 file.

    Args:
        path: Path to the file.

    Returns:
        The reflections as measured, ``fo2`` the intensities; the terminating zero line is
        dropped. ``batch`` holds the batch numbers (1 where a line has none), or ``None`` when no
        line has one.

    Raises:
        InputError: The file holds no reflection before the terminating zero line, a line before
            it is shorter than 20 characters, as in a free-format file, or a line has a field
            that is not a finite number.
    """
    buf = np.frombuffer(Path(path).read_bytes() + b"\n" + b" " * 32, dtype=np.uint8)
    ends = np.flatnonzero(buf == 10)
    starts = np.concatenate([[0], ends[:-1] + 1])
    length = ends - starts - (buf[ends - 1] == 13)
    full = length >= 20
    fields = buf[starts[full][:, None] + np.arange(32)]
    fields[:, 28:][np.arange(28, 32) >= length[full][:, None]] = ord(" ")
    end = np.flatnonzero(((fields[:, :12] == ord(" ")) | (fields[:, :12] == ord("0"))).all(axis=1))
    fields = fields[: end[0] if len(end) else len(fields)]
    last = starts[full][end[0]] if len(end) else len(buf)
    for start, n in zip(
        starts[~full & (starts < last)], length[~full & (starts < last)], strict=True
    ):
        if buf[start : start + n].tobytes().strip():
            raise InputError(
                f"{Path(path).name}: not a fixed-format HKLF 4 file (3I4, 2F8): "
                f"the line {buf[start : start + n].tobytes().decode().strip()!r} "
                "is too short"
            )
    if not len(fields):
        raise InputError(f"{Path(path).name}: no reflections")

    def column(first: int, last: int, dtype: type) -> np.ndarray:
        return fields[:, first:last].copy().view(f"S{last - first}").ravel().astype(dtype)

    try:
        hkl = np.stack([column(0, 4, int), column(4, 8, int), column(8, 12, int)], axis=1)
        fo2, sigma = _finite(column(12, 20, float)), _finite(column(20, 28, float))
        tags = np.char.strip(column(28, 32, bytes))
        batch = np.ones(len(hkl), int)
        batch[tags != b""] = tags[tags != b""].astype(int)
        return Reflections(hkl, fo2, sigma, batch=batch if (tags != b"").any() else None)
    except ValueError:
        for row, line in zip(fields, np.flatnonzero(full), strict=False):
            text = row.tobytes().decode(errors="replace")
            try:
                [int(text[a:b]) for a, b in ((0, 4), (4, 8), (8, 12))]
                _finite(np.array([float(text[12:20]), float(text[20:28])]))
                int(text[28:32].strip() or 0)
            except ValueError:
                shown = (
                    buf[starts[line] : starts[line] + length[line]]
                    .tobytes()
                    .decode(errors="replace")
                    .strip()
                )
                raise InputError(
                    f"{Path(path).name}: not a fixed-format HKLF 4 file (3I4, 2F8): "
                    f"line {line + 1}, {shown!r}, is not a reflection"
                ) from None
        raise InputError(f"{Path(path).name}: not a fixed-format HKLF 4 file (3I4, 2F8)") from None
