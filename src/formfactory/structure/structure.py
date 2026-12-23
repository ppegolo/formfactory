"""Atoms and structures parsed from an instruction file, with label helpers."""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from functools import cached_property
from typing import Any

import numpy as np

from formfactory.core.errors import InputError, wrong_argument
from formfactory.core.settings import ELECTRON_WAVELENGTH
from formfactory.structure.cell import Cell
from formfactory.structure.constants import ELEMENTS
from formfactory.structure.symmetry import SymOps


@dataclass(frozen=True, eq=False)
class Atom:
    """An atom in the asymmetric unit.

    Use :func:`dataclasses.replace` to modify a copy. In SHELX codes ``10 m + p``,
    ``m = 0`` denotes a refined value, ±1 a fixed value and larger absolute values
    a free variable.

    Attributes:
        label: Atom name, unique within a residue.
        element: Element symbol.
        frac: Fractional coordinates, ``(3,)``, without fixed-value offsets.
        part: Absolute ``PART`` number, or 0 outside disorder.
        aniso: SHELX/CIF displacement tensor on reciprocal axes, ``(3, 3)`` in Å²,
            or ``None`` for isotropic atoms. Convert to Cartesian coordinates with
            ``A @ aniso @ A.T``, using :attr:`formfactory.Cell.adp` for ``A``.
        uiso: Isotropic displacement in Å², or ``None`` for anisotropic atoms.
            A riding code ``-f`` means ``f`` times the parent's ``U_eq`` (typically
            ``f = 1.2`` or ``1.5``).
        occupancy_code: Original SHELX occupancy code.
        residue: ``RESI`` block or an empty string outside a residue.
        frac_code: Coordinate codes (``m`` for each coordinate).
        adp_code: Displacement codes (``m`` for each parameter).
        afix_m: ``m`` in ``AFIX mn``, or 0 for an independent atom.
        afix_n: ``n`` in ``AFIX mn``.
        pivot: Parent index for riding atoms, otherwise ``None``.
        group: First atom index in a rigid group (``n = 6`` or ``9``), otherwise ``None``.
        afix_d: Optional ``AFIX`` distance in Å.
        negative_part: Whether the original ``PART`` number was negative. If so, SHELXL
            excludes bonds to symmetry copies.
        atomic_number: Atomic number, counting deuterium as hydrogen.
        occupancy_m: ``m`` in the occupancy code.
        occupancy_p: Occupancy for ``m`` equal to 0 or ±1. Otherwise a multiplier
            of ``fv(m)`` for positive ``m`` or ``fv(-m) - 1`` for negative ``m``.
    """

    label: str
    element: str
    frac: np.ndarray
    part: int = 0
    aniso: np.ndarray | None = None
    uiso: float | None = None
    occupancy_code: float = 11.0
    residue: str = ""
    frac_code: tuple[int, ...] = (0, 0, 0)
    adp_code: tuple[int, ...] = ()
    afix_m: int = 0
    afix_n: int = 0
    pivot: int | None = None
    group: int | None = None
    afix_d: float | None = None
    negative_part: bool = False
    atomic_number: int = field(init=False)
    occupancy_m: int = field(init=False)
    occupancy_p: float = field(init=False)

    def __post_init__(self) -> None:
        """Keep read-only copies of the arrays, look up the atomic number and split the occupancy.

        Raises:
            InputError: The element is not one of the periodic table.
        """
        if self.element.upper() not in ATOMIC_NUMBERS:
            raise InputError(f"atom {self.label}: unknown element {self.element!r}")
        for name in ("frac", "aniso"):
            if getattr(self, name) is not None:
                array = np.array(getattr(self, name), dtype=float)
                array.flags.writeable = False
                object.__setattr__(self, name, array)
        object.__setattr__(self, "atomic_number", ATOMIC_NUMBERS[self.element.upper()])
        m, p = code_parts(self.occupancy_code)
        object.__setattr__(self, "occupancy_m", m)
        object.__setattr__(self, "occupancy_p", p)

    @property
    def frac_fixed(self) -> bool:
        """Whether a coordinate is written with a code, ``10 + value`` for one that is held."""
        return any(self.frac_code)

    @property
    def adp_fixed(self) -> bool:
        """Whether a displacement parameter is written with a code, ``10 + value`` if held."""
        return any(self.adp_code)

    @property
    def ride_u(self) -> bool:
        """Whether ``uiso`` is a riding code: a negative value ``-f`` means ``f`` times ``U_eq``."""
        return self.aniso is None and self.uiso is not None and self.uiso < 0


@dataclass(frozen=True)
class Instruction:
    """An instruction card of a model that the reader does not decode."""

    key: str  # upper-case name without its residue scope
    scope: str  # the residue scope of ``SIMU_ALA``: ``"ALA"``; "" without one
    tokens: tuple[str, ...]  # the card's line split on whitespace, its name first, as written
    included: bool = False  # read from a ``+name`` include file


@dataclass(frozen=True)
class Afix:
    """An ``AFIX mn d sof U`` card."""

    m: int
    n: int
    d: float | None  # None when the card gives none
    further: tuple[str, ...] = ()  # the ``sof`` and ``U`` as written, when the card gives them


@dataclass(frozen=True, eq=False)
class Structure:
    """A SHELX model with cell, symmetry, atoms and instructions.

    :func:`formfactory.load` uses the same representation for SHELX files and
    Olex2 CIFs. Use :func:`dataclasses.replace` to change a copy. Array views
    are cached.

    Attributes:
        cell: The unit cell.
        operations: The symmetry operations of the space group, in fractional coordinates.
        atoms: The atoms of the asymmetric unit, in file order.
        sfac: The element of each ``SFAC`` entry, in order.
        wavelength: The ``CELL`` wavelength, Å; below 0.1 Å the radiation is electrons. ``None``
            when the file gives none.
        fvar: The ``FVAR`` values, the overall scale first.
        sfac_cards: The tokens of every ``SFAC`` card, as written, the name first.
        disp_cards: The same for every ``DISP`` card.
        twin: The same for every ``TWIN`` card.
        basf: The same for every ``BASF`` card.
        hklf: The tokens of the ``HKLF`` card as written, empty without one.
        afix: Every ``AFIX`` card, in file order.
        zerr: The cell standard uncertainties of ``ZERR``, zeros without a readable card.
        undecoded: The other instruction cards up to ``HKLF`` or ``END``, include files followed,
            in file order.
    """

    cell: Cell
    operations: SymOps
    atoms: tuple[Atom, ...]
    sfac: tuple[str, ...] = ()
    wavelength: float | None = None
    fvar: tuple[float, ...] = ()
    sfac_cards: tuple[tuple[str, ...], ...] = ()
    disp_cards: tuple[tuple[str, ...], ...] = ()
    twin: tuple[tuple[str, ...], ...] = ()
    basf: tuple[tuple[str, ...], ...] = ()
    hklf: tuple[str, ...] = ()
    afix: tuple[Afix, ...] = ()
    zerr: tuple[float, ...] = (0.0,) * 6
    undecoded: tuple[Instruction, ...] = ()

    def __repr__(self) -> str:
        """One line: the atoms, the space group, the cell and the radiation.

        Returns:
            E.g. ``Structure(10 atoms, P 1 21/c 1, cell 5.1 12 5.5 90 112 90, X-ray 0.71073 Å)``.
        """
        group = self.operations.symbol or f"{len(self.operations)} operations"
        cell = " ".join(f"{v:.4g}" for v in (*self.cell.lengths, *self.cell.angles))
        if self.wavelength is None:
            radiation = "no wavelength"
        else:
            kind = "electrons" if self.wavelength < ELECTRON_WAVELENGTH else "X-ray"
            radiation = f"{kind} {self.wavelength:g} Å"
        return f"Structure({len(self.atoms)} atoms, {group}, cell {cell}, {radiation})"

    @cached_property
    def frac(self) -> np.ndarray:
        """The fractional coordinates of the atoms.

        Returns:
            A read-only ``(n, 3)`` array.
        """
        return _column([a.frac for a in self.atoms], float, (3,))

    @cached_property
    def numbers(self) -> np.ndarray:
        """The atomic numbers.

        Returns:
            A read-only ``(n,)`` integer array.
        """
        return _column([a.atomic_number for a in self.atoms], int)

    @cached_property
    def parts(self) -> np.ndarray:
        """The PART number of each atom, as ``Atom.part`` has it.

        Returns:
            A read-only ``(n,)`` integer array.
        """
        return _column([a.part for a in self.atoms], int)

    @property
    def hklf_reindexes(self) -> bool:
        """Whether the ``HKLF`` card gives a matrix other than the identity.

        Returns:
            Whether the matrix reindexes the reflections.

        Raises:
            InputError: A field of the matrix is not a number.
        """
        try:
            matrix = [float(t) for t in self.hklf[3:12]]
        except ValueError:
            raise InputError("the HKLF instruction has a field that is not a number") from None
        return bool(matrix) and matrix != [1, 0, 0, 0, 1, 0, 0, 0, 1]

    @cached_property
    def sfac_coefficients(self) -> Mapping[str, tuple[np.ndarray, np.ndarray, float]]:
        """The scattering factors of the ``SFAC El a1 b1 .. a4 b4 c`` cards.

        Returns:
            ``(a, b, c)`` by upper-case element, ``a`` and ``b`` of shape ``(4,)``; the last card
            of an element wins.

        Raises:
            InputError: A coefficient is not a number.
        """
        out = {}
        for tokens in filter(_long_sfac, self.sfac_cards):
            try:
                v = [float(t) for t in tokens[2:11]]
            except ValueError:
                raise InputError(unreadable(tokens)) from None
            out[tokens[1].upper()] = (np.array(v[0:8:2]), np.array(v[1:8:2]), v[8])
        return out

    @cached_property
    def dispersion(self) -> Mapping[str, complex]:
        """``f' + i f''`` of the ``SFAC El a1 b1 .. c f' f''`` cards and then the ``DISP`` cards.

        Returns:
            The value by upper-case element; a ``DISP`` card wins over an ``SFAC`` card, and a
            later card over an earlier one.

        Raises:
            InputError: A value is not a number.
        """
        cards = [(t, 1, 11) for t in self.sfac_cards if _long_sfac(t) and len(t) >= 13]
        cards += [(t, 1, 2) for t in self.disp_cards if len(t) >= 4]
        out = {}
        for tokens, name, value in cards:
            try:
                out[tokens[name].lstrip("$").upper()] = complex(
                    float(tokens[value]), float(tokens[value + 1])
                )
            except ValueError:
                raise InputError(unreadable(tokens)) from None
        return out

    @cached_property
    def ride_parent(self) -> np.ndarray:
        """The atom whose ``U_eq`` each riding ``U_iso`` is a multiple of.

        A negative ``U_iso`` is not a displacement parameter but the instruction "``|U|`` times
        the ``U_eq`` of the atom I ride on", which is the preceding atom that does not ride
        itself.

        Returns:
            A read-only ``(n,)`` integer array: the parent's index for an atom with a riding
            ``U_iso`` (``-1`` when none precedes it), ``-1`` for every other atom.
        """
        parent = np.full(len(self.atoms), -1)
        last = -1
        for i, atom in enumerate(self.atoms):
            if atom.ride_u:
                parent[i] = last
            else:
                last = i
        parent.flags.writeable = False
        return parent


def given_structure(structure: Structure) -> Structure:
    """The structure a public function was given.

    Args:
        structure: The ``structure`` argument.

    Returns:
        The structure.

    Raises:
        InputError: ``structure`` is not a ``Structure``.
    """
    if not isinstance(structure, Structure):
        raise InputError(
            wrong_argument(
                "structure", "the Structure of an Experiment (load(...).structure)", structure
            )
        )
    return structure


def occupancy_terms(
    structure: Structure,
    special: Mapping[int, Sequence[Any]],
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Every occupancy as ``constant + coefficient * fv(variable)``, as SHELXL reads the codes.

    A code ``10 m + p`` with ``|m| > 1`` is ``p fv(m)``, or ``p (fv(-m) - 1)`` for a negative
    ``m``; ``|m| = 1`` holds ``p`` (``11`` is 1, ``-11`` is 0) and ``m = 0`` is the value as
    written. The default ``11`` of an atom of ``special`` outside a negative ``PART`` is the
    share of the site, one over the number of operations that fix it.

    Args:
        structure: The model.
        special: The atoms whose default occupancy is the share of their site, with the
            operations that fix them (:func:`~formfactory.structure.geometry.special_positions`);
            empty to keep every occupancy as written.

    Returns:
        ``(constant, coefficient, variable)``, each ``(n,)``: ``variable`` is the number of the
        free variable (2, 3, ...), 0 for none, and its ``coefficient`` then 0.
    """
    atoms = structure.atoms
    code = np.array([a.occupancy_code for a in atoms])
    m = np.array([a.occupancy_m for a in atoms], dtype=int)
    p = np.array([a.occupancy_p for a in atoms])
    free = np.abs(m) > 1
    constant = np.where(free, np.where(m < 0, -p, 0.0), np.where(m == 0, code, p * (m > 0)))
    for i, ops in special.items():
        if atoms[i].occupancy_code == 11.0 and not atoms[i].negative_part:
            constant[i] /= len(ops)
    return constant, np.where(free, p, 0.0), np.where(free, np.abs(m), 0)


def occupancies(structure: Structure, special: Mapping[int, Sequence[Any]]) -> np.ndarray:
    """The occupancies of :func:`occupancy_terms` at the ``FVAR`` values of the model.

    Args:
        structure: The model.
        special: As for :func:`occupancy_terms`.

    Returns:
        The occupancies, ``(n,)``.
    """
    constant, coefficient, variable = occupancy_terms(structure, special)
    return constant + coefficient * np.concatenate([[0.0], structure.fvar])[variable]


#: SHELX element symbol (upper case) -> atomic number; deuterium scatters as hydrogen
ATOMIC_NUMBERS = {symbol.upper(): z for z, symbol in enumerate(ELEMENTS) if symbol} | {"D": 1}


def code_parts(value: float) -> tuple[int, float]:
    """SHELX's split of a parameter written ``10 m + p`` into ``(m, p)``.

    Args:
        value: The parameter as written.

    Returns:
        ``m``, the integer nearest ``value / 10`` (so 0 below 5 in magnitude), and ``p``, the rest.
    """
    m = int((abs(value) + 5) // 10) * (1 if value > 0 else -1)
    return m, value - 10 * m


def unreadable(tokens: Sequence[str], reason: str = "") -> str:
    """The message for an instruction whose fields do not read as the card's.

    Args:
        tokens: The tokens of the card, its name first.
        reason: What is wrong with the card, if known.

    Returns:
        The message, which quotes the card.
    """
    return f"cannot read the instruction {' '.join(tokens)!r}" + (f": {reason}" if reason else "")


def _long_sfac(tokens: tuple[str, ...]) -> bool:
    """Whether an ``SFAC`` card gives the coefficients of one element rather than a list of them."""
    return (
        len(tokens) >= 11
        and not re.match(r"-?\d", tokens[1])
        and re.match(r"-?(\d|\.\d)", tokens[2]) is not None
    )


def _column(values: list, dtype: type, shape: tuple[int, ...] = ()) -> np.ndarray:
    """``values`` as a read-only array of one row per atom."""
    column: np.ndarray = np.array(values, dtype=dtype).reshape(-1, *shape)
    column.flags.writeable = False
    return column


#: residue classes of water
WATER = ("HOH", "WAT", "DOD")


def residue_class(residue: str) -> str:
    """The residue class in upper case of an ``Atom.residue`` key (``"GLN_201"`` -> ``"GLN"``).

    Args:
        residue: An ``Atom.residue`` key.

    Returns:
        The class, ``""`` for no residue.
    """
    return residue.split("_")[0].upper() if residue else ""
