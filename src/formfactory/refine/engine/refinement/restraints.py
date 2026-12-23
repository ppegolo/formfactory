"""SHELX restraints as the least squares takes them, and the esds SHELXL gives them.

The restraints that bind the *positions*: ``DFIX`` and ``DANG`` (a pair of atoms held at a target
distance), ``SADI`` (several distances held equal) and ``FLAT``; those on the displacement
parameters: ``SIMU`` and the global ``RIGU``, ``DELU`` and ``ISOR``; and ``SUMP`` on the free
variables, as ``formfactory.refine.engine.refinement.restraint_cards`` reads them. ``ESDS``
holds the default and the smallest esd of every card.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import NamedTuple

#: SHELXL's default esd of each restraint card and the smallest it uses: a smaller one (zero too)
#: is raised to it; ``DFIX`` and ``DANG`` have no smallest, and an ``ISOR`` esd of zero leaves the
#: atoms out
ESDS = {
    "DFIX": (0.02, 0.0),
    "DANG": (0.04, 0.0),
    "SADI": (0.02, 1e-4),
    "FLAT": (0.1, 1e-4),
    "RIGU": (0.004, 0.001),
    "DELU": (0.01, 0.001),
    "ISOR": (0.1, 1e-4),
    "SIMU": (0.04, 1e-4),
}


def shelxl_esd(card: str, esd: float) -> float:
    """An esd as SHELXL uses it: at least the smallest of its card (``ESDS``).

    Args:
        card: The restraint card.
        esd: The esd as written.

    Returns:
        The esd raised to the smallest; an ``ISOR`` esd of zero stays zero.
    """
    if card == "ISOR" and esd == 0:
        return esd
    return max(esd, ESDS[card][1])


def merged_esd(first: float, second: float) -> float:
    """The esd of a pair or atom that two cards of a kind restrain, as SHELXL takes it.

    SHELXL restrains it once, with the smaller esd; an ``ISOR`` esd of zero, which leaves the
    atoms out, counts only when the other card gives none either.

    Args:
        first: The esd of one card.
        second: The esd of the other.

    Returns:
        The esd of the restraint.
    """
    if first and second:
        return min(first, second)
    return first or second


@dataclass
class DistanceRestraint:
    """A single atom pair held at ``target`` Å with standard uncertainty ``sigma``.

    A negative ``target`` is SHELXL's anti-bump form: the pair is held no closer than
    ``|target|`` and is free beyond.
    """

    i: int
    j: int
    target: float
    sigma: float


@dataclass
class PlanarityRestraint:
    """Atoms restrained to a common plane, as SHELXL applies ``FLAT``.

    The ``n - 3`` triple products ``(x2 - x1) x (x3 - x1) . (xk - x1)``, ``k >= 4``, are each
    restrained to zero with standard uncertainty ``sigma`` (Å^3).
    """

    atoms: list[int]
    sigma: float


@dataclass
class EqualDistanceRestraint:
    """Several atom pairs (``i, j``) whose distances are restrained equal, uncertainty ``sigma``."""

    pairs: list[tuple[int, int]]
    sigma: float


#: A restraint on the positions
Restraint = DistanceRestraint | EqualDistanceRestraint | PlanarityRestraint


class SimilarAdpRestraint(NamedTuple):
    """A ``SIMU s st dmax atoms`` card: the ``U`` of neighbouring atoms restrained equal.

    Attributes:
        s: The esd of a pair, Å^2.
        st: The esd of a pair with a terminal atom, Å^2.
        dmax: The largest distance of a restrained pair, Å.
        atoms: The listed indices into ``structure.atoms``; ``None`` for every atom.
    """

    s: float
    st: float
    dmax: float
    atoms: list[int] | None


class AdpEsds(NamedTuple):
    """The esds of a global ``RIGU``, ``DELU`` or ``ISOR`` restraint.

    Attributes:
        s1: ``s1`` of ``RIGU`` and ``DELU``, ``s`` of ``ISOR``.
        s2: ``s2`` of ``RIGU`` and ``DELU``, ``st`` (terminal atoms) of ``ISOR``.
    """

    s1: float
    s2: float


class SumRestraint(NamedTuple):
    """A ``SUMP c sigma m1 k1 ...`` card: ``sum_i m_i FVAR(k_i)`` restrained to ``c``.

    Attributes:
        target: ``c``.
        sigma: Its standard uncertainty.
        terms: ``(m_i, k_i)`` of every free variable in the sum.
    """

    target: float
    sigma: float
    terms: list[tuple[float, int]]
