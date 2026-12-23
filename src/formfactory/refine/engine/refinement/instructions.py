"""The values the instruction cards give the least squares, read as SHELXL reads them.

``WGHT``, ``EXTI``, ``SWAT``, ``XNPD``, ``MERG``, ``OMIT`` and ``SHEL``; of a repeated card, the
last.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING, Protocol

import numpy as np

from formfactory.refine.engine.refinement.parameters import SWAT_START
from formfactory.structure.cards import is_int, number

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure


def shelx_weight(structure: Structure) -> tuple[float, float]:
    """``(a, b)`` of the last ``WGHT`` card before ``HKLF``; SHELX's ``(0.1, 0)`` if none.

    Args:
        structure: The SHELX model.

    Returns:
        The weighting parameters ``(a, b)``.
    """
    card = last_card(structure.undecoded, "WGHT")
    if card is None or len(card.tokens) < 2:
        return 0.1, 0.0
    return (
        number(card.tokens, 1, "weight a"),
        number(card.tokens, 2, "weight b") if len(card.tokens) > 2 else 0.0,
    )


def shelx_exti(structure: Structure) -> float | None:
    """The ``EXTI`` extinction parameter, or ``None`` without an extinction correction.

    Args:
        structure: Model to read the (last) ``EXTI`` card from.

    Returns:
        The parameter, or ``None``.
    """
    card = last_card(structure.undecoded, "EXTI")
    if card is None:
        return None
    return number(card.tokens, 1, "extinction parameter") if len(card.tokens) > 1 else 0.0


def shelx_swat(structure: Structure) -> tuple[float, float] | None:
    """The starting ``(g, U)`` of the ``SWAT g U`` diffuse-solvent card (``U`` in Å^2).

    ``None`` without a ``SWAT`` card; a value the card leaves out is that of ``SWAT_START``.

    Args:
        structure: Model to read the (last) ``SWAT`` card from.

    Returns:
        The starting ``(g, U)``, or ``None``.
    """
    card = last_card(structure.undecoded, "SWAT")
    if card is None:
        return None
    tokens = card.tokens
    return (
        number(tokens, 1, "g") if len(tokens) > 1 else SWAT_START[0],
        number(tokens, 2, "U") if len(tokens) > 2 else SWAT_START[1],
    )


def xnpd_minimum(structure: Structure) -> float | None:
    """The ``XNPD`` floor on the principal mean-square displacements (Å^2).

    Args:
        structure: Model to read the (last) ``XNPD`` card from.

    Returns:
        The floor, SHELXL's default 0.001 when the card has no value; ``None`` without the card.
    """
    card = last_card(structure.undecoded, "XNPD")
    if card is None:
        return None
    return number(card.tokens, 1, "Umin") if len(card.tokens) > 1 else 0.001


def friedel_merged(structure: Structure) -> bool:
    """Whether SHELXL merges Friedel opposites for this model.

    Only ``MERG 3`` merges them (``MERG 4`` also does, with f'' set to zero, which the engine
    does not implement). Under ``MERG 2``, its default, they stay separate in a
    non-centrosymmetric structure (in a centrosymmetric one they are equivalent anyway);
    SHELXL's listing says "Friedel opposites not merged".

    Args:
        structure: Model to read the (last) ``MERG`` card from.

    Returns:
        Whether Friedel opposites are merged.
    """
    card = last_card(structure.undecoded, "MERG")
    return card is not None and card.tokens[1:2] in (("3",), ("3.0",))


def selection(structure: Structure) -> tuple[np.ndarray, tuple[float, float] | None]:
    """The reflections the cards leave out of the data: ``OMIT h k l`` and ``SHEL``.

    Args:
        structure: Model to read the cards from.

    Returns:
        The ``(h, k, l)`` of the ``OMIT h k l`` cards, ``(n, 3)``, and ``(d_max, d_min)`` of the
        last ``SHEL`` card, Å, ``None`` without one.
    """
    cards = structure.undecoded
    omit = np.array(
        [
            [int(t) for t in c.tokens[1:4]]
            for c in cards
            if c.key == "OMIT" and len(c.tokens) == 4 and all(is_int(t) for t in c.tokens[1:])
        ],
        dtype=int,
    ).reshape(-1, 3)
    shel = last_card(cards, "SHEL")
    if shel is None:
        return omit, None
    limits = sorted(
        (number(shel.tokens, i, "resolution limit") for i in range(1, min(len(shel.tokens), 3))),
        reverse=True,
    )
    return omit, (limits[0] if limits else np.inf, limits[1] if len(limits) > 1 else 0.0)


class _Named(Protocol):
    @property
    def key(self) -> str: ...


def last_card[C: _Named](cards: Sequence[C], key: str) -> C | None:
    """The last card named ``key``, which SHELXL takes when an instruction is repeated.

    Args:
        cards: Cards in file order, each with its upper-case name as ``key``.
        key: The name.

    Returns:
        The card, or ``None`` without one.
    """
    return next((c for c in reversed(cards) if c.key == key), None)
