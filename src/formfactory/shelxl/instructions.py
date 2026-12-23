"""Edits to SHELX instruction text: cards, coordinate damping and refinement cycles.

Text-in, text-out helpers of the SHELXL route, and the refusals of ``ABIN`` and ``EXTI`` cards
that SHELXL makes and the engine follows.
"""

from __future__ import annotations

import re

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.cards import is_int
from formfactory.structure.scan import (
    Card,
    instruction_cards,
    rewrite,
)
from formfactory.structure.structure import Structure

#: The refusal of instructions without a ``UNIT`` card, which ``ABIN`` and ``L.S.`` go after
NO_UNIT = "the instructions have no UNIT instruction"

#: The refusal of ``EXTI`` with ``SWAT``, SHELXL's and the engine's.
EXTI_SWAT = "EXTI and SWAT may not be used together"


def check_plain_abin(structure: Structure) -> None:
    """Refuse an ``ABIN`` card with arguments (``ABIN k U``) in the instruction file itself.

    Args:
        structure: The model; an ``ABIN`` card of a ``+name`` include is not judged.

    Raises:
        InputError: An ``ABIN`` card scales its ``.fab`` by free variables.
    """
    if any(len(c.tokens) > 1 for c in structure.undecoded if c.key == "ABIN" and not c.included):
        raise InputError(
            "ABIN with free variables would scale the ML term too; write plain "
            "ABIN (a mask .fab is already on the absolute scale)"
        )


def damp_coordinates(text: str, before: Structure, damping: float) -> str:
    """Under-relax the coordinate change of an ABIN cycle to damp its limit cycle.

    Moves each atom only a fraction ``damping`` of the way from its position in ``before`` to
    the position written in ``text`` (a refined ``.res``); ``damping = 1`` returns ``text``
    unchanged.

    The ``ABIN`` loop holds the aspherical correction at the geometry it was computed for, so an
    atom whose aspherical part is large relative to its spherical part (a bonded hydrogen)
    overshoots, and the next form-factor update sends it back: a period-2 limit cycle. Atoms are
    paired by residue and label; unmatched lines (peaks, new atoms) pass through.

    Args:
        text: The refined ``.res`` text to damp.
        before: Model at the geometry the aspherical correction was computed for.
        damping: Fraction of the coordinate change to keep, in ``(0, 1]``.

    Returns:
        The damped text.

    """
    if damping == 1:
        return text
    old = {(a.residue, a.label, a.part): a.frac for a in before.atoms}

    def edit(card: Card) -> list[str] | None:
        if not card.is_atom or card.frag or len(card.tokens) < 6:
            return None
        key = (card.residue, card.tokens[0], card.part)
        if key not in old:
            return None
        raw = list(card.raw)
        # (line, start, end) of each token, as ``lines`` splits them: ``!`` comments and the
        # ``=`` of a continuation cut
        spans = [
            (j, m.start(), m.end())
            for j, line in enumerate(raw)
            for m in re.finditer(r"\S+", line.split("!", 1)[0].rstrip().removesuffix("="))
        ]
        frac_new = np.array([float(t) for t in card.tokens[2:5]])
        start = old[key]
        frac = start + damping * (frac_new - start)
        # a coordinate of 5 or more is a fixed or free-variable code, kept as written
        for (j, a, b), value, damped in reversed(
            list(zip(spans[2:5], frac_new, frac, strict=True))
        ):
            if abs(value) < 5:
                raw[j] = raw[j][:a] + f"{damped:.6f}" + raw[j][b:]
        return raw

    return rewrite(text, edit)


def with_abin(text: str) -> str:
    """``text`` with an ``ABIN`` card after ``UNIT``, unchanged if it already has one.

    Args:
        text: SHELX instruction file.

    Returns:
        The instructions with ``ABIN``.
    """
    cards = instruction_cards(text)
    if any(card.key == "ABIN" for card in cards):
        return text
    unit = next(card for card in cards if card.key == "UNIT")
    return rewrite(text, lambda card: [*card.raw, "ABIN"] if card.first == unit.first else None)


def without_abin(text: str) -> str:
    """``text`` without its ``ABIN`` cards.

    Args:
        text: SHELX instruction file.

    Returns:
        The instructions.
    """
    return rewrite(text, lambda card: [] if card.key == "ABIN" else None)


def one_ls_cycle(text: str) -> str:
    """``text`` with its ``L.S.``/``CGLS`` card set to ``L.S. 1``, added after ``UNIT`` if none.

    Args:
        text: Instruction file text.

    Returns:
        The instructions.

    Raises:
        InputError: The text has neither a refinement card nor a ``UNIT`` card to add one after.
    """
    done = False

    def edit(card: Card) -> list[str] | None:
        nonlocal done
        if (
            done
            or not card.instruction
            or card.key not in ("L.S.", "CGLS")
            or not is_int(card.tokens[1] if len(card.tokens) > 1 else "")
        ):
            return None
        done = True
        head = re.match(r"\S+[ \t]+\S+", card.raw[0])
        assert head is not None  # the card has a count
        return ["L.S. 1" + card.raw[0][head.end() :], *card.raw[1:]]

    edited = rewrite(text, edit)
    if done:
        return edited
    unit = next((card for card in instruction_cards(text) if card.key == "UNIT"), None)
    if unit is None:
        raise InputError(NO_UNIT)
    return rewrite(text, lambda card: [*card.raw, "L.S. 1"] if card.first == unit.first else None)
