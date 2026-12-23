"""The one place that refuses a model for a card the engine would silently ignore.

A restraint, constraint or data instruction left out changes the refinement without any warning
(a model refined without its ``RIGU`` fits the data better than the one it came from), so every
card must be implemented or known to be irrelevant.
"""

from __future__ import annotations

import re
from collections import Counter
from typing import TYPE_CHECKING

from formfactory.core.errors import InputError
from formfactory.refine.cards import NO_EFFECT, afix_problem
from formfactory.refine.engine.refinement.restraints import ESDS
from formfactory.structure.cards import is_float, is_int, number
from formfactory.structure.structure import WATER, residue_class, unreadable

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure

#: the cards the reader leaves undecoded whose meaning the engine implements
IMPLEMENTED = {
    "TITL",
    "UNIT",
    "WGHT",
    "EXTI",
    "DFIX",
    "DANG",
    "SADI",
    "RIGU",
    "ISOR",
    "SIMU",
    "OMIT",
    "XNPD",
    "FLAT",
    "SHEL",
    "MERG",
    "SUMP",
    "DELU",
}
#: SHELXL's ``DEFS sd sf su ss maxsof``: the default esds of ``DFIX``, ``FLAT``, ``DELU`` and
#: ``SIMU`` and the largest occupancy
DEFS = (ESDS["DFIX"][0], ESDS["FLAT"][0], ESDS["DELU"][0], ESDS["SIMU"][0], 1.0)
#: SHELXL's ``WGHT a b c d e f``: the defaults of ``c`` to ``f``
WGHT_CDEF = (0.0, 0.0, 0.0, 1 / 3)
_EQUIVALENT_ATOM = re.compile(r"_\$\d+")


def unimplemented(structure: Structure, swat: bool) -> dict[str, int]:
    """The instructions of a model the engine would silently ignore.

    A card is refused in a form the engine does not implement (``_card_refusal``) or when the
    engine does not know it; the model is refused for an ``HKLF`` other than ``HKLF 4`` with the
    default scale and matrix, ``BASF`` without ``TWIN``, an ``AFIX`` form
    (``formfactory.refine.cards.afix_problem``), coordinates held or on a free variable for
    an atom of a rigid group other than its first, riding atoms in a rigid group with ``n = 9``,
    and occupancies refined on their own.

    Args:
        structure: The model.
        swat: Whether the diffuse solvent is refined, which implements the ``SWAT`` card.

    Returns:
        How many times the model uses each card or form, empty when it uses none.
    """
    cards = [(c.key, c.tokens) for c in structure.undecoded]
    last = {key: i for i, (key, _) in enumerate(cards)}
    known = IMPLEMENTED | NO_EFFECT | ({"SWAT"} if swat else set())
    unknown = Counter(
        reason
        for i, (key, tokens) in enumerate(cards)
        if (reason := _card_refusal(structure, key, tokens, i == last[key], known))
    )
    unknown.update(
        problem for afix in structure.afix if (problem := afix_problem(afix, dynamical=False))
    )
    if structure.hklf and not _default_hklf(structure.hklf):
        unknown["HKLF other than HKLF 4 with the default scale and matrix"] = 1
    if structure.basf and not structure.twin:
        unknown["BASF without TWIN (batch scale factors)"] = 1
    atoms = structure.atoms
    if any(a.group is not None and i != a.group and a.frac_fixed for i, a in enumerate(atoms)):
        unknown[
            "coordinates held or on a free variable for an atom of a rigid group other than "
            "its first"
        ] = 1
    sized = {i for i, a in enumerate(atoms) if a.group is not None and atoms[a.group].afix_n == 9}
    if any(a.pivot in sized for a in atoms):
        unknown["riding atoms in a rigid group of variable size (AFIX n = 9)"] = 1
    if any(-5 < a.occupancy_code < 5 for a in structure.atoms):
        unknown["occupancies refined on their own (a value below 5, not a code 10 m + p)"] = 1
    return dict(unknown)


def _card_refusal(
    structure: Structure,
    key: str,
    tokens: tuple[str, ...],
    last: bool,
    known: set[str],
) -> str | None:
    """The form of a card the engine refuses, ``None`` for one it implements or that has no effect.

    ``RIGU``, ``ISOR`` and ``DELU`` on named atoms (``DELU`` on every heavy element apart),
    ``DEFS`` other than the defaults, ``WGHT`` with other than the default ``c`` to ``f``,
    ``MERG`` other than 2 or 3, ``OMIT s 2theta``, ``DFIX``, ``DANG``, ``SADI`` or ``FLAT`` on an
    atom of an ``EQIV`` symmetry operation (``O1_$1``), a ``SPEC`` other than 0.2, and a card not
    in ``known``; ``CONN 0`` on a water is accepted. Only the last ``WGHT`` and ``MERG`` cards
    (``last``) are judged, as they are the ones read. A ``DEFS`` or ``SPEC`` field that is not a
    number raises ``InputError``.
    """
    if key in ("DEFS", "SPEC") and not all(is_float(t) for t in tokens[1:]):
        raise InputError(unreadable(tokens))
    if key in ("RIGU", "ISOR", "DELU"):
        named = any(not is_float(t) for t in tokens[1:])
        if named and not (key == "DELU" and _all_heavy_elements(structure, tokens)):
            return f"{key} on named atoms"
    elif key == "DEFS":
        if any(abs(float(v) - d) > 1e-9 for v, d in zip(tokens[1:], DEFS, strict=False)):
            return "DEFS other than the defaults"
        return None
    elif (
        key == "CONN"
        and residue_class(tokens[0].partition("_")[2]) in WATER
        and tokens[1:2] == ("0",)
    ):
        return None  # no bonds to a water, which the restraint pairs already assume
    elif key == "WGHT" and last:
        if any(
            abs(number(tokens, i, f"weight {name}") - d) > 1e-6
            for i, (name, d) in enumerate(zip("cdef", WGHT_CDEF, strict=True), 3)
            if i < len(tokens)
        ):
            return "WGHT c, d, e, f"
    elif key == "MERG" and last:
        if not (len(tokens) > 1 and tokens[1] in ("2", "2.0", "3", "3.0")):
            return "MERG other than 2 or 3"
    elif key == "OMIT":
        if not (len(tokens) == 4 and all(is_int(t) for t in tokens[1:])):
            return "OMIT s 2theta"
    elif key in ("DFIX", "DANG", "SADI", "FLAT"):
        if any(_EQUIVALENT_ATOM.search(t) for t in tokens[1:]):
            return f"{key} on symmetry-equivalent atoms (EQIV _$n)"
    elif key == "SPEC" and len(tokens) > 1 and abs(float(tokens[1]) - 0.2) > 1e-9:
        return "SPEC other than 0.2"
    return None if key in known else key


def _default_hklf(tokens: tuple[str, ...]) -> bool:
    """Whether an ``HKLF`` card is ``HKLF 4`` with scale 1, the identity matrix and ``sm`` 1."""
    default = (4, 1, 1, 0, 0, 0, 1, 0, 0, 0, 1, 1)
    return (
        len(tokens) <= len(default) + 1
        and tokens[1:2] == ("4",)
        and all(is_float(t) and float(t) == d for t, d in zip(tokens[1:], default, strict=False))
    )


def _all_heavy_elements(structure: Structure, tokens: tuple[str, ...]) -> bool:
    """Whether the atom list is ``$El_*`` for every non-hydrogen element (every heavy atom)."""
    listed = {t[1:].split("_")[0].upper() for t in tokens[1:] if t.startswith("$")}
    present = {a.element.upper() for a in structure.atoms} - {"H", "D"}
    return len(listed) == len([t for t in tokens[1:] if not is_float(t)]) and present <= listed
