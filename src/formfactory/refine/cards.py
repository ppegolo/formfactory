"""What the refinement routes make alike of the SHELX cards the reader leaves undecoded.

The engine (:class:`~formfactory.refine.engine.refinement.problem.RefinementProblem`) and the
dynamical route (:class:`~formfactory.refine.dynamical.problem.DynamicalProblem`) refuse a model
with a card they would silently ignore; the cards without effect on either, the forms of
``AFIX`` and the message of the refusal are shared.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from formfactory.structure.structure import Afix

#: solver, output and bookkeeping cards with no effect on the model or the data (``EQIV`` only
#: names symmetry operations; the engine refuses its ``_$n`` atoms in the restraints)
NO_EFFECT = {
    "L.S.",
    "CGLS",
    "BLOC",
    "DAMP",
    "LIST",
    "FMAP",
    "PLAN",
    "ACTA",
    "BOND",
    "CONF",
    "WPDB",
    "MORE",
    "TEMP",
    "SIZE",
    "SPEC",
    "HTAB",
    "MPLA",
    "RTAB",
    "WIGL",
    "STIR",
    "ABIN",
    "EQIV",
    "MOLE",
    "GRID",
}


def afix_problem(afix: Afix, dynamical: bool) -> str | None:
    """What a route does not implement of an ``AFIX mn d sof U`` card.

    Args:
        afix: The card.
        dynamical: For the dynamical route, which has no rigid groups.

    Returns:
        The form the route does not implement, ``None`` if it implements the card.
    """
    m, n = afix.m, afix.n
    if afix.further:
        return "AFIX with sof or U"
    if dynamical and n in (5, 6, 9):
        return "AFIX n = 5, 6 or 9 (rigid groups)"
    if n in (1, 2, 4, 8):
        return "AFIX n = 1, 2, 4 or 8 (held coordinates, sof and U, or a refined X-H distance)"
    if m in (10, 11) or m > 16:
        return "AFIX m = 10, 11 or 17 and above (Cp*, naphthalene and FRAG groups)"
    if m in (5, 6) and n not in (5, 6, 9):
        return "AFIX m = 5 or 6 other than with n = 5, 6 or 9"
    return None


def refusal(unknown: dict[str, int], route: str) -> str:
    """The message that refuses a model with the cards a route does not implement.

    Args:
        unknown: How many times the model uses each card or form the route does not implement.
        route: ``"engine"`` or ``"dynamical route"``.

    Returns:
        The message, which lists them.
    """
    hint = (
        "; HFIX needs its hydrogens as atoms: run SHELXL with L.S. 0 and take the .res"
        if "HFIX" in unknown
        else ""
    )
    return (
        f"the {route} does not implement: "
        + ", ".join(f"{k} ({n}x)" for k, n in sorted(unknown.items()))
        + hint
    )
