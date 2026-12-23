"""The model as the dynamical route refines it, and the one place that route refuses a model.

The route refines the positions and displacement parameters of the structure with the riding
groups (translated with their pivot; no rigid groups) and the fixed codes. It holds the
occupancies and the free variables at their input values, refines no restraint, extinction, twin
or solvent parameter and takes its reflections and weights from the data files.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

from formfactory.core.errors import UnsupportedModel
from formfactory.refine.cards import NO_EFFECT, afix_problem, refusal

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure

#: the cards the reader leaves undecoded that the dynamical route reads
IMPLEMENTED = {"TITL", "UNIT"}
#: cards it leaves out: its reflections come from the data files, its weights are Jana's
#: (``formfactory.refine.dynamical.bloch.INSTABILITY``), and it has no restraints for ``DEFS`` and
#: ``CONN`` to scale
IGNORED = {"WGHT", "MERG", "SHEL", "OMIT", "DEFS", "CONN"}


@dataclass(frozen=True, eq=False)
class DynamicalProblem:
    """A model as the dynamical route refines it.

    Attributes:
        structure: The model.
        ignored: The cards of ``IGNORED`` the model has.
        held: What SHELXL would refine that the route holds at its input value: the occupancy
            of each atom written without a fixed code, and each free variable the model uses.
    """

    structure: Structure
    ignored: tuple[str, ...]
    held: tuple[str, ...]

    @classmethod
    def of(cls, structure: Structure) -> DynamicalProblem:
        """The problem of a model, refused when the dynamical route cannot refine it.

        Args:
            structure: The model.

        Returns:
            The problem.

        Raises:
            UnsupportedModel: Listing the cards outside ``IMPLEMENTED``, ``IGNORED`` and
                ``NO_EFFECT`` (``ABIN`` too), among them ``TWIN`` and ``BASF``, a ``SPEC`` other
                than 0.2, and the ``AFIX`` forms it does not implement
                (:func:`~formfactory.refine.cards.afix_problem`), every rigid group among them.
        """
        unknown: dict[str, int] = {}
        for card in structure.undecoded:
            key, tokens = card.key, card.tokens
            if key in IGNORED:
                continue
            if key not in (IMPLEMENTED | NO_EFFECT) - {"ABIN"}:
                unknown[key] = unknown.get(key, 0) + 1
            elif key == "SPEC" and len(tokens) > 1 and abs(float(tokens[1]) - 0.2) > 1e-9:
                unknown["SPEC other than 0.2"] = 1
        for afix in structure.afix:
            if problem := afix_problem(afix, dynamical=True):
                unknown[problem] = unknown.get(problem, 0) + 1
        if structure.twin:
            unknown["TWIN"] = len(structure.twin)
        if structure.basf:
            unknown["BASF"] = len(structure.basf)
        if unknown:
            raise UnsupportedModel(refusal(unknown, "dynamical route"))
        keys = {c.key for c in structure.undecoded}
        atoms = structure.atoms
        variables = {
            abs(m) for a in atoms for m in (a.occupancy_m, *a.frac_code, *a.adp_code) if abs(m) > 1
        }
        held = [f"the occupancy of {a.label}" for a in atoms if a.occupancy_m == 0]
        held += [f"free variable {k}" for k in sorted(variables)]
        return cls(structure, tuple(sorted(keys & IGNORED)), tuple(held))
