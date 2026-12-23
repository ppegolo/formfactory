"""What the engine refines of a model beyond its values, and the reflections it refines against.

:meth:`RefinementProblem.of` reads the cards the reader leaves undecoded
(:attr:`~formfactory.structure.structure.Structure.undecoded`): the restraints
(``restraint_cards``), the values of the other cards (``instructions``), and it computes the free
and tied parameters (:class:`~formfactory.refine.parameters.Constraints`). It refuses a model with
a card the engine would silently ignore (``refusals``) and one whose values the engine cannot
parametrise; nothing else in the engine does.
:meth:`RefinementProblem.select` selects the reflections.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.refine.cards import refusal
from formfactory.refine.engine.refinement.instructions import (
    friedel_merged,
    selection,
    shelx_exti,
    shelx_swat,
    shelx_weight,
    xnpd_minimum,
)
from formfactory.refine.engine.refinement.refusals import unimplemented
from formfactory.refine.engine.refinement.restraint_cards import (
    adp_restraint_cards,
    parse_restraints,
    parse_simu,
    shelx_sump,
)
from formfactory.shelxl.instructions import check_plain_abin
from formfactory.structure.cards import is_float, twin_laws
from formfactory.structure.structure import unreadable
from formfactory.structure.symmetry import hkl_code

if TYPE_CHECKING:
    from formfactory.refine.engine.refinement.restraints import (
        AdpEsds,
        Restraint,
        SimilarAdpRestraint,
        SumRestraint,
    )
    from formfactory.refine.parameters import Constraints
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.structure import Structure
    from formfactory.structure.symmetry import SymOps


@dataclass(frozen=True, eq=False)
class RefinementProblem:
    """A model as the engine refines it: the structure and what its instructions add to it.

    Built by :meth:`of`, which refuses what the engine cannot refine. The model is held once, by
    ``constraints`` (:attr:`structure`), and every field is read from it, so the problem has no
    field that replaces the model alone; the problem of another model is :meth:`of` that model.

    Attributes:
        swat: Whether the diffuse-solvent ``g`` and ``U`` (``SWAT``) are refined.
        constraints: The free, held and tied parameters of the model, with the model,
            ``riding`` and ``refine_h_positions``.
        weight: ``(a, b)`` of the last ``WGHT`` card; SHELX's ``(0.1, 0)`` without one.
        exti: The ``EXTI`` extinction parameter of the last card; ``None`` without one.
        swat_card: The ``(g, U)`` of the last ``SWAT`` card (``SWAT_START`` for a value it
            leaves out); ``None`` without one.
        sump: The ``SUMP`` restraints on the free variables.
        u_floor: The ``XNPD`` floor on the principal mean-square displacements, Å^2; ``None``
            without the card.
        adp: The esds of the ``RIGU``, ``DELU`` and ``ISOR`` restraints by card name with its
            residue qualifier, for the cards present.
        geometry: The ``DFIX``, ``DANG``, ``SADI`` and ``FLAT`` restraints.
        simu: The ``SIMU`` restraints.
        friedel_merged: Whether SHELXL merges Friedel opposites (``MERG 3``).
        omit: The ``(h, k, l)`` of every ``OMIT h k l`` card, ``(n, 3)``.
        shel: ``(d_max, d_min)`` of the last ``SHEL`` card, Å; ``None`` without one.
        abin: Whether the model has an ``ABIN`` card.
        twin_laws: The index law of the twin component after the first, as
            :func:`~formfactory.structure.cards.twin_laws` gives it; empty without ``TWIN``.
        basf: The values of the ``BASF`` cards, in file order.
    """

    swat: bool
    constraints: Constraints
    weight: tuple[float, float]
    exti: float | None
    swat_card: tuple[float, float] | None
    sump: tuple[SumRestraint, ...]
    u_floor: float | None
    adp: dict[str, AdpEsds]
    geometry: tuple[Restraint, ...]
    simu: tuple[SimilarAdpRestraint, ...]
    friedel_merged: bool
    omit: np.ndarray
    shel: tuple[float, float] | None
    abin: bool
    twin_laws: tuple[np.ndarray, ...]
    basf: tuple[float, ...]

    @classmethod
    def of(
        cls,
        structure: Structure,
        *,
        swat: bool | None = False,
        refine_h_positions: bool | str | Sequence[int] = False,
        riding: str = "idealised",
    ) -> RefinementProblem:
        """The problem of a model, refused when the engine cannot refine it.

        A restraint is refused as the readers of
        ``formfactory.refine.engine.refinement.restraint_cards`` refuse it, and values the engine
        cannot parametrise as
        :class:`~formfactory.refine.parameters.Constraints` refuses them. The warnings about the
        restraint cards go to the logger of that module.

        Args:
            structure: The model.
            swat: Whether the diffuse-solvent ``g`` and ``U`` are refined, which makes the
                ``SWAT`` card implemented; ``None``: when the model has a ``SWAT`` card.
            refine_h_positions: Which riding hydrogens instead refine their own position:
                ``False`` (none), ``True``/``"all"``, ``"ordered"`` (hydrogens of ``PART 0``
                atoms only), or a collection of atom indices.
            riding: ``"translate"`` (riders keep their input offset from the pivot) or
                ``"idealised"`` (SHELX ``AFIX`` groups idealised from the pivot's neighbours).

        Returns:
            The problem.

        Raises:
            InputError: An ``ABIN`` card of the instruction file (not of an include) has
                arguments, a field of the ``TWIN``, ``BASF``, ``DEFS`` or ``SPEC`` cards is not a
                number, or a restraint names no atom.
            UnsupportedModel: A ``TWIN`` card that :func:`~formfactory.structure.cards.twin_laws`
                refuses, or one with other than two components or without ``BASF``; a card or
                form the engine does not implement
                (``formfactory.refine.engine.refinement.refusals.unimplemented``); a restraint or
                values the engine cannot refine, as above. ``EXTI`` with ``SWAT`` or ``TWIN`` is
                refused by :func:`~formfactory.refine.compatibility.check`.
            ValueError: ``riding`` is not one of its values.
        """
        from formfactory.refine.parameters import Constraints

        keys = {c.key for c in structure.undecoded}
        check_plain_abin(structure)
        if riding not in ("translate", "idealised"):
            raise ValueError(f"riding must be 'translate' or 'idealised', not {riding!r}")
        swat_card = shelx_swat(structure)
        if swat is None:
            swat = swat_card is not None
        laws, count = twin_laws(structure)
        if structure.twin:
            if count != 2:
                raise UnsupportedModel("TWIN with other than two components")
            if not any(len(tokens) > 1 for tokens in structure.basf):
                raise UnsupportedModel("TWIN without BASF")
        if unknown := unimplemented(structure, swat):
            raise UnsupportedModel(refusal(unknown, "engine"))
        for tokens in structure.basf:
            if not all(is_float(t) for t in tokens[1:]):
                raise InputError(unreadable(tokens))
        omit, shel = selection(structure)
        geometry = parse_restraints(structure)
        constraints = Constraints.of(
            structure, riding=riding, refine_h_positions=refine_h_positions
        )
        sump = shelx_sump(structure)
        simu = parse_simu(structure)
        return cls(
            swat=swat,
            constraints=constraints,
            weight=shelx_weight(structure),
            exti=shelx_exti(structure),
            swat_card=swat_card,
            sump=tuple(sump),
            u_floor=xnpd_minimum(structure),
            adp=adp_restraint_cards(structure),
            geometry=tuple(geometry),
            simu=tuple(simu),
            friedel_merged=friedel_merged(structure),
            omit=omit,
            shel=shel,
            abin="ABIN" in keys,
            twin_laws=laws,
            basf=tuple(float(v) for tokens in structure.basf for v in tokens[1:]),
        )

    @property
    def structure(self) -> Structure:
        """The model.

        Returns:
            The model of :attr:`constraints`.
        """
        return self.constraints.structure

    @property
    def refine_h_positions(self) -> bool | str | Sequence[int]:
        """Which riding hydrogens instead refine their own position.

        Returns:
            As given to :meth:`of`.
        """
        return self.constraints.refine_h_positions

    @property
    def merge_group(self) -> SymOps:
        """The space-group operations, plus the inversion when ``friedel_merged``.

        Returns:
            The group under which the data are merged.
        """
        operations = self.structure.operations
        return operations.laue if self.friedel_merged else operations

    def select(self, data: Reflections) -> Reflections:
        """The reflections SHELXL refines against.

        Without the systematically absent ones (rejected on reading), those ``OMIT h k l``
        names and those outside the ``SHEL dmax dmin`` resolution range (Å; SHELXL default: no
        limit). As in SHELXL, a card names a reflection only by the index it is listed under
        (the :meth:`~formfactory.structure.symmetry.SymOps.representative` of its orbit under
        :attr:`merge_group`); an equivalent index, or the Friedel mate in a non-centrosymmetric
        group, omits nothing.

        Args:
            data: Reflections to filter.

        Returns:
            The filtered reflections.
        """
        structure = self.structure
        keep = ~structure.operations.absent(data.hkl)
        if not keep.all():
            data = data.select(keep)
        keep = np.ones(len(data.hkl), dtype=bool)
        if len(self.omit):
            group = self.merge_group
            keep &= ~np.isin(hkl_code(group.representative(data.hkl)), hkl_code(self.omit))
        if self.shel is not None:
            d_max, d_min = self.shel
            d = 2 * np.pi / np.linalg.norm(structure.cell.q(np.asarray(data.hkl)), axis=1)
            keep &= (d <= d_max) & (d >= d_min)
        return data if keep.all() else data.select(keep)
