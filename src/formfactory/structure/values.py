"""The values of a model: positions, displacement parameters and occupancies, as SHELXL starts.

:func:`model_values` evaluates what the instructions say every atom is before any refinement:
riders at the distance their ``AFIX`` card gives and following their pivot, the atoms of a rigid
group following its first atom, atoms on special positions on their site with a ``U`` of its
symmetry, riding ``U_iso`` from their parent's ``U_eq``, occupancies from the free variables and
the share of the site on a special position. The ``.fab`` term is evaluated at its values; the
engine and the dynamical route build their parameters
(:class:`~formfactory.refine.parameters.StructureParameters`) from the
parts it computes them from: the written positions, the riders placed at their distance and
their offsets, the offsets of the rigid groups, the maps onto the sites and the ``U`` as written.
How the values are refined (which are parameters and which follow from them) belongs there.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.cell import adp_cif_to_cartesian
from formfactory.structure.constants import DEFAULT_UISO
from formfactory.structure.geometry import site_projection, site_u_projection, special_positions
from formfactory.structure.structure import occupancies

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure


@dataclass(frozen=True, eq=False)
class ModelValues:
    """The values of a model's atoms before any refinement.

    Attributes:
        x: Cartesian positions, ``(n, 3)``, Å.
        u: Cartesian ``U`` of every atom, ``(n, 6)``: U11 U22 U33 U12 U13 U23, Å².
        occupancy: Site occupancies, ``(n,)``.
        special: The atoms on special positions and the Cartesian operations ``(R, t)`` that fix
            each, as :func:`~formfactory.structure.geometry.special_positions` gives them.
        written_x: The Cartesian positions as written, ``(n, 3)``, from which :attr:`x` follows.
        placed_x: :attr:`written_x` with the riders whose ``AFIX`` card gives a distance placed at
            it (:func:`at_afix_distance`), ``(n, 3)``.
        ride_offset: The offset of every rider from its pivot, ``placed_x`` of the rider minus
            ``written_x`` of the pivot, ``(n, 3)``; zero for an atom that does not ride.
        group_offset: The written offset of every atom of a rigid group other than its first
            from that first atom, ``(n, 3)``; zero for the other atoms.
        site_x: The map ``x -> M x + c`` onto its site of every atom of :attr:`special`,
            ``(M, c)`` (:func:`~formfactory.structure.geometry.site_projection`).
        site_u: The map ``U -> N U`` onto the symmetry of its site of every anisotropic atom of
            :attr:`special`, ``(6, 6)``
            (:func:`~formfactory.structure.geometry.site_u_projection`).
        own_u: The Cartesian ``U`` of every atom with its own as written, ``(n, 6)`` (an
            isotropic one in the first three, zero for a riding ``U_iso``), from which :attr:`u`
            follows.
    """

    x: np.ndarray
    u: np.ndarray
    occupancy: np.ndarray
    special: dict[int, list[tuple[np.ndarray, np.ndarray]]]
    written_x: np.ndarray
    placed_x: np.ndarray
    ride_offset: np.ndarray
    group_offset: np.ndarray
    site_x: dict[int, tuple[np.ndarray, np.ndarray]]
    site_u: dict[int, np.ndarray]
    own_u: np.ndarray


def at_afix_distance(structure: Structure, x: np.ndarray, riders: np.ndarray) -> np.ndarray:
    """Positions with the riders whose ``AFIX mn d`` card gives ``d`` (``m > 0``) at that distance.

    Each such rider moves along its offset from its pivot.

    Args:
        structure: The model, for the ``AFIX`` codes and pivots of the riders.
        x: Cartesian positions of every atom, ``(n, 3)``.
        riders: Indices of the atoms to place.

    Returns:
        ``x``, or a copy with the riders placed.
    """
    atoms = structure.atoms
    d = np.array([(atoms[h].afix_d or 0.0) if atoms[h].afix_m > 0 else 0.0 for h in riders])
    if not (d > 0).any():
        return x
    pivots = np.array([atoms[h].pivot for h in riders])
    x = x.copy()
    off = x[riders] - x[pivots]
    scale = np.where(d > 0, d / np.linalg.norm(off, axis=1), 1.0)
    x[riders] = x[pivots] + scale[:, None] * off
    return x


def model_values(structure: Structure) -> ModelValues:
    """The positions, ``U`` and occupancies of a model as SHELXL has them before its first cycle.

    A rider whose ``AFIX`` card gives ``d`` is placed at that distance from its pivot, along its
    written offset (:func:`at_afix_distance`). Every rider then follows its pivot, wherever the
    pivot is placed, with that offset from the pivot as written, and a rigid group's atoms follow
    its first atom with their written offsets. An atom on a special position whose coordinates
    carry no code (held or free variable) and that neither rides nor follows a rigid group is
    moved onto its site, and an anisotropic ``U`` without a code is given the site's symmetry
    (:func:`~formfactory.structure.geometry.site_projection`,
    :func:`~formfactory.structure.geometry.site_u_projection`). A riding ``U_iso`` written ``-f`` is
    ``f`` times the ``U_eq`` of its parent. An occupancy code ``10 m + p`` with ``|m| > 1`` is
    ``p fv(m)`` (``p (fv(-m) - 1)`` for a negative ``m``), and the default ``11`` of an atom on a
    special position outside a negative ``PART`` is the share of the site, one over the number of
    operations that fix it.

    Args:
        structure: The model.

    Returns:
        The values.

    Raises:
        InputError: A riding ``U_iso`` has no parent atom before it.
    """
    atoms = structure.atoms
    n = len(atoms)
    pivot = np.array([a.pivot if a.pivot is not None else -1 for a in atoms], dtype=int)
    group = np.array([a.group if a.group is not None else -1 for a in atoms], dtype=int)
    dependent = np.flatnonzero((group >= 0) & (group != np.arange(n)))
    riders = np.flatnonzero(pivot >= 0)
    written = structure.frac @ structure.cell.matrix
    placed = at_afix_distance(structure, written, riders)
    special = special_positions(structure)
    site_x = {i: site_projection(structure, special[i]) for i in special}
    site_u = {
        i: site_u_projection(structure, special[i]) for i in special if atoms[i].aniso is not None
    }
    ride_offset = np.zeros((n, 3))
    ride_offset[riders] = placed[riders] - written[pivot[riders]]
    group_offset = np.zeros((n, 3))
    group_offset[dependent] = written[dependent] - written[group[dependent]]

    x = placed.copy()
    site = [i for i in special if pivot[i] < 0 and i not in dependent and not atoms[i].frac_fixed]
    if site:
        maps = [site_x[i] for i in site]
        x[site] = (np.array([m for m, _ in maps]) * x[site][:, None]).sum(axis=2) + np.array(
            [c for _, c in maps]
        )
    x[dependent] = x[group[dependent]] + group_offset[dependent]
    # a rider whose pivot rides follows it once the pivot is placed
    depth = np.zeros(n, dtype=int)
    for r in riders:
        depth[r] = depth[pivot[r]] + 1
    for level in range(1, depth.max(initial=0) + 1):
        r = riders[depth[riders] == level]
        x[r] = x[pivot[r]] + ride_offset[r]

    aniso = np.flatnonzero([a.aniso is not None for a in atoms])
    ride_u = np.flatnonzero([a.ride_u for a in atoms])
    iso = np.setdiff1d(np.flatnonzero([a.aniso is None for a in atoms]), ride_u)
    parent = structure.ride_parent[ride_u]
    if (parent < 0).any():
        raise InputError(
            f"{atoms[ride_u[parent < 0][0]].label}: riding U_iso without a preceding parent"
        )
    u_cart = adp_cif_to_cartesian(
        np.array([atoms[i].aniso for i in aniso]).reshape(-1, 3, 3), structure.cell
    )
    own_u = np.zeros((n, 6))
    own_u[aniso] = u_cart[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    own_u[iso, :3] = np.array(
        [DEFAULT_UISO if atoms[i].uiso is None else atoms[i].uiso for i in iso]
    )[:, None]
    u = own_u.copy()
    on_site = [i for i in site_u if not atoms[i].adp_fixed]
    if on_site:
        u_maps = np.array([site_u[i] for i in on_site])
        u[on_site] = (u_maps * u[on_site][:, None]).sum(axis=2)
    factor = -np.array([atoms[i].uiso for i in ride_u], dtype=float)
    u[ride_u, :3] = (factor * u[parent, :3].mean(axis=1))[:, None]

    occupancy = occupancies(structure, special)
    return ModelValues(
        x, u, occupancy, special, written, placed, ride_offset, group_offset, site_x, site_u, own_u
    )
