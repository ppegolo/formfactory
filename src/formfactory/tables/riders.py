"""The riding hydrogens whose table columns Olex2 pairs with the wrong positions.

For ``AFIX 137`` and ``AFIX 23`` groups Olex2 rebuilds the hydrogens in its own order when it
first refines a model, and NoSpherA2 looks the table columns up by label, so two hydrogens of a
group get each other's form factors. Whether a group is rebuilt in the opposite sense follows the
handedness of the hydrogens in the file. ``AFIX 33`` is rebuilt from the neighbours, so it is
always at risk.
"""

from __future__ import annotations

from itertools import groupby

import numpy as np

from formfactory.structure.geometry import heavy_neighbours
from formfactory.structure.structure import Structure

# hydrogens of the groups Olex2 rebuilds, by AFIX (m, n)
_SIZES = {(13, 7): 3, (2, 3): 2, (3, 3): 3}


def exchange_risk(structure: Structure) -> list[str]:
    """Describe the riding groups on which Olex2 pairs hydrogens with each other's columns.

    A group of three hydrogens (``AFIX 137``) is at risk when ``(H1-P).((H2-P)x(H3-P)) <= 0``
    for the pivot ``P``; a group of two (``AFIX 23``) when ``(H1-P).((H2-P)x(N-P)) >= 0``, with
    ``N`` the heavy neighbour of ``P`` of lowest index, and also when ``N`` is not unique (a
    disordered neighbour) or missing. Every ``AFIX 33`` group is at risk.

    Args:
        structure: Parsed SHELX model.

    Returns:
        One ``"AFIX code on pivot: hydrogens"`` string per group at risk, in file order; empty
        when the model has no such group.
    """
    atoms = structure.atoms
    return [
        f"AFIX {m}{n} on {atoms[pivot].label}: " + " ".join(atoms[k].label for k in hydrogens)
        for (m, n), pivot, hydrogens in _groups_at_risk(structure)
    ]


def olex2_order(structure: Structure) -> list[int]:
    """For each atom, the atom whose label its table column is written under for Olex2.

    Olex2 pairs the label of the second and third hydrogen of an ``AFIX 137`` group, and of the
    two of an ``AFIX 23`` group, with the position the file gives to the other one, so the
    columns of these hydrogens are exchanged in a table that Olex2 reads. The groups of
    :func:`exchange_risk` are exchanged, except ``AFIX 33``, which Olex2 rebuilds at other
    positions than the file's.

    Args:
        structure: Parsed SHELX model.

    Returns:
        A permutation of the atom indices, the identity where nothing is exchanged.
    """
    order = list(range(len(structure.atoms)))
    for afix, _, hydrogens in _groups_at_risk(structure):
        if afix != (3, 3):
            order[hydrogens[-2]], order[hydrogens[-1]] = hydrogens[-1], hydrogens[-2]
    return order


def _groups_at_risk(structure: Structure) -> list[tuple[tuple[int, int], int, list[int]]]:
    """The ``((m, n) of AFIX, pivot, hydrogens)`` of the groups of :func:`exchange_risk`."""
    atoms = structure.atoms
    groups = []
    for (afix, pivot), indices in groupby(
        range(len(atoms)), lambda k: ((atoms[k].afix_m, atoms[k].afix_n), atoms[k].pivot)
    ):
        run = list(indices)
        size = _SIZES.get(afix)
        if size is None or pivot is None:
            continue
        groups += [(afix, pivot, run[k : k + size]) for k in range(0, len(run) - size + 1, size)]
    if not groups:
        return []
    xyz = structure.frac @ structure.cell.matrix
    neighbours = heavy_neighbours(structure) if any(g[0] == (2, 3) for g in groups) else None
    return [
        (afix, pivot, hydrogens)
        for afix, pivot, hydrogens in groups
        if afix == (3, 3) or _at_risk(structure, xyz, neighbours, pivot, hydrogens)
    ]


def _at_risk(
    structure: Structure,
    xyz: np.ndarray,
    neighbours: list | None,
    pivot: int,
    hydrogens: list[int],
) -> bool:
    """The sign test of :func:`exchange_risk` for one group of two or three hydrogens."""
    p = xyz[pivot]
    first, second = (xyz[k] - p for k in hydrogens[:2])
    if len(hydrogens) == 3:
        return not (first @ np.cross(second, xyz[hydrogens[2]] - p)) > 0
    assert neighbours is not None
    partners = neighbours[pivot]
    if not partners or (
        structure.atoms[pivot].part == 0 and any(structure.atoms[j].part for j, _ in partners)
    ):
        return True
    j, shift = min(partners, key=lambda partner: partner[0])
    return not (first @ np.cross(second, xyz[j] + shift - p)) < 0
