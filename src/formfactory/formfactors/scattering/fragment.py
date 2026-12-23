"""Pieces of the asymmetric unit predicted as isolated molecules.

A ``fragment`` setting names its atoms by label (:func:`find_atom`) and bond shell
(:func:`bond_shell`), and :func:`capped_fragment` caps the bonds it cuts with hydrogen atoms;
:func:`symmetry_bonded_atoms` finds the molecules that ``unit="molecule"`` cannot isolate.
"""

from __future__ import annotations

from collections import deque
from typing import NamedTuple

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.constants import COVALENT_RADII
from formfactory.structure.geometry import BOND_TOLERANCE, covalent_radii, neighbour_pairs
from formfactory.structure.structure import Structure


def symmetry_bonded_atoms(structure: Structure) -> list[int]:
    """The atoms bonded to a symmetry copy of another atom of the asymmetric unit.

    A molecule on a special position, or one made of symmetry-equivalent halves, is cut by the
    asymmetric unit. The copy of an atom that lies on its own site (an atom on a symmetry
    element) is the atom itself and does not count.

    Args:
        structure: Parsed SHELX model.

    Returns:
        Indices into ``structure.atoms``, sorted.
    """
    pairs = neighbour_pairs(
        structure,
        BOND_TOLERANCE,
        radii=COVALENT_RADII,
        symmetry=True,
        wrap=True,
        min_distance=0.1,
        self_images=True,
    )
    ops = structure.operations
    moved = np.einsum("mab,mb->ma", ops.rot[pairs.symmetry], structure.frac[pairs.j])
    gap = moved + ops.trans[pairs.symmetry] - structure.frac[pairs.j]
    gap -= np.round(gap)
    # a copy within 0.1 Å of the atom's own site is the atom on a symmetry element
    on_site = np.linalg.norm(gap @ structure.cell.matrix, axis=1) < 0.1
    copies = (pairs.symmetry != 0) & ~on_site
    return sorted(set(pairs.i[copies].tolist()))


def find_atom(structure: Structure, reference: str) -> int:
    """The index of the atom a ``LABEL`` or ``LABEL_RESNUMBER`` reference names.

    Args:
        structure: Parsed SHELX model.
        reference: An atom label, or label and residue number as SHELX writes the atom of a
            residue (``FE_54``); the case does not matter.

    Returns:
        The index into ``structure.atoms``.

    Raises:
        InputError: No atom or more than one atom has that name.
    """
    label, sep, number = reference.upper().partition("_")
    hits = [
        i
        for i, a in enumerate(structure.atoms)
        if a.label.upper() == label and (not sep or a.residue.split("_")[1:2] == [number])
    ]
    if not hits:
        raise InputError(f"fragment: no atom {reference}")
    if len(hits) > 1:
        raise InputError(
            f"fragment: {len(hits)} atoms are called {reference}; "
            "name the residue as LABEL_RESNUMBER"
        )
    return hits[0]


def bond_shell(structure: Structure, atom: int, bonds: int) -> list[int]:
    """An atom and the non-hydrogen PART 0 atoms within ``bonds`` bonds of it.

    Args:
        structure: Parsed SHELX model.
        atom: Index of the central atom.
        bonds: Number of bonds to follow; 0 gives the atom alone.

    Returns:
        The indices, sorted.
    """
    pairs = neighbour_pairs(structure, BOND_TOLERANCE, radii=COVALENT_RADII, wrap=True)
    reachable = (structure.numbers != 1) & (structure.parts == 0)
    neighbours: dict[int, list[int]] = {}
    for i, j in zip(pairs.i.tolist(), pairs.j.tolist(), strict=True):
        if reachable[j]:
            neighbours.setdefault(i, []).append(j)
    shell = {atom}
    for _ in range(bonds):
        shell |= {j for i in shell for j in neighbours.get(i, [])}
    return sorted(shell)


class CappedFragment(NamedTuple):
    """A fragment of the asymmetric unit as an isolated molecule, as ``capped_fragment`` makes it.

    Attributes:
        indices: Index into ``structure.atoms`` of each atom of the fragment, sorted.
        numbers: Atomic number of every atom of the molecule: the fragment's, then the caps.
        positions: Cartesian positions of those atoms, Å, shape ``(len(numbers), 3)``.
    """

    indices: list[int]
    numbers: np.ndarray
    positions: np.ndarray


def capped_fragment(structure: Structure, atoms: list[int]) -> CappedFragment:
    """Some atoms of the asymmetric unit as an isolated molecule with hydrogen caps on cut bonds.

    The hydrogen atoms bonded to the atoms join the fragment. Every bond from a fragment atom
    to a heavy atom outside the fragment ends in a hydrogen cap along that bond, at the bond
    length scaled by the ratio of the covalent radii: with ``r_X``, ``r_Y`` and ``r_H`` the
    radii of the fragment atom X, the atom Y that is cut away and hydrogen, the X-H distance is
    ``d(X, Y) (r_X + r_H) / (r_X + r_Y)``. A cut at a bond of the usual length gives the usual
    X-H length (1.1 Å for C-C cut at 1.53 Å), and a bond longer or shorter than usual gives a
    proportionally longer or shorter cap. Hydrogen atoms and bonds are those of PART 0 and
    PART 1; the other alternate conformers are left out. Bonds are those of the asymmetric unit
    (atoms bonded to a symmetry copy of it are not seen), as for ``molecule_components``.

    Args:
        structure: Parsed SHELX model.
        atoms: Indices of the fragment's atoms; all PART 0, together one bonded molecule.

    Returns:
        The fragment.

    Raises:
        InputError: An atom is disordered (not PART 0), or the atoms with their hydrogen atoms
            are not one bonded molecule.
    """
    parts = structure.parts
    if any(parts[i] != 0 for i in atoms):
        raise InputError("fragment atoms must not be disordered (PART 0)")
    n = len(structure.atoms)
    pairs = neighbour_pairs(structure, BOND_TOLERANCE, radii=COVALENT_RADII, wrap=True)
    hydrogen = structure.numbers == 1
    inside = np.zeros(n, dtype=bool)
    inside[atoms] = True
    joins = inside[pairs.i] & hydrogen[pairs.j] & (parts[pairs.j] <= 1)
    inside[pairs.j[joins]] = True
    wrapped = structure.frac % 1.0
    cell = structure.cell.matrix
    neighbours: dict[int, list[int]] = {}
    for k, i in enumerate(pairs.i.tolist()):
        neighbours.setdefault(i, []).append(k)
    members = np.flatnonzero(inside)
    unwrapped = {int(members[0]): structure.frac[members[0]]}
    queue = deque(unwrapped)
    while queue:
        i = queue.popleft()
        for k in neighbours.get(i, []):
            j = int(pairs.j[k])
            if inside[j] and j not in unwrapped:
                unwrapped[j] = unwrapped[i] - wrapped[i] + wrapped[j] + pairs.shift[k]
                queue.append(j)
    if len(unwrapped) != len(members):
        raise InputError("the fragment is not one bonded molecule")
    radius = covalent_radii(structure.atoms)
    indices = members.tolist()
    positions = [unwrapped[i] @ cell for i in indices]
    caps = []
    for cut in np.flatnonzero(
        inside[pairs.i] & ~hydrogen[pairs.i] & ~inside[pairs.j] & (parts[pairs.j] <= 1)
    ):
        i, j = int(pairs.i[cut]), int(pairs.j[cut])
        bond = (wrapped[j] + pairs.shift[cut] - wrapped[i]) @ cell
        scale = (radius[i] + COVALENT_RADII["H"]) / (radius[i] + radius[j])
        caps.append(unwrapped[i] @ cell + scale * bond)
    numbers = np.concatenate([structure.numbers[indices], np.ones(len(caps), dtype=int)])
    return CappedFragment(indices, numbers, np.array(positions + caps))
