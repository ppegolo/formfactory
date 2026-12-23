"""Space-group operations, unit-cell expansion, equivalent reflections and disorder."""

from __future__ import annotations

import itertools
import re
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.cell import Cell
from formfactory.structure.constants import COVALENT_RADII

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure

#: Lattice centring translations by SHELX ``LATT`` number (sign = centrosymmetry).
CENTRING: dict[int, list[tuple[float, float, float]]] = {
    1: [(0, 0, 0)],
    2: [(0, 0, 0), (0.5, 0.5, 0.5)],
    3: [(0, 0, 0), (2 / 3, 1 / 3, 1 / 3), (1 / 3, 2 / 3, 2 / 3)],
    4: [(0, 0, 0), (0, 0.5, 0.5), (0.5, 0, 0.5), (0.5, 0.5, 0)],
    5: [(0, 0, 0), (0, 0.5, 0.5)],
    6: [(0, 0, 0), (0.5, 0, 0.5)],
    7: [(0, 0, 0), (0.5, 0.5, 0)],
}

_HKL_BITS = 21
_HKL_OFFSET = 1 << (_HKL_BITS - 1)


def hkl_code(hkl: np.ndarray) -> np.ndarray:
    """One int64 per Miller index, ordered like the ``(h, k, l)`` tuple.

    Args:
        hkl: Miller indices, each in ``[-2**20, 2**20 - 1]``, shape ``(..., 3)``.

    Returns:
        The codes, shape ``(...)``, three 21-bit fields; ``hkl_from_code`` inverts them.
    """
    hkl = np.asarray(hkl, dtype=np.int64) + _HKL_OFFSET
    return (hkl[..., 0] << (2 * _HKL_BITS)) | (hkl[..., 1] << _HKL_BITS) | hkl[..., 2]


def hkl_from_code(code: np.ndarray) -> np.ndarray:
    """The Miller indices of ``hkl_code`` values.

    Args:
        code: Codes, ``(n,)``.

    Returns:
        Miller indices, ``(n, 3)``, int64.
    """
    code = np.asarray(code, dtype=np.int64)
    mask = (1 << _HKL_BITS) - 1
    return (
        np.stack([code >> (2 * _HKL_BITS), (code >> _HKL_BITS) & mask, code & mask], axis=1)
        - _HKL_OFFSET
    )


@dataclass(frozen=True, eq=False)
class SymOps:
    """The operations of a space group, ``x' = rot x + trans`` on fractional coordinates.

    Iterating gives the ``(rotation, translation)`` pairs.

    Attributes:
        rot: Rotation parts, ``(n, 3, 3)`` integers.
        trans: Translation parts, ``(n, 3)``.
    """

    rot: np.ndarray
    trans: np.ndarray

    def __post_init__(self) -> None:
        """Keep read-only copies of the rotations and translations."""
        for name in ("rot", "trans"):
            array = np.array(getattr(self, name))
            array.flags.writeable = False
            object.__setattr__(self, name, array)

    @classmethod
    def from_pairs(cls, pairs: Iterable[tuple[np.ndarray, np.ndarray]]) -> SymOps:
        """The operations given as ``(rotation, translation)`` pairs.

        Args:
            pairs: The operations; rotations are integer matrices.

        Returns:
            The stacked operations.
        """
        pairs = list(pairs)
        return cls(
            np.rint([r for r, _ in pairs]).astype(int).reshape(-1, 3, 3),
            np.array([t for _, t in pairs], dtype=float).reshape(-1, 3),
        )

    @classmethod
    def from_shelx(cls, latt: int, symm: Iterable[str]) -> SymOps:
        """The operations of the ``LATT`` and ``SYMM`` cards of a SHELX model.

        Args:
            latt: The ``LATT`` number; positive adds the inversion, the lattice centring follows
                its absolute value.
            symm: The ``SYMM`` operations, each as an ``x,y,z`` triplet.

        Returns:
            The identity, the ``SYMM`` operations, their inversions and the centrings, in that
            nesting.
        """
        pairs = [(np.eye(3), np.zeros(3))] + [parse_symop(s) for s in symm]
        if latt > 0:
            pairs += [(-r, -t) for r, t in pairs]
        return cls.from_pairs((r, t + np.array(c)) for r, t in pairs for c in CENTRING[abs(latt)])

    def __len__(self) -> int:
        """The number of operations.

        Returns:
            The count.
        """
        return len(self.rot)

    def __iter__(self) -> Iterator[tuple[np.ndarray, np.ndarray]]:
        """The ``(rotation, translation)`` pairs.

        Returns:
            An iterator over the pairs.
        """
        return iter(zip(self.rot, self.trans, strict=True))

    def __getitem__(self, index: int) -> tuple[np.ndarray, np.ndarray]:
        """The ``(rotation, translation)`` pair of one operation.

        Args:
            index: Position of the operation.

        Returns:
            The rotation and the translation.
        """
        return self.rot[index], self.trans[index]

    @cached_property
    def symbol(self) -> str | None:
        """The Hermann--Mauguin symbol of the space group of the operations.

        Returns:
            The symbol, e.g. ``"P 1 21/c 1"``; ``None`` for operations of no standard setting.
        """
        import gemmi

        ops = []
        for rot, trans in self:
            op = gemmi.Op()
            op.rot = (np.rint(rot) * gemmi.Op.DEN).astype(int).tolist()
            op.tran = (np.rint(trans % 1 * gemmi.Op.DEN) % gemmi.Op.DEN).astype(int).tolist()
            ops.append(op)
        group = gemmi.find_spacegroup_by_ops(gemmi.GroupOps(ops))
        return None if group is None else group.hm

    @cached_property
    def point_group(self) -> np.ndarray:
        """The distinct rotation parts.

        Returns:
            The rotations, ``(m, 3, 3)`` integers.
        """
        return np.unique(self.rot, axis=0)

    @cached_property
    def laue(self) -> SymOps:
        """These operations together with their inversions.

        Returns:
            The operations with ``(-R, -t)`` added for each.
        """
        return SymOps(
            np.concatenate([self.rot, -self.rot]), np.concatenate([self.trans, -self.trans])
        )

    def orbit_key(self, hkl: np.ndarray) -> np.ndarray:
        """One int64 per Miller index, shared by all its images under the point group.

        Args:
            hkl: Miller indices, ``(n, 3)``.

        Returns:
            The largest ``hkl_code`` of each orbit, ``(n,)``.
        """
        images = np.einsum("ni,sij->nsj", np.asarray(hkl, dtype=np.int64), self.point_group)
        return hkl_code(images).max(axis=1)

    def representative(self, hkl: np.ndarray) -> np.ndarray:
        """The member of each orbit under the point group that SHELXL lists the reflection as.

        The one with the largest ``l``, then the largest ``k``, then the largest ``h``.

        Args:
            hkl: Miller indices, ``(n, 3)``.

        Returns:
            The representatives, ``(n, 3)``.
        """
        images = np.einsum("ni,sij->nsj", np.asarray(hkl, dtype=np.int64), self.point_group)
        best = hkl_code(images[..., ::-1]).argmax(axis=1)
        return images[np.arange(len(images)), best]

    def absent(self, hkl: np.ndarray) -> np.ndarray:
        """Whether the space group extinguishes each reflection.

        A reflection is absent when, for some operation ``(R, t)`` (lattice centrings included),
        ``h R = h`` while ``h . t`` is not an integer.

        Args:
            hkl: Miller indices to test, ``(n, 3)``.

        Returns:
            The boolean mask, ``(n,)``.
        """
        hkl = np.asarray(hkl, dtype=int)
        absent = np.zeros(len(hkl), dtype=bool)
        for rot, trans in self:
            fixed = np.all(hkl @ rot == hkl, axis=1)
            phase = hkl @ trans
            absent |= fixed & (np.abs(phase - np.round(phase)) > 1e-6)
        return absent


#: one field of an ``x,y,z`` triplet: terms ``x``, ``y``, ``z``, ``1/2`` or ``0.5``, each after the
#: first with its sign
_TERM = r"(?:[xyz]|\d+/[1-9]\d*|\d*\.?\d+)"
_FIELD = re.compile(rf"[+-]?{_TERM}(?:[+-]{_TERM})*")


def parse_symop(op: str) -> tuple[np.ndarray, np.ndarray]:
    """Parse a symmetry operation (``"x+1/2,-y+1/2,-z"``) into ``(rotation, translation)``.

    A translation within 1e-4 of a multiple of 1/24 (SHELXL writes ``0.16667`` for 1/6) is
    taken as that fraction.

    Args:
        op: The operation as an ``x,y,z`` triplet.

    Returns:
        The rotation ``(3, 3)`` and the translation ``(3,)``.

    Raises:
        InputError: The operation is not three fields of signed terms ``x``, ``y``, ``z`` and
            numbers, or its rotation has a determinant other than 1 or -1.
    """
    fields = op.replace(" ", "").lower().split(",")
    if len(fields) != 3 or not all(_FIELD.fullmatch(f) for f in fields):
        raise InputError(f"cannot read the instruction 'SYMM {op}'")
    rot, trans = np.zeros((3, 3)), np.zeros(3)
    for row, expr in enumerate(fields):
        for sign, var, num in re.findall(r"([+-]?)(?:([xyz])|(\d+/\d+|\d*\.?\d+))", expr):
            s = -1.0 if sign == "-" else 1.0
            if var:
                rot[row, "xyz".index(var)] = s
            else:
                a, _, b = num.partition("/")
                trans[row] += s * float(a) / (float(b) if b else 1.0)
    det = np.linalg.det(rot)
    if not np.isclose(abs(det), 1.0):
        raise InputError(
            f"the instruction 'SYMM {op}' is not a symmetry operation: the "
            f"determinant of its rotation is {det:.0f}"
        )
    exact = np.rint(trans * 24) / 24
    return rot, np.where(np.abs(trans - exact) < 1e-4, exact, trans)


def expand_cell(
    cell: Cell | np.ndarray,
    operations: SymOps,
    fractional: np.ndarray,
    *,
    tolerance: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Generate every symmetry image of the given sites inside one unit cell.

    Images of the same site that coincide within ``tolerance`` (Å) are kept once, so a site
    given exactly on its special position appears once per coset of its site symmetry. Whether
    an atom is on a special position is decided by
    :func:`~formfactory.structure.geometry.special_positions`; distinct sites are never merged.
    The first operation is expected to be the identity, so that the image
    ``origin_index == i`` of site ``i`` is its own copy.

    Args:
        cell: The cell, or its lattice vectors as rows, Å.
        operations: The space-group operations.
        fractional: Sites, shape (N, 3).
        tolerance: Distance (Å) within which images of the same site coincide.

    Returns:
        ``(positions, owner, operation, first)``: Cartesian positions (M, 3) in Å, the index
        of the originating site for every image (M,), the index of the operation that gives
        every image (M,), and for every site the index of its identity image (N,).
    """
    cell = np.asarray(cell, dtype=float)
    images = np.einsum("sij,nj->nsi", operations.rot, np.asarray(fractional, dtype=float))
    images += operations.trans
    images -= np.floor(images)
    n, s = images.shape[:2]
    keep = np.empty((n, s), dtype=bool)
    block = max(1, 2_000_000 // (3 * s * s))
    for start in range(0, n, block):
        site = images[start : start + block]
        gap = site[:, :, None] - site[:, None]
        gap -= np.round(gap)
        # only images of this same site are merged: two different atoms closer than the
        # tolerance are alternate conformers, and merging them would drop one from the cell
        close = np.linalg.norm(gap @ cell, axis=-1) < tolerance
        keep[start : start + block] = ~np.tril(close, -1).any(axis=2)
    keep = keep.ravel()
    return (
        (images @ cell).reshape(-1, 3)[keep],
        np.repeat(np.arange(n), s)[keep],
        np.tile(np.arange(s), n)[keep],
        (np.cumsum(keep) - 1)[::s],
    )


def equivalent_hkl(
    hkl: np.ndarray,
    operations: SymOps,
    *,
    twin: np.ndarray | None = None,
) -> np.ndarray:
    """Expand a reflection list to every symmetry- and twin-related index.

    Covers the point group and Friedel's law, and, for a twinned crystal, the twin law as
    well (the refinement program asks for the indices of every twin component). A
    form-factor table must hold every index a refinement program may ask for.

    Args:
        hkl: Miller indices, ``(N, 3)``.
        operations: The space-group operations.
        twin: The twin law, ``h_twin = round(hkl @ twin.T)``.

    Returns:
        Every related index, deduplicated and sorted.
    """
    base = np.asarray(hkl, dtype=np.int64)
    if twin is not None:
        base = np.vstack([base, np.round(base @ np.asarray(twin).T).astype(np.int64)])
    images = np.einsum("ni,sij->nsj", base, operations.point_group).reshape(-1, 3)
    return hkl_from_code(np.unique(hkl_code(np.concatenate([images, -images]))))


def _disorder_conflicts(
    positions: np.ndarray, parts: np.ndarray, radii: np.ndarray, cell: Cell
) -> dict[int, set[int]]:
    """The non-zero ``PART`` numbers of a cell and the parts each one excludes.

    SHELX also gives a ``PART`` number to any block of atoms that shares an occupancy free
    variable (an ordered solvent shell), which does not exclude the other parts. Alternates of
    one site overlap or bond to the same neighbours, an independent block keeps its distance: two
    parts conflict when any of their atoms are closer than the sum of their covalent radii plus
    0.4 Å (the ``bare_oxygens`` rule), the nearest lattice translation of either taken. The
    relation is pairwise, not transitive.

    Args:
        positions: Cartesian positions of the atoms of the cell, Å, ``(n, 3)``.
        parts: ``PART`` number of every atom, ``(n,)``.
        radii: Covalent radius of every atom, Å, ``(n,)``.
        cell: The unit cell.

    Returns:
        For each PART number, the set of PART numbers it conflicts with.
    """
    from scipy.spatial import cKDTree

    disordered = np.flatnonzero(parts > 0)
    parts, radii, positions = parts[disordered], radii[disordered], positions[disordered]
    conflicts: dict[int, set[int]] = {int(g): set() for g in np.unique(parts)}
    if not len(parts):
        return conflicts
    tree = cKDTree(positions)
    for shift in itertools.product((-1, 0, 1), repeat=3):
        image = cKDTree(positions + np.array(shift) @ np.asarray(cell))
        pairs = tree.sparse_distance_matrix(image, 2 * radii.max() + 0.4, output_type="ndarray")
        i, j, gap = pairs["i"], pairs["j"], pairs["v"]
        near = (parts[i] != parts[j]) & (gap < radii[i] + radii[j] + 0.4)
        for a, b in set(zip(parts[i[near]].tolist(), parts[j[near]].tolist(), strict=True)):
            conflicts[a].add(b)
            conflicts[b].add(a)
    return conflicts


def configurations(structure: Structure) -> dict[str, list[int]]:
    """Atom indices per disorder configuration, keyed by the non-zero PARTs it contains.

    Two PARTs conflict when atoms of them are closer than the covalent radii plus 0.4 Å
    (``_disorder_conflicts``). A configuration is a maximal set of mutually compatible PARTs.
    They are built in order: for every PART, in increasing order, that no earlier configuration
    holds, start from it and add every other PART, in increasing order, that is compatible with
    all those chosen. Every PART is then in at least one configuration, and every configuration
    holds ``PART 0``.

    Args:
        structure: Parsed SHELX model.

    Returns:
        Atom indices, keyed by ``"+"``-joined sorted PART numbers (``"0"`` when there is no
        disorder).
    """
    if not (structure.parts > 0).any():
        return {"0": list(range(len(structure.atoms)))}
    positions, owner, _, _ = expand_cell(structure.cell, structure.operations, structure.frac)
    radii = np.array([COVALENT_RADII.get(a.element.upper(), 1.5) for a in structure.atoms])
    conflicts = _disorder_conflicts(positions, structure.parts[owner], radii[owner], structure.cell)
    covered: set[int] = set()
    out: dict[str, list[int]] = {}
    for start in sorted(conflicts):
        if start in covered:
            continue
        chosen = [start]
        for g in sorted(conflicts):
            if g not in chosen and not conflicts[g] & set(chosen):
                chosen.append(g)
        covered |= set(chosen)
        present = {0, *chosen}
        key = "+".join(str(g) for g in sorted(chosen))
        out[key] = [i for i, a in enumerate(structure.atoms) if a.part in present]
    return out
