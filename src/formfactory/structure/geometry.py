"""Bonds, bare oxygens, molecules, disorder cells and special positions."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from itertools import chain
from typing import NamedTuple

import numpy as np
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from scipy.spatial import cKDTree

from formfactory.structure.cell import adp_cartesian_to_cif, adp_cif_to_cartesian
from formfactory.structure.constants import COVALENT_ORGANIC, COVALENT_RADII, ELEMENTS
from formfactory.structure.structure import WATER, Atom, Structure, occupancies, residue_class
from formfactory.structure.symmetry import expand_cell

#: The tolerance, Å, added to the sum of the covalent radii of two bonded atoms (SHELXL's
#: ``CONN`` default)
BOND_TOLERANCE = 0.4


def covalent_radii(
    atoms: Sequence[Atom],
    radii: Mapping[str, float] = COVALENT_RADII,
) -> np.ndarray:
    """The covalent radius of every atom, Å; an element missing from ``radii`` counts as 0.8 Å.

    Args:
        atoms: The atoms.
        radii: Covalent radius by upper-case element.

    Returns:
        The radii, ``(len(atoms),)``.
    """
    return np.array([radii.get(a.element.upper(), 0.8) for a in atoms])


def lattice_shifts(reach: int = 1) -> np.ndarray:
    """Every lattice translation within ``reach`` cells per direction.

    Args:
        reach: Cells per direction.

    Returns:
        Integer translations, ``((2 reach + 1)^3, 3)``.
    """
    return np.array(np.meshgrid(*[range(-reach, reach + 1)] * 3, indexing="ij")).reshape(3, -1).T


class Neighbours(NamedTuple):
    """Neighbouring atom pairs found by ``neighbour_pairs``, one entry per pair.

    Attributes:
        i: Index of the first atom, shape ``(m,)``.
        j: Index of the second atom, whose image is the neighbour, shape ``(m,)``.
        symmetry: Index of the symmetry operation applied to atom ``j``, shape ``(m,)``.
        shift: Lattice translation applied to the image of ``j``, shape ``(m, 3)``.
        distance: Distance from atom ``i`` to that image, Å, shape ``(m,)``.
    """

    i: np.ndarray
    j: np.ndarray
    symmetry: np.ndarray
    shift: np.ndarray
    distance: np.ndarray


def neighbour_pairs(
    structure: Structure,
    tol: float,
    *,
    atoms: np.ndarray | None = None,
    frac: np.ndarray | None = None,
    partners: np.ndarray | None = None,
    radii: dict[str, float] | None = COVALENT_ORGANIC,
    symmetry: bool = False,
    wrap: bool = False,
    max_images: int = 1,
    min_distance: float = 0.0,
    max_distance: float = np.inf,
    self_images: bool = False,
    waters_apart: bool = False,
    parts_apart: bool = True,
) -> Neighbours:
    """Find the atom pairs closer than the covalent radii plus ``tol``, over periodic images.

    The pair ``(i, j)`` is the atom ``i`` and the image ``R_s x_j + t_s + n`` of the atom ``j``
    (``n`` a lattice translation); both orders of a pair are listed. Alternates of different PART
    never pair unless ``parts_apart`` is false. As in SHELXL, an atom of a negative PART never
    pairs with the image under another operation of an atom of a non-zero PART. Elements missing
    from ``radii`` count as 0.8 Å (``covalent_radii``).

    Args:
        structure: Model to read atoms, cell and symmetry operations from.
        tol: Distance tolerance added to the sum of covalent radii, Å; with ``radii=None``, the
            distance cutoff.
        atoms: Indices into ``structure.atoms`` to search among (default all); ``i`` and ``j``
            are positions in this selection.
        frac: Fractional coordinates to use instead of those of ``atoms``, same order.
        partners: Boolean mask over the selection of the atoms whose images are searched.
        radii: Covalent radius by upper-case element, or ``None`` for a plain distance cutoff.
        symmetry: Search the images under every symmetry operation, not only the identity.
        wrap: Wrap the fractional coordinates, and the symmetry images, into the cell first;
            the shifts then refer to the wrapped coordinates.
        max_images: Range of lattice translations to search, in each direction.
        min_distance: Pairs closer than this are skipped (the atom itself, duplicates), Å.
        max_distance: Pairs farther than this are skipped, Å.
        self_images: List the images of an atom next to the atom itself.
        waters_apart: A water pairs only with atoms of its own residue.
        parts_apart: Alternates of different PART do not pair.

    Returns:
        The pairs, ordered by symmetry operation, translation, then ``(i, j)``.
    """
    cell = structure.cell.matrix
    sel = structure.atoms if atoms is None else [structure.atoms[i] for i in atoms]
    if frac is None:
        frac = structure.frac if atoms is None else structure.frac[atoms]
    frac = np.asarray(frac, dtype=float)
    if wrap:
        frac = frac % 1.0
    radius = np.zeros(len(sel)) if radii is None else covalent_radii(sel, radii)
    part = structure.parts if atoms is None else structure.parts[atoms]
    water = np.array([residue_class(a.residue) in WATER for a in sel])
    residue = np.array([a.residue for a in sel])
    negative = np.array([a.negative_part for a in sel], dtype=bool)
    source = np.arange(len(sel)) if partners is None else np.flatnonzero(partners)
    operations = structure.operations if symmetry else [(np.eye(3), np.zeros(3))]
    tree = cKDTree(frac @ cell)
    reach = min(2 * radius.max() + tol, max_distance)
    found: list[tuple[np.ndarray, ...]] = []
    for s, (rot, trans) in enumerate(operations):
        images = frac[source] @ np.asarray(rot, dtype=float).T + np.asarray(trans, dtype=float)
        if wrap:
            images = images % 1.0
        for n in lattice_shifts(max_images):
            near = tree.query_ball_point((images + n) @ cell, reach)
            jj = np.repeat(np.arange(len(near)), [len(k) for k in near])
            ii = np.fromiter(chain.from_iterable(near), dtype=int)
            order = np.lexsort((jj, ii))
            ii, jj = ii[order], jj[order]
            d = np.linalg.norm((images[jj] + n - frac[ii]) @ cell, axis=1)
            jj = source[jj]
            keep = (d < radius[ii] + radius[jj] + tol) & (d >= min_distance) & (d <= max_distance)
            if parts_apart:
                keep &= ~((part[ii] != 0) & (part[jj] != 0) & (part[ii] != part[jj]))
            if not self_images:
                keep &= ii != jj
            if waters_apart:
                keep &= ~((water[ii] | water[jj]) & (residue[ii] != residue[jj]))
            if s:
                keep &= ~((negative[ii] | negative[jj]) & (part[ii] != 0) & (part[jj] != 0))
            found.append(
                (ii[keep], jj[keep], np.full(keep.sum(), s), np.tile(n, (keep.sum(), 1)), d[keep])
            )
    return Neighbours(*(np.concatenate(column) for column in zip(*found, strict=True)))


def heavy_neighbours(structure: Structure, tol: float = 0.5) -> list[list[tuple[int, np.ndarray]]]:
    """Find the bonded non-hydrogen partners of every atom.

    Bonded: closer than the covalent radii plus ``tol``; ``x_k + shift`` is the partner's
    lattice image next to the atom. Alternates of different PART are never partners.

    Args:
        structure: Parsed SHELX model.
        tol: Bond tolerance added to the covalent radii, Å.

    Returns:
        Per atom, its list of ``(neighbour_index, cartesian_shift)``.
    """
    cell = structure.cell.matrix
    frac = structure.frac
    pairs = neighbour_pairs(
        structure,
        tol,
        partners=structure.numbers != 1,
        wrap=True,
        min_distance=0.3,
        max_distance=2.5,
    )
    # one image of each partner: the nearest
    order = np.lexsort((pairs.distance, pairs.j, pairs.i))
    i, j = pairs.i[order], pairs.j[order]
    first = np.ones(len(order), dtype=bool)
    first[1:] = (i[1:] != i[:-1]) | (j[1:] != j[:-1])
    out: list[list[tuple[int, np.ndarray]]] = [[] for _ in structure.atoms]
    for k in order[first]:
        i, j = pairs.i[k], pairs.j[k]
        out[i].append((int(j), (pairs.shift[k] + np.floor(frac[i]) - np.floor(frac[j])) @ cell))
    return out


def bonded_pairs(
    structure: Structure, atoms: np.ndarray, tol: float = 0.5
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """1,2 and 1,3 bonded pairs among ``atoms`` (indices into ``structure.atoms``).

    Bonded when closer than the sum of covalent radii plus ``tol`` (Å).

    Args:
        structure: Model the atoms belong to.
        atoms: Indices into ``structure.atoms``.
        tol: Distance tolerance added to the sum of covalent radii, Å.

    Returns:
        ``(one_two, one_three, n_bonds)``: the 1,2 and 1,3 pairs as ``(n, 2)`` index arrays
        (values from ``atoms``), and ``n_bonds`` the bond count of each atom in ``atoms``.
    """
    atoms = np.asarray(atoms)
    sel = [structure.atoms[i] for i in atoms]
    neighbours: list[set[int]] = [set() for _ in sel]
    pairs = neighbour_pairs(structure, tol, atoms=atoms, wrap=True, waters_apart=True)
    for i, k in zip(pairs.i.tolist(), pairs.j.tolist(), strict=True):
        neighbours[i].add(k)
    one_two = {(i, k) for i in range(len(sel)) for k in neighbours[i] if i < k}
    # 1,3 through a shared atom, but never between alternates of different PART: two
    # conformers of one side chain both bond to the PART 0 atom they branch from
    one_three = {
        (min(i, k), max(i, k))
        for j in range(len(sel))
        for i in neighbours[j]
        for k in neighbours[j]
        if i != k and not (sel[i].part and sel[k].part and sel[i].part != sel[k].part)
    } - one_two
    n_bonds = np.array([len(n) for n in neighbours])
    return (
        atoms[np.array(sorted(one_two), dtype=int).reshape(-1, 2)],
        atoms[np.array(sorted(one_three), dtype=int).reshape(-1, 2)],
        n_bonds,
    )


def special_positions(
    structure: Structure, tol: float = 0.2
) -> dict[int, list[tuple[np.ndarray, np.ndarray]]]:
    """Find atoms on a special position and the operations that fix them.

    Args:
        structure: Parsed SHELX model.
        tol: Distance within which an operation maps an atom onto itself, Å (SHELXL's ``SPEC``
            default); 0.01 Å for atoms of a negative PART.

    Returns:
        ``{atom: [(R_cart, t_cart), ...]}``: the operations (lattice shift included) that map
        the atom onto itself, for atoms with a non-trivial site symmetry.
    """
    cell = structure.cell
    to_cart = cell.matrix.T
    to_frac = cell.inverse.T
    operations = structure.operations
    frac = structure.frac[:, None]
    image = np.einsum("sij,nj->nsi", operations.rot, structure.frac) + operations.trans
    shift = np.round(frac - image)
    # SHELXL constrains no atom of a negative PART; one on the site with a U of the site's
    # symmetry stays there (its gradient off the site is zero), so holding it gives the same model
    exact = np.array([0.01 if a.negative_part else tol for a in structure.atoms])
    fixed = np.linalg.norm((image + shift - frac) @ cell.matrix, axis=-1) < exact[:, None]
    out = {}
    for i in np.flatnonzero(fixed.sum(axis=1) > 1):
        out[int(i)] = [
            (to_cart @ operations.rot[s] @ to_frac, to_cart @ (operations.trans[s] + shift[i, s]))
            for s in np.flatnonzero(fixed[i])
        ]
    return out


def _reduce(system: np.ndarray, columns: tuple[int, ...]) -> list[tuple[int, int]]:
    """Reduce the linear constraints ``system`` (rows) in place, pivoting on ``columns`` in turn.

    Returns:
        ``(column, row)`` of each pivot: that row of the reduced system gives the component of
        the column in terms of the columns that are no pivot.
    """
    pivots: list[tuple[int, int]] = []
    for col in columns:
        todo = [r for r in range(len(system)) if r not in [row for _, row in pivots]]
        best = max(todo, key=lambda r: abs(system[r, col]))
        if abs(system[best, col]) < 1e-8:
            continue
        system[best] /= system[best, col]
        for r in range(len(system)):
            if r != best:
                system[r] -= system[r, col] * system[best]
        pivots.append((col, best))
    return pivots


def site_projection(
    structure: Structure, ops: list[tuple[np.ndarray, np.ndarray]]
) -> tuple[np.ndarray, np.ndarray]:
    """The map that puts a position on the special position the operations ``ops`` fix.

    As in SHELXL, the coordinates the site leaves free keep their values and the others follow
    from the constraints, each one from those before it (``y = x + 1/4``, ``z = x``; fixed
    coordinates take their value on the site).

    Args:
        structure: Parsed SHELX model, for the cell.
        ops: The Cartesian operations ``(R, t)`` that fix the atom, as returned by
            :func:`special_positions`.

    Returns:
        ``(M, c)`` such that a Cartesian position ``x`` goes to ``M @ x + c``, ``(3, 3)`` and
        ``(3,)``.
    """
    to_cart = structure.cell.matrix.T
    to_frac = structure.cell.inverse.T
    rows = np.concatenate([to_frac @ r @ to_cart - np.eye(3) for r, _ in ops])
    rhs = -np.concatenate([to_frac @ t for _, t in ops])
    system = np.column_stack([rows, rhs])
    frac_map, frac_shift = np.eye(3), np.zeros(3)
    for col, row in _reduce(system, (2, 1, 0)):
        frac_map[col] = -system[row, :3] * (np.arange(3) != col)
        frac_shift[col] = system[row, 3]
    return to_cart @ frac_map @ to_frac, to_cart @ frac_shift


#: the components of ``U^{ij}`` in SHELX order, and of the Cartesian six-vector of ``U``
_SHELX_U = ((0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1))
_CARTESIAN_U = ((0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2))


def _u_tensor(values: np.ndarray, order: tuple[tuple[int, int], ...]) -> np.ndarray:
    tensor = np.zeros((3, 3))
    for value, (i, j) in zip(values, order, strict=True):
        tensor[i, j] = tensor[j, i] = value
    return tensor


def site_u_projection(structure: Structure, ops: list[tuple[np.ndarray, np.ndarray]]) -> np.ndarray:
    """The map that puts a displacement tensor on the symmetry of the site ``ops`` fix.

    As in SHELXL, the components of ``U^{ij}`` the site leaves free keep their values and the
    others follow from them, each from those before it in the order ``U11 U22 U33 U23 U13 U12``:
    on a three-fold axis along ``c``, ``U22 = U11`` and ``U12 = U11 / 2``; on a two-fold axis
    along ``[110]``, ``U22 = U11`` and ``U13 = -U23``.

    Args:
        structure: Parsed SHELX model, for the cell.
        ops: The Cartesian operations ``(R, t)`` that fix the atom, as returned by
            :func:`special_positions`.

    Returns:
        ``M``, ``(6, 6)``, such that the Cartesian ``U`` written ``U11 U22 U33 U12 U13 U23``
        goes to ``M @ U``.
    """
    cell = structure.cell

    def image(r: np.ndarray, values: np.ndarray) -> np.ndarray:
        u = r @ adp_cif_to_cartesian(_u_tensor(values, _SHELX_U), cell) @ r.T
        return np.array([adp_cartesian_to_cif(u, cell)[i, j] for i, j in _SHELX_U])

    system = np.concatenate(
        [np.column_stack([image(r, e) for e in np.eye(6)]) - np.eye(6) for r, _ in ops]
    )
    cif_map = np.eye(6)
    for col, row in _reduce(system, (5, 4, 3, 2, 1, 0)):
        cif_map[col] = -system[row] * (np.arange(6) != col)

    def column(values: np.ndarray) -> np.ndarray:
        cif = adp_cartesian_to_cif(_u_tensor(values, _CARTESIAN_U), cell)
        kept = cif_map @ np.array([cif[i, j] for i, j in _SHELX_U])
        u = adp_cif_to_cartesian(_u_tensor(kept, _SHELX_U), cell)
        return np.array([u[i, j] for i, j in _CARTESIAN_U])

    return np.column_stack([column(e) for e in np.eye(6)])


def bare_oxygens(numbers: np.ndarray, positions: np.ndarray, cell: np.ndarray | None) -> np.ndarray:
    """O atoms bonded to nothing (no atom within the covalent-radius sum + 0.4 Å, images included).

    These are waters deposited without hydrogens; any bonded O (carbonyl, carboxylate, hydroxyl,
    or oxide and aqua O on a metal) has a neighbour inside that distance, a water's nearest one
    (its hydrogen-bond partners) sits beyond it.

    Args:
        numbers: Atomic numbers, ``(n_atoms,)``.
        positions: Cartesian positions, ``(n_atoms, 3)``, Å.
        cell: Lattice vectors as rows, or ``None`` for an isolated system.

    Returns:
        A boolean mask over atoms.
    """
    oxygen = np.flatnonzero(numbers == 8)
    bare = np.zeros(len(numbers), dtype=bool)
    if not len(oxygen):
        return bare
    radii = np.array([COVALENT_RADII.get(ELEMENTS[z].upper(), 1.5) for z in numbers])
    others = positions
    if cell is not None:
        shifts = lattice_shifts()
        others = (positions[None] + (shifts @ cell)[:, None]).reshape(-1, 3)
        radii = np.tile(radii, len(shifts))
    tree = cKDTree(others)
    reach = COVALENT_RADII["O"] + radii + BOND_TOLERANCE
    for i, neighbours in zip(
        oxygen, tree.query_ball_point(positions[oxygen], reach.max()), strict=True
    ):
        near = np.asarray(neighbours)
        # the O itself (distance 0) is among its neighbours
        gap = np.linalg.norm(others[near] - positions[i], axis=1)
        bare[i] = not np.any((gap > 1e-8) & (gap < reach[near]))
    return bare


class CellSystem(NamedTuple):
    """The periodic cell of one disorder configuration, as the density model is asked for it.

    Attributes:
        positions: Cartesian positions of the symmetry images of the configuration's atoms, Å,
            shape ``(n, 3)``.
        owner: Index into ``structure.atoms`` of the atom each image belongs to, shape ``(n,)``.
        rotation: The map of each image from the fractional coordinates of its atom as written,
            ``frac = rotation @ frac_atom + translation`` before the lattice translation that
            brings it into the cell (the site projection of an atom on a special position
            included), shape ``(n, 3, 3)``.
        translation: Its translation, shape ``(n, 3)``.
        numbers: Atomic number of every image, shape ``(n,)``.
        first: Index among the images of the identity image of each of the configuration's atoms,
            in the order of the atoms.
        bare: Mask of the images that are bare oxygens (``bare_oxygens``), which the
            prediction leaves out, shape ``(n,)``.
    """

    positions: np.ndarray
    owner: np.ndarray
    rotation: np.ndarray
    translation: np.ndarray
    numbers: np.ndarray
    first: np.ndarray
    bare: np.ndarray


def _alternate_images(
    structure: Structure, frac: np.ndarray, owner: np.ndarray, operation: np.ndarray
) -> np.ndarray:
    """Mask of the images of a cell that are not alternates of a negative-PART group.

    A group is a set of atoms of one negative PART, one residue and one occupancy, bonded to one
    another. Its identity image is kept; its image under each further operation, in order, is
    kept whole or dropped whole, dropped when one of its atoms conflicts with a kept image of the
    same PART under another operation (``_disorder_conflicts``) and the two occupancies add up to
    at most 1.1.
    """
    keep = np.ones(len(owner), dtype=bool)
    neg = np.array(
        [
            i
            for i in np.unique(owner)
            if structure.atoms[i].negative_part and structure.atoms[i].part
        ],
        dtype=int,
    )
    if not len(neg):
        return keep
    atoms = [structure.atoms[i] for i in neg]
    occupancy = occupancies(structure, {})[neg]
    group_key = [(a.part, a.residue, round(o, 3)) for a, o in zip(atoms, occupancy, strict=True)]
    pairs = neighbour_pairs(structure, BOND_TOLERANCE, atoms=neg, radii=COVALENT_RADII, wrap=True)
    same = np.array(
        [group_key[i] == group_key[j] for i, j in zip(pairs.i, pairs.j, strict=True)], dtype=bool
    )
    graph = coo_matrix(
        (np.ones(same.sum()), (pairs.i[same], pairs.j[same])), shape=(len(neg), len(neg))
    )
    _, group = connected_components(graph, directed=False)
    part = structure.parts[neg]
    radius = np.array([COVALENT_RADII.get(a.element.upper(), 1.5) for a in atoms])
    cell, operations = structure.cell.matrix, structure.operations
    images = np.einsum("sij,nj->nsi", operations.rot, frac[neg]) + operations.trans
    images -= np.floor(images)
    dropped = np.zeros(images.shape[:2], dtype=bool)
    kept_atom, kept = np.arange(len(neg)), images[:, 0]
    kept_operation = np.zeros(len(neg), dtype=int)
    for s in range(1, len(operations)):
        for g in range(group.max() + 1):
            members = np.flatnonzero(group == g)
            gap = images[members, s][:, None] - kept[None]
            gap -= np.round(gap)
            d = np.linalg.norm(gap @ cell, axis=-1)
            m, k = members[:, None], kept_atom[None]
            conflict = (
                (part[m] == part[k])
                & (d < radius[m] + radius[k] + BOND_TOLERANCE)
                & (occupancy[m] + occupancy[k] <= 1.1)
                & (kept_operation[None] != s)
            )
            if conflict.any():
                dropped[members, s] = True
            else:
                kept_atom = np.concatenate([kept_atom, members])
                kept_operation = np.concatenate([kept_operation, np.full(len(members), s)])
                kept = np.concatenate([kept, images[members, s]])
    local = np.zeros(len(structure.atoms), dtype=int)
    local[neg] = np.arange(len(neg))
    mine = np.isin(owner, neg)
    keep[mine] = ~dropped[local[owner[mine]], operation[mine]]
    return keep


def cell_system(structure: Structure, indices: list[int]) -> CellSystem:
    """The unit cell of the atoms ``indices`` (a disorder configuration) with every symmetry image.

    An atom on a special position (:func:`special_positions`) is put on its site
    (:func:`site_projection`) and appears once per coset of the operations that fix it.
    A group of atoms of a negative PART whose image under an operation overlaps the group (atoms
    closer than their covalent radii plus 0.4 Å, with occupancies that add up to at most 1.1) is
    disordered about that symmetry element: the image is an alternate of the group, not a
    neighbour, and is left out of the cell. The group is one PART, residue and occupancy, bonded
    together; its images are kept or left out whole, in the order of the operations, against
    those already kept. The structure factor still sums every image.

    Args:
        structure: Parsed SHELX model.
        indices: Indices into ``structure.atoms``, in increasing order.

    Returns:
        The cell of the configuration.
    """
    cell, operations = structure.cell, structure.operations
    site = np.repeat(np.eye(3)[None], len(structure.atoms), axis=0)
    shift = np.zeros((len(structure.atoms), 3))
    for i, ops in special_positions(structure).items():
        rotation, offset = site_projection(structure, ops)
        site[i], shift[i] = cell.inverse.T @ rotation @ cell.matrix.T, offset @ cell.inverse
    frac = np.einsum("nij,nj->ni", site, structure.frac) + shift
    positions, owner, operation, first = expand_cell(cell, operations, frac[indices])
    owner = np.asarray(indices)[owner]
    keep = _alternate_images(structure, frac, owner, operation)
    if not keep.all():
        positions, owner, operation = positions[keep], owner[keep], operation[keep]
        first = (np.cumsum(keep) - 1)[first]
    rot = operations.rot[operation]
    translation = np.einsum("nij,nj->ni", rot, shift[owner]) + operations.trans[operation]
    numbers = structure.numbers[owner]
    return CellSystem(
        positions,
        owner,
        rot @ site[owner],
        translation,
        numbers,
        first,
        bare_oxygens(numbers, positions, structure.cell.matrix),
    )


def molecule_components(structure: Structure) -> list[tuple[list[int], np.ndarray]]:
    """Split the asymmetric unit into covalently bonded molecules (connected components).

    For Z'=1 this is one component holding every atom. Bonding uses the periodic images of the
    cell (a molecule that straddles the fractional-coordinate box is brought together by
    breadth-first search); alternates of different PART are not bonded.

    Args:
        structure: Parsed SHELX model.

    Returns:
        One ``(atom_indices, cartesian_positions)`` per molecule; ``cartesian_positions`` has
        each atom's own periodic image chosen so every bond within the molecule is contiguous.
    """
    n = len(structure.atoms)
    pairs = neighbour_pairs(structure, BOND_TOLERANCE, radii=COVALENT_RADII, wrap=True)
    frac, wrapped = structure.frac, structure.frac % 1.0
    order = np.argsort(pairs.i, kind="stable")
    bounds = np.searchsorted(pairs.i[order], np.arange(n + 1))
    unwrapped = np.empty((n, 3))
    done = np.zeros(n, dtype=bool)
    components: list[tuple[list[int], np.ndarray]] = []
    for start in range(n):
        if done[start]:
            continue
        done[start] = True
        unwrapped[start] = frac[start]
        comp, queue = [start], deque([start])
        while queue:
            i = queue.popleft()
            for k in order[bounds[i] : bounds[i + 1]]:
                j = int(pairs.j[k])
                if not done[j]:
                    unwrapped[j] = unwrapped[i] - wrapped[i] + wrapped[j] + pairs.shift[k]
                    done[j] = True
                    comp.append(j)
                    queue.append(j)
        comp.sort()
        components.append((comp, unwrapped[comp] @ structure.cell.matrix))
    return components
