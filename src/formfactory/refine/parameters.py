"""Model setup: the refined parameters, riding geometry and special positions.

:class:`StructureParameters` turns a :class:`~formfactory.structure.structure.Structure` into one
flat vector of scaled optimiser parameters (Cartesian positions, ``U``, free variables; ``p`` is
the leaf, ``theta0`` its reference values and ``scale`` its step sizes, :class:`Layout` its
blocks) and :meth:`~StructureParameters.unpack` turns the vector into the :class:`Model` the
structure-factor sum reads, with the rigid groups turned about their first atom, the riding
geometry that idealises hydrogens onto their pivots and the site-symmetry projection that keeps
special-position atoms on their sites. Its reference values are the parts
:func:`~formfactory.structure.values.model_values` computes the values from (the written
positions and ``U``, the riders placed at their ``AFIX`` distance and their offsets, the offsets
of the rigid groups and the maps onto the sites); only a ring that ``riding="idealised"`` fits to
a regular polygon, and the riders and group offsets on it, are placed here.
:class:`Constraints` says which of the values are parameters and refuses the models whose values
it cannot refine. It depends on nothing but the
structure itself, so the dynamical code and the least-squares engine share it; the engine adds
its own parameters in
:class:`~formfactory.refine.engine.refinement.parameters.RefinementParameters`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from formfactory.core.device import Precision, parse_device
from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.structurefactor.kernel import Atoms
from formfactory.structure.geometry import heavy_neighbours
from formfactory.structure.structure import Structure, occupancy_terms
from formfactory.structure.values import ModelValues, at_afix_distance, model_values

if TYPE_CHECKING:
    from collections.abc import Sequence

    from torch import Tensor


class Model(NamedTuple):
    """The model of a parameter vector, as the structure-factor sum and the objective read it.

    The fields of :class:`~formfactory.formfactors.structurefactor.kernel.Atoms`, which the sum
    reads, then the engine's own parameters.

    Attributes:
        x: Cartesian positions, ``(n_atoms, 3)``.
        u: Cartesian ``U``, ``(n_atoms, 6)``.
        occ: Site occupancies, ``(n_atoms,)``.
        logk: Overall scale in log space (zero for a structure without the engine's parameters).
        exti: ``EXTI`` coefficient (zero without one).
        swat: Diffuse-solvent ``(g, U)``, inside the refinement's bounds (empty without it).
        basf: Twin fractions of the components after the first.
        fv: The refined free variables, ``FVAR`` 2, 3, ... of those that atoms use.
    """

    x: Tensor
    u: Tensor
    occ: Tensor
    logk: Tensor
    exti: Tensor
    swat: Tensor
    basf: Tensor
    fv: Tensor


def u_matrix(u6: torch.Tensor) -> torch.Tensor:
    """``(n, 6)`` U11 U22 U33 U12 U13 U23 to a symmetric ``(n, 3, 3)``.

    Args:
        u6: The six components of each ``U``.

    Returns:
        The symmetric matrices.
    """
    return torch.stack([u6[:, [0, 3, 4]], u6[:, [3, 1, 5]], u6[:, [4, 5, 2]]], dim=1)


def u_vector(m: torch.Tensor) -> torch.Tensor:
    """Symmetric ``(n, 3, 3)`` to ``(n, 6)`` U11 U22 U33 U12 U13 U23.

    Args:
        m: The symmetric matrices.

    Returns:
        The six components of each matrix.
    """
    return torch.stack(
        [m[:, 0, 0], m[:, 1, 1], m[:, 2, 2], m[:, 0, 1], m[:, 0, 2], m[:, 1, 2]], dim=1
    )


class Layout:
    """Where the blocks of the flat parameter vector sit.

    Args:
        shapes: The shape of every block by name, in the order of the vector.

    Attributes:
        shapes: The shape of every block.
        n: The length of the vector.
    """

    def __init__(self, shapes: dict[str, tuple[int, ...]]) -> None:
        self.shapes = shapes
        self._slices: dict[str, slice] = {}
        start = 0
        for name, shape in shapes.items():
            self._slices[name] = slice(start, start + math.prod(shape))
            start = self._slices[name].stop
        self.n = start

    def __getitem__(self, name: str) -> slice:
        """The place of a block in the vector.

        Args:
            name: The block.

        Returns:
            Its slice.
        """
        return self._slices[name]

    def view(self, vector: Tensor, name: str) -> Tensor:
        """A block of a vector, in its own shape.

        Args:
            vector: A vector of length :attr:`n`.
            name: The block.

        Returns:
            The block, a view of ``vector``.
        """
        return vector[self._slices[name]].view(self.shapes[name])


def _held_atoms(structure: Structure, moving: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The atoms whose coordinates and whose displacement parameters the file holds.

    Args:
        structure: The model.
        moving: Per atom, whether its coordinates are its own (a rider's are not).

    Returns:
        Two boolean masks over the atoms: coordinates held, displacement parameters held.

    Raises:
        UnsupportedModel: A free-variable code on a coordinate or a displacement parameter, or a
            code on some of an atom's coordinates or displacement parameters only.
    """
    atoms = structure.atoms
    problems: list[str] = []
    for what, codes in (
        ("coordinates", [a.frac_code if mv else () for a, mv in zip(atoms, moving, strict=True)]),
        ("displacement parameters", [a.adp_code for a in atoms]),
    ):
        variable = [
            a.label for a, c in zip(atoms, codes, strict=True) if any(abs(m) > 1 for m in c)
        ]
        partial = [
            a.label
            for a, c in zip(atoms, codes, strict=True)
            if any(abs(m) == 1 for m in c) and not all(abs(m) == 1 for m in c)
        ]
        if variable:
            problems.append(
                f"a free-variable code on the {what} of {_names(variable)} (only "
                "10 + value, which holds a parameter, is implemented there)"
            )
        if partial:
            problems.append(
                f"{what} held for some of {_names(partial)} only (hold all of an atom's or none)"
            )
    if problems:
        raise UnsupportedModel("the engine does not implement: " + "; ".join(problems))
    return (
        np.array([any(a.frac_code) for a in atoms]) & moving,
        np.array([a.adp_fixed for a in atoms]),
    )


def _polygon(target: np.ndarray, d: float) -> np.ndarray:
    """The regular polygon of side ``d`` fitted to ``target`` by least squares, as SHELXL's AFIX.

    Args:
        target: Cartesian positions of the ring atoms in ring order, ``(m, 3)``; a row of NaN is
            an atom without a position, which the fit leaves out.
        d: The side, Å.

    Returns:
        The vertices, in the order of ``target``.
    """
    m = len(target)
    angle = 2 * np.pi * np.arange(m) / m
    ideal = d / (2 * np.sin(np.pi / m)) * np.stack([np.cos(angle), np.sin(angle), 0 * angle], 1)
    known = ~np.isnan(target).any(1)
    p, q = ideal[known] - ideal[known].mean(0), target[known] - target[known].mean(0)
    u, _, vt = np.linalg.svd(p.T @ q)
    rotation = u @ np.diag([1, 1, np.sign(np.linalg.det(u @ vt))]) @ vt
    return (ideal - ideal[known].mean(0)) @ rotation + target[known].mean(0)


def _names(labels: list[str]) -> str:
    """Up to five atom labels, then the number of the others."""
    return ", ".join(labels[:5]) + (f" and {len(labels) - 5} more" if len(labels) > 5 else "")


@dataclass(frozen=True, eq=False)
class Constraints:
    """Which values of a model the engine refines, which it holds and which follow others.

    Built by :meth:`of`, which refuses a model whose values cannot be parametrised so.

    Attributes:
        structure: The model.
        values: The values of the model (:func:`~formfactory.structure.values.model_values`).
        riding: ``"translate"`` or ``"idealised"``.
        refine_h_positions: Which riding hydrogens refine their own position, as given to
            :meth:`of`.
        free: Indices of the atoms whose own position is refined.
        fixed_x: Indices of the atoms whose coordinates are held.
        held_u: Per atom, whether the file holds its displacement parameters.
        ride: Indices of the riding atoms.
        ride_pivot: The pivot atom of each rider.
        group_atoms: Indices of the atoms of the rigid groups other than their first.
        frame_kind: The number of neighbours of its pivot each rider's frame reads (0: the
            rider translates with its pivot).
        frame_atoms: Those neighbours (five slots) and the candidates for the reference atom of
            a one-neighbour frame, the neighbours of that neighbour (the other slots),
            ``(n_ride, 5 + n_candidates)``; unused slots hold the pivot.
        frame_shift: The lattice translations of those atoms, ``(n_ride, 5 + n_candidates, 3)``.
        frame_reference: Whether a one-neighbour frame has its reference atom.
        frame_lead: The rider whose input offset from the pivot sets the torsion of a
            one-neighbour frame without reference atom, -1 for the others.
        rotor: The rotor of each rider, ``n_rotors`` for one that is on no rotor.
        n_rotors: The number of rotors, methyl and hydroxyl groups that refine their torsion.
        ride_passes: The passes that place riders whose frames read other riders.
    """

    structure: Structure
    values: ModelValues
    riding: str
    refine_h_positions: bool | str | Sequence[int]
    free: np.ndarray
    fixed_x: np.ndarray
    held_u: np.ndarray
    ride: np.ndarray
    ride_pivot: np.ndarray
    group_atoms: np.ndarray
    frame_kind: np.ndarray
    frame_atoms: np.ndarray
    frame_shift: np.ndarray
    frame_reference: np.ndarray
    frame_lead: np.ndarray
    rotor: np.ndarray
    n_rotors: int
    ride_passes: int

    @classmethod
    def of(
        cls,
        structure: Structure,
        *,
        riding: str,
        refine_h_positions: bool | str | Sequence[int] = False,
    ) -> Constraints:
        """The constraints of a model, refused when the engine cannot parametrise its values.

        The values are those of :func:`~formfactory.structure.values.model_values`, which
        refuses a riding ``U_iso`` without a parent atom before it.

        Args:
            structure: The model.
            riding: ``"translate"`` (riders keep their input offset from the pivot) or
                ``"idealised"`` (SHELX ``AFIX`` groups idealised from the pivot's neighbours).
                Either way, a rider whose ``AFIX mn d`` card gives ``d`` (with ``m > 0``) is
                first moved along its offset to the distance ``d``.
            refine_h_positions: Which riding hydrogens instead refine their own position:
                ``False`` (none), ``True``/``"all"``, ``"ordered"`` (hydrogens of ``PART 0``
                atoms only), or a collection of atom indices.

        Returns:
            The constraints.

        Raises:
            ValueError: ``riding`` is not one of its values, or ``refine_h_positions`` is text
                other than ``"all"`` and ``"ordered"``.
            UnsupportedModel: A riding atom's pivot itself rides (chains are not supported),
                riding atoms' frames depend on each other, a riding atom or an atom of a rigid
                group sits on a special position, or a coordinate or displacement parameter
                carries a free-variable code or a hold on part of an atom's values.
        """
        values = model_values(structure)
        atoms = structure.atoms
        n = len(atoms)
        pivot = np.array([a.pivot if a.pivot is not None else -1 for a in atoms], dtype=int)
        group = np.array([a.group if a.group is not None else -1 for a in atoms], dtype=int)
        dependent = (group >= 0) & (group != np.arange(n))
        # the hydrogens that refine their own position: all of them, those of ordered atoms only,
        # or the listed atom indices
        refined_h = np.zeros(n, dtype=bool)
        hydrogen = structure.numbers == 1
        if refine_h_positions is True or refine_h_positions == "all":
            refined_h = hydrogen
        elif refine_h_positions == "ordered":
            refined_h = hydrogen & (structure.parts == 0) & (structure.parts[pivot] == 0)
        elif isinstance(refine_h_positions, str):
            raise ValueError(
                f"refine_h_positions must be 'all' or 'ordered' as text, not {refine_h_positions!r}"
            )
        elif refine_h_positions is not False:
            refined_h = hydrogen & np.isin(np.arange(n), list(refine_h_positions))
        refined_h &= np.where(pivot >= 0, group[pivot], -1) < 0
        riding_arr = (pivot >= 0) & ~refined_h
        held_x, held_u = _held_atoms(structure, ~riding_arr & ~dependent)
        ride = np.flatnonzero(riding_arr)
        ride_pivot = pivot[ride]
        if np.isin(ride_pivot, ride).any():
            raise UnsupportedModel("a riding atom's pivot rides itself; chains are not supported")
        if riding not in ("translate", "idealised"):
            raise ValueError(f"riding must be 'translate' or 'idealised', not {riding!r}")
        kind, frame, shift, reference, lead, rotor, n_rotors, passes = _frames(
            structure, ride, ride_pivot, riding
        )
        if set(values.special) & set(ride.tolist()):
            raise UnsupportedModel("a riding atom on a special position")
        grouped = {i for i, a in enumerate(atoms) if a.group is not None}
        if on_site := sorted(set(values.special) & grouped):
            raise UnsupportedModel(
                "an atom of a rigid group on a special position: "
                + _names([atoms[i].label for i in on_site])
            )
        return cls(
            structure,
            values,
            riding,
            refine_h_positions,
            np.flatnonzero(~riding_arr & ~held_x & ~dependent),
            np.flatnonzero(held_x),
            held_u,
            ride,
            ride_pivot,
            np.flatnonzero(dependent),
            kind,
            frame,
            shift,
            reference,
            lead,
            rotor,
            n_rotors,
            passes,
        )


def _frames(
    structure: Structure,
    ride: np.ndarray,
    ride_pivot: np.ndarray,
    riding: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, int, int]:
    """The frames of the riders as SHELX idealises them, each group following its pivot atom.

    Returns ``Constraints``' ``frame_kind``, ``frame_atoms``, ``frame_shift``,
    ``frame_reference``, ``frame_lead``, ``rotor``, ``n_rotors`` and ``ride_passes``.

    Raises:
        UnsupportedModel: Riding atoms' frames depend on each other.
    """
    atoms, parts = structure.atoms, structure.parts
    n_atoms, n_ride = len(atoms), len(ride)
    typ = np.zeros(n_ride, dtype=int)
    use: list[list[tuple[int, np.ndarray]]] = [[] for _ in ride]
    refs: list[list[tuple[int, np.ndarray]]] = [[] for _ in ride]
    lead = np.full(n_ride, -1)
    leads: dict[tuple[int, int, int], int] = {}
    rotor = np.full(n_ride, -1)
    groups: dict[int, int] = {}
    nbrs = heavy_neighbours(structure) if n_ride else []
    pivot_of = np.full(n_atoms, -1)
    pivot_of[ride] = ride_pivot
    for r, (h, p) in enumerate(zip(ride, ride_pivot, strict=True)):
        m = atoms[h].afix_m if riding == "idealised" else 0
        cand = [(k, sh) for k, sh in nbrs[p] if pivot_of[k] != p]
        # the frame reads the alternates of one PART, as SHELXL: the rider's, else its pivot's,
        # else the lowest among the neighbours
        part = parts[h] or parts[p] or min((parts[k] for k, _ in cand if parts[k]), default=0)
        cand = [(k, sh) for k, sh in cand if not (part and parts[k] and parts[k] != part)]
        if m == 0 or not cand:
            continue
        # SHELXL reads three neighbours for a tertiary CH (m = 1), two for a CH2 (2) and an
        # aromatic or amide H (4), all of them for a BH of a polyhedral borane (15), one else
        use[r] = cand[: {1: 3, 2: 2, 4: 2, 15: 5}.get(m, 1)]
        typ[r] = len(use[r])
        if typ[r] == 1 and m in (8, 13, 14):
            # a hydroxyl or methyl group whose torsion SHELXL keeps or refines: the first
            # hydrogen of the group keeps its input torsion about the bond
            lead[r] = leads.setdefault((int(p), m, int(parts[h])), r)
        elif typ[r] == 1:
            # the others are staggered on the neighbour of that neighbour with the shortest bond
            a, sh_a = use[r][0]
            refs[r] = [
                (k, sh + sh_a)
                for k, sh in nbrs[a]
                if k != p and not (part and parts[k] and parts[k] != part)
            ]
        if m in (13, 14) and atoms[h].afix_n == 7 and typ[r] == 1:
            rotor[r] = groups.setdefault(int(p), len(groups))
    width = 5 + max([1, *map(len, refs)])
    idx = np.tile(ride_pivot[:, None], (1, width))
    shift = np.zeros((n_ride, width, 3))
    for r in range(n_ride):
        for c, (k, sh) in enumerate(use[r]):
            idx[r, c], shift[r, c] = k, sh
        # the last candidate repeated in the unused slots
        for c, (k, sh) in enumerate(refs[r] + refs[r][-1:] * (width - 5 - len(refs[r])), 5):
            idx[r, c], shift[r, c] = k, sh
    has_ref = np.array([bool(c) for c in refs], dtype=bool)
    # a rider's frame reads the positions of its neighbours, which may ride themselves: the
    # riders are placed in as many passes as the longest such chain is deep
    at = np.full(n_atoms, -1)
    at[ride] = np.arange(n_ride)
    depends = at[idx]
    depth = np.zeros(n_ride, dtype=int)
    for _ in range(n_ride + 1):
        below = np.where(depends >= 0, depth[depends] + 1, 0).max(axis=1, initial=0)
        if np.array_equal(below, depth):
            break
        depth = below
    else:
        raise UnsupportedModel("riding atoms whose frames depend on each other are not supported")
    return (
        typ,
        idx,
        shift,
        has_ref,
        lead,
        np.where(rotor < 0, len(groups), rotor),
        len(groups),
        int(depth.max(initial=0)) + 1,
    )


class StructureParameters:
    """Optimiser parameters, riding geometry and special positions.

    The parameters are one flat vector ``p`` (``layout`` places its blocks ``"x"``, ``"u"``,
    ``"iso"``, ``"phi"``, ``"rot"``, ``"size"`` and ``"fv"``), the leaf of everything the
    optimiser differentiates; the value of a parameter is ``theta0 + scale * p``. No reflections,
    form factors or objective are involved, so it can be built and used (for :meth:`unpack`) on
    its own.

    Args:
        constraints: The SHELX model to refine with what its cards tie
            (:meth:`Constraints.of`, which also says how riders are placed and which riding
            hydrogens refine their own position).
        device: Torch device; ``"auto"`` is a GPU if there is one.
        precision: The :class:`~formfactory.core.device.Precision` of the structure factors.
        occupancy_convention: ``"shelx"`` (default: the file's occupancy already carries any
            special-position site-multiplicity factor, as a native SHELX ``.ins`` does, and the
            default ``11`` on a special position is replaced by that factor, as in SHELXL) or
            ``"cif"`` (occupancy 1 on a special position, the multiplicity left to the program,
            as a CIF/Jana-derived model does; :meth:`occupancies` then divides by the number of
            symmetry operations fixing each site).

    The coordinates and displacement parameters the file holds (written ``10 + value``, SHELXL's
    fixed code) are not parameters: the vector has no entry for them, the model takes their
    value from the file, and so every derivative, the normal matrix and the covariance leave
    them out. A rider whose pivot is held still rides. With ``riding="idealised"`` a methyl or
    hydroxyl group (``AFIX mn``, ``m = 13`` or ``14``) on an atom with one other neighbour refines
    its torsion about that bond (``"phi"``) for ``n = 7``, and for ``n = 3`` keeps the torsion of
    its input coordinates, as SHELXL does.

    A rigid group (``AFIX mn``, ``n = 6`` or ``9``) is its first atom, whose position is refined or
    held like any other, and the other atoms at fixed offsets from it, turned by the rotation
    vector of the group (``"rot"``, rad, a Cayley map, exact for any angle) and, for ``n = 9``,
    scaled by one plus its ``"size"``. :meth:`fold` applies both to the offsets and returns them to
    zero, as SHELXL starts every cycle from the current group. With ``riding="idealised"`` a group
    with ``m = 5`` or ``6`` is first replaced by the regular pentagon or hexagon of side ``d``
    (1.42 and 1.39 Å by default) fitted to its atoms by least squares, as SHELXL does before the
    first cycle; atoms at the origin are left out of the fit. A hydrogen riding on an atom of a
    rigid group keeps riding whatever ``refine_h_positions`` asks.

    Attributes:
        free: Indices of the atoms whose own position is refined.
        free_t: :attr:`free` as a tensor.
        fixed_x: Indices of the atoms whose coordinates are held.
        fixed_u: Indices of the atoms whose displacement parameters are held.
        aniso_atoms: Indices of every anisotropic atom, whether its ``U`` is refined or held.
        aniso_idx: Indices of the anisotropic atoms whose ``U`` is refined.
        iso_idx: Indices of the isotropic atoms whose ``U_iso`` is refined.
        ride_t: Indices of the riding atoms, as a tensor.
        pivot_t: The pivot atom of each rider, as a tensor.
        group_first: The first atom of each rigid group.
        group_t: Indices of the atoms of the rigid groups other than their first, as a tensor.
        group_of_t: The rigid group of each of them.
        group_pivot_t: The first atom of the rigid group of each of them.
        size_groups: The rigid groups that change size (``n = 9``), in the order of ``"size"``.
        aniso_t: :attr:`aniso_idx` as a tensor.
        ride_rotor: The rotor of each rider (``n_rotors`` for one that is on no rotor).
        occ_slot: The free-variable slot of each atom's occupancy (0: none).
        occ_c1: The coefficient of the free variable in each atom's occupancy.

    Raises:
        ValueError: ``occupancy_convention`` is out of its allowed set.
    """

    def __init__(
        self,
        constraints: Constraints,
        *,
        device: str = "auto",
        precision: Precision,
        occupancy_convention: str = "shelx",
    ) -> None:
        structure = constraints.structure
        if occupancy_convention not in ("shelx", "cif"):
            raise ValueError(
                f"occupancy_convention must be 'shelx' or 'cif', not {occupancy_convention!r}"
            )
        self.occupancy_convention = occupancy_convention
        # "mixed": phases in float64 (|q.r| reaches ~1e3 rad), reduced mod 2 pi, then the
        # per-atom exp/cos/sin and the sums in float32 -- consumer GPUs run fp64 at 1/64 rate
        # "single": h.f in float32 cycles (|h| f < ~500, error ~1e-4 rad, ~1e-5 Å), for cards
        # with no float64 throughput at all
        self.precision = Precision(precision)
        self.structure = structure
        self.device = torch.device(parse_device(device))
        self.n_atoms = len(structure.atoms)

        values = constraints.values
        self.free, self.group_atoms = constraints.free, constraints.group_atoms
        self.fixed_x = constraints.fixed_x
        self.ride, self.ride_pivot = constraints.ride, constraints.ride_pivot
        cart = self._setup_groups(structure, values, constraints.riding)
        cart = self._setup_riding(structure, cart, constraints)
        self._setup_adp(structure, constraints.held_u)
        self._setup_occupancy(structure, values)
        self._setup_special_positions(values)
        self._create_tensors(structure, cart, values.own_u)

    def _setup_adp(self, structure: Structure, held_u: np.ndarray) -> None:
        """Classify the displacement parameters."""
        atoms = structure.atoms
        dev, dt = self.device, torch.float64
        aniso = np.array([a.aniso is not None for a in atoms])
        ride_u = np.array([a.ride_u for a in atoms])
        iso = ~aniso & ~ride_u
        held_u = held_u & ~ride_u
        self.aniso_atoms = np.flatnonzero(aniso)
        self.aniso_idx = np.flatnonzero(aniso & ~held_u)
        self.iso_idx = np.flatnonzero(iso & ~held_u)
        self.fixed_u = np.flatnonzero(held_u)
        self._aniso_set = set(self.aniso_idx.tolist())
        self.ride_u_idx = np.flatnonzero(ride_u)
        self.u_parent = structure.ride_parent[self.ride_u_idx]
        factors = -np.array([atoms[i].uiso for i in self.ride_u_idx], dtype=float)
        self.u_factor = torch.as_tensor(factors, dtype=dt, device=dev)

    def _setup_occupancy(self, structure: Structure, values: ModelValues) -> None:
        """Occupancies and the free variables they refer to."""
        dev, dt = self.device, torch.float64
        # occupancies c0 + c1 fv: the refined free variables fv_2, fv_3, ...; the share of the
        # site on a special position is in c0 with the SHELX convention
        c0, c1, variable = occupancy_terms(
            structure, values.special if self.occupancy_convention == "shelx" else {}
        )
        used = sorted(set(variable[variable > 0].tolist()))
        self.fv_index = used
        self._fixed_fv = torch.as_tensor(structure.fvar, dtype=dt, device=dev)
        slot = {k: n + 1 for n, k in enumerate(used)}
        self.occ_slot = torch.as_tensor([slot.get(k, 0) for k in variable.tolist()], device=dev)
        self._occ_c0 = torch.as_tensor(c0, dtype=dt, device=dev)
        self.occ_c1 = torch.as_tensor(c1, dtype=dt, device=dev)

    def _setup_special_positions(self, values: ModelValues) -> None:
        """Group the atoms on special positions by their site symmetry."""
        dev, dt = self.device, torch.float64
        # site symmetry: positions and U of atoms on special positions are put on the symmetry
        # of the site at every evaluation, so they stay on it whatever the optimiser does
        self.special = values.special
        # the CIF convention leaves a special-position atom's site multiplicity out of its
        # occupancy (1 on the site, the program divides), so the sum over every symmetry
        # operation double-counts it once per operation that fixes the site; the SHELX
        # convention has it pre-divided in the file, so this is a no-op there.
        divisor = np.ones(self.n_atoms)
        for i, ops in self.special.items():
            divisor[i] = len(ops)
        self.occupancy_divisor = torch.as_tensor(divisor, dtype=dt, device=dev)
        # a position is moved onto its site by x -> M x + c and a U by U -> N U, keeping the
        # coordinates and U components the site leaves free as SHELXL does: the index, M
        # (n, 3, 3) and c (n, 3) of the atoms, and the index and N (n, 6, 6) of the anisotropic
        # ones
        held = set(self.fixed_x.tolist())
        atoms = [i for i in self.special if i not in held]
        maps = [values.site_x[i] for i in atoms]
        self._special_x = (
            [
                (
                    torch.as_tensor(atoms, device=dev),
                    torch.as_tensor(np.array([m for m, _ in maps]), dtype=dt, device=dev),
                    torch.as_tensor(np.array([c for _, c in maps]), dtype=dt, device=dev),
                )
            ]
            if atoms
            else []
        )
        aniso = [i for i in self.special if i in self._aniso_set]
        self._special_u = (
            [
                (
                    torch.as_tensor(aniso, device=dev),
                    torch.as_tensor(
                        np.array([values.site_u[i] for i in aniso]), dtype=dt, device=dev
                    ),
                )
            ]
            if aniso
            else []
        )

    def _create_tensors(self, structure: Structure, cart: np.ndarray, u6_atom: np.ndarray) -> None:
        """Index and reference tensors of the parameter blocks, and the scaled parameter vector."""
        dev, dt = self.device, torch.float64
        self.free_t = torch.as_tensor(self.free, device=dev)
        self._fixed_x_t = torch.as_tensor(self.fixed_x, device=dev)
        self._fixed_x = torch.as_tensor(cart[self.fixed_x], dtype=dt, device=dev)
        self._fixed_u_t = torch.as_tensor(self.fixed_u, device=dev)
        self._fixed_u = torch.as_tensor(u6_atom[self.fixed_u], dtype=dt, device=dev)
        self.aniso_t = torch.as_tensor(self.aniso_idx, device=dev)
        self._iso_t = torch.as_tensor(self.iso_idx, device=dev)
        self._ride_u_t = torch.as_tensor(self.ride_u_idx, device=dev)
        self._u_parent_t = torch.as_tensor(self.u_parent, device=dev)

        # scaled parameters: x = x0 + 0.01 Å * p, U = U0 + 0.001 Å^2 * p (a rough
        # preconditioner: the two blocks differ by an order of magnitude in curvature), free
        # variables fv0 + 0.01 p; the preconditioner replaces the scales with the inverse square
        # root of the Gauss-Newton diagonal
        self._assemble(
            {
                "x": (torch.as_tensor(cart[self.free], dtype=dt, device=dev), 0.01),
                "u": (torch.as_tensor(u6_atom[self.aniso_idx], dtype=dt, device=dev), 0.001),
                "iso": (torch.as_tensor(u6_atom[self.iso_idx, 0], dtype=dt, device=dev), 0.001),
                "phi": (torch.zeros(self.n_rotors, dtype=dt, device=dev), 0.05),
                "rot": (torch.zeros((len(self.group_first), 3), dtype=dt, device=dev), 0.01),
                "size": (torch.zeros(len(self.size_groups), dtype=dt, device=dev), 0.01),
                "fv": (
                    torch.as_tensor(
                        [structure.fvar[k - 1] for k in self.fv_index], dtype=dt, device=dev
                    ),
                    0.01,
                ),
            }
        )

    def _assemble(self, blocks: dict[str, tuple[Tensor, float]]) -> None:
        """The flat vector of the blocks ``name: (reference values, step size)``."""
        self.layout = Layout({name: tuple(values.shape) for name, (values, _) in blocks.items()})
        self.theta0 = torch.cat([values.reshape(-1) for values, _ in blocks.values()])
        self.scale = torch.cat(
            [
                torch.full((values.numel(),), step, dtype=values.dtype, device=values.device)
                for values, step in blocks.values()
            ]
        )
        self.p = torch.zeros_like(self.theta0, requires_grad=True)
        self._blocks = blocks

    def _setup_groups(self, structure: Structure, values: ModelValues, riding: str) -> np.ndarray:
        """The rigid groups; returns the written positions, the fitted rings idealised."""
        dev, dt = self.device, torch.float64
        atoms = structure.atoms
        group = np.array([a.group if a.group is not None else -1 for a in atoms], dtype=int)
        self.group_first = np.unique(group[group >= 0])
        slot = np.searchsorted(self.group_first, group[self.group_atoms])
        self.size_groups = np.flatnonzero([atoms[f].afix_n == 9 for f in self.group_first])
        size_slot = np.zeros(len(self.group_first), dtype=int)
        size_slot[self.size_groups] = np.arange(1, len(self.size_groups) + 1)
        rings = [f for f in self.group_first if atoms[f].afix_m in (5, 6)]
        self._fitted = riding == "idealised" and bool(rings)
        cart = values.written_x
        offset = values.group_offset[self.group_atoms]
        if self._fitted:
            cart = cart.copy()
            for f in rings:
                m = atoms[f].afix_m
                ring = np.flatnonzero((group == f) & (structure.numbers != 1))
                target = np.where((structure.frac[ring] == 0).all(1)[:, None], np.nan, cart[ring])
                cart[ring] = _polygon(target, atoms[f].afix_d or {5: 1.42, 6: 1.39}[m])
            offset = cart[self.group_atoms] - cart[self.group_first[slot]]
        self.group_t = torch.as_tensor(self.group_atoms, device=dev)
        self.group_of_t = torch.as_tensor(slot, device=dev)
        self.group_pivot_t = torch.as_tensor(self.group_first[slot], device=dev)
        self._size_slot = torch.as_tensor(size_slot, device=dev)
        self._group_offset = torch.as_tensor(offset, dtype=dt, device=dev)
        return cart

    def _group_offsets(self, theta: Tensor) -> Tensor:
        """The offsets of the group atoms from their first atom at the parameters ``theta``."""
        q = 0.5 * self.layout.view(theta, "rot")
        zero = torch.zeros_like(q[:, 0])
        k = torch.stack(
            [
                torch.stack([zero, -q[:, 2], q[:, 1]], -1),
                torch.stack([q[:, 2], zero, -q[:, 0]], -1),
                torch.stack([-q[:, 1], q[:, 0], zero], -1),
            ],
            1,
        )
        cayley = (2 / (1 + (q * q).sum(1)))[:, None, None] * (k + k @ k)
        rotation = torch.eye(3, dtype=theta.dtype, device=theta.device) + cayley
        size = 1 + torch.cat([theta.new_zeros(1), self.layout.view(theta, "size")])[self._size_slot]
        return (
            torch.einsum("gij,gj->gi", rotation[self.group_of_t], self._group_offset)
            * size[self.group_of_t, None]
        )

    def _setup_riding(
        self,
        structure: Structure,
        cart: np.ndarray,
        tied: Constraints,
    ) -> np.ndarray:
        """Set up riding geometry as SHELX idealises it, each group following its pivot atom.

        Returns the positions with every rider whose ``AFIX`` card gives ``d`` (and ``m > 0``) at
        that distance from its pivot, along its input direction: as ``model_values`` places it,
        or from its pivot's place in a fitted ring.
        """
        dev, dt = self.device, torch.float64
        values = tied.values
        if self._fitted:
            cart = at_afix_distance(structure, cart, self.ride)
            offset = cart[self.ride] - cart[self.ride_pivot]
        else:
            cart = cart.copy()
            cart[self.ride] = values.placed_x[self.ride]
            offset = values.ride_offset[self.ride]
        self.offset = torch.as_tensor(offset, dtype=dt, device=dev)
        self.riding = tied.riding
        self.ride_t = torch.as_tensor(self.ride, device=dev)
        self.pivot_t = torch.as_tensor(self.ride_pivot, device=dev)
        n_ride = len(self.ride)
        typ, idx = tied.frame_kind, tied.frame_atoms
        self._ride_passes = tied.ride_passes
        self._ride_typ = torch.as_tensor(typ, device=dev)
        self._any_ideal = bool(np.any(typ > 0))
        self._ride_idx = torch.as_tensor(idx, device=dev)
        self._ride_shift = torch.as_tensor(tied.frame_shift, dtype=dt, device=dev)
        self._ride_has_ref = torch.as_tensor(tied.frame_reference, device=dev)
        self.ride_rotor = torch.as_tensor(tied.rotor, device=dev)
        self.n_rotors = tied.n_rotors
        self._ride_lead = torch.as_tensor(tied.frame_lead, device=dev)
        self._ride_fixed_ref = torch.zeros((n_ride, 3), dtype=dt, device=dev)
        self._ride_local = torch.zeros((n_ride, 3), dtype=dt, device=dev)
        self._ride_flap = torch.zeros(n_ride, dtype=dt, device=dev)
        self._ride_cos = torch.zeros(n_ride, dtype=dt, device=dev)
        if n_ride:
            x = torch.as_tensor(cart, dtype=dt, device=dev)
            ex, ey, ez = self.ride_frames(x, fixed=True)
            off = x[self.ride_t] - x[self.pivot_t]
            self._ride_local = torch.stack(
                [(off * ex).sum(1), (off * ey).sum(1), (off * ez).sum(1)], dim=1
            )
            secondary = torch.as_tensor(
                [structure.atoms[h].afix_m == 2 for h in self.ride], device=dev
            ) & (self._ride_typ == 2)
            self._ride_flap = torch.where(secondary, torch.sign(self._ride_local[:, 1]), 0.0)
        return cart

    def ride_frames(
        self,
        x: torch.Tensor,
        fixed: bool = False,
        centre: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Orthonormal frame of every rider.

        Args:
            x: Cartesian positions of all atoms, ``(n_atoms, 3)``.
            fixed: Also pick a fixed reference direction (the first call, from the setup).
            centre: The pivot positions ``(R, 3)`` when already gathered.

        Returns:
            The x, y and z axes, each ``(R, 3)``.
        """

        def unit(v: Tensor) -> Tensor:  # smooth at v = 0, also in 2nd derivatives
            return v / torch.sqrt((v * v).sum(-1, keepdim=True) + 1e-24)

        if centre is None:
            centre = x[self.pivot_t]
        pos = x[self._ride_idx] + self._ride_shift  # (R, 5 + candidates, 3)
        typ = self._ride_typ[:, None]
        # zero for unused slots, which pass no gradient back
        u = unit(pos[:, :5] - centre[:, None]) * (torch.arange(5, device=x.device) < typ)[..., None]
        total = u.sum(1)
        # three neighbours: the normal to the plane through the tips of the unit bonds, so that
        # the three angles to the rider are equal, as SHELXL places a tertiary CH
        normal = torch.linalg.cross(u[:, 1] - u[:, 0], u[:, 2] - u[:, 0])
        normal = torch.where((normal * total).sum(1, keepdim=True) < 0, -normal, normal)
        z = torch.where(typ == 1, u[:, 0], unit(torch.where(typ == 3, normal, total)))
        # one neighbour: the torsion reference is the neighbour of that neighbour with the
        # shortest bond to it, as SHELXL staggers a methyl group, else a fixed direction
        cand = pos[:, 5:] - pos[:, :1]
        near = (cand * cand).sum(-1).argmin(1)
        ref = torch.where(
            self._ride_has_ref[:, None], cand[torch.arange(len(cand)), near], self._ride_fixed_ref
        )
        xv = torch.where(typ == 1, ref, torch.where(typ == 2, u[:, 0] - u[:, 1], u[:, 0]))
        cos = (u[:, 0] * u[:, 1]).sum(1)
        if fixed:  # first call: the fixed references and the angle of each pair of neighbours
            # the first hydrogen's input offset for a group that keeps its torsion, an axis for
            # a one-neighbour group whose neighbour has no partner
            lone = (typ[:, 0] == 1) & ~self._ride_has_ref
            trial = torch.tensor([1.0, 0.0, 0.0], dtype=x.dtype, device=x.device).expand_as(z)
            trial = torch.where(
                (z[:, :1].abs() > 0.9),
                torch.tensor([0.0, 1.0, 0.0], dtype=x.dtype, device=x.device).expand_as(z),
                trial,
            )
            led = self._ride_lead >= 0
            trial = torch.where(
                led[:, None], (x[self.ride_t] - centre)[self._ride_lead.clamp(min=0)], trial
            )
            self._ride_fixed_ref = torch.where(lone[:, None], trial, self._ride_fixed_ref)
            self._ride_cos = cos
            xv = torch.where(lone[:, None], trial, xv)
        ex = unit(xv - (xv * z).sum(1, keepdim=True) * z)
        ey = torch.linalg.cross(z, ex)
        # a CH2 turns each hydrogen about ex: SHELXL sets H-C-H to 110.9 + 8 cos(X-C-Y) degrees
        turn = self._ride_flap * math.radians(4.0) * (cos - self._ride_cos)
        c, s = torch.cos(turn)[:, None], torch.sin(turn)[:, None]
        return ex, c * ey + s * z, c * z - s * ey

    def fold(self) -> None:
        """Absorb the current steps into the reference values and zero the parameters.

        The rotations and size changes of the rigid groups go into their offsets and return to
        zero.
        """
        with torch.no_grad():
            self.theta0 += self.scale * self.p
            self.p.zero_()
            if len(self.group_atoms):
                self._group_offset = self._group_offsets(self.theta0)
                self.layout.view(self.theta0, "rot").zero_()
                self.layout.view(self.theta0, "size").zero_()

    def unpack(self, p: Tensor | None = None) -> Model:
        """The model of a parameter vector, differentiable with respect to it.

        The atoms of the rigid groups are placed about their first atom, riding atoms on their
        pivots, atoms on special positions on their sites, and the occupancies follow the free
        variables.

        Args:
            p: The parameter vector; ``p`` when omitted.

        Returns:
            The model.
        """
        return self._model(self.theta0 + self.scale * (self.p if p is None else p))

    def _model(self, theta: Tensor) -> Model:
        """The model of the parameter values ``theta`` (the reference plus the scaled steps)."""
        lay = self.layout
        # each atom belongs to exactly one group; index_add into zeros has a cheaper backward. No
        # operation here is in place, so the batched backward of the covariance can vectorise it
        x = theta.new_zeros((self.n_atoms, 3)).index_add(0, self.free_t, lay.view(theta, "x"))
        if len(self.fixed_x):
            x = x.index_add(0, self._fixed_x_t, self._fixed_x)
        for index, rot, trans in self._special_x:
            x = x.index_copy(0, index, torch.einsum("gij,gj->gi", rot, x[index]) + trans)
        if len(self.group_atoms):
            x = x.index_add(0, self.group_t, x[self.group_pivot_t] + self._group_offsets(theta))
        if len(self.ride) and not self._any_ideal:
            x = x.index_add(0, self.ride_t, x[self.pivot_t] + self.offset)
        elif len(self.ride):
            centre = x[self.pivot_t]
            phi = torch.cat([lay.view(theta, "phi"), theta.new_zeros(1)])[self.ride_rotor]
            c0, c1, c2 = self._ride_local.unbind(1)
            a0 = c0 * torch.cos(phi) - c1 * torch.sin(phi)
            a1 = c0 * torch.sin(phi) + c1 * torch.cos(phi)
            for _ in range(self._ride_passes):
                ex, ey, ez = self.ride_frames(x, centre=centre)
                ideal = a0[:, None] * ex + a1[:, None] * ey + c2[:, None] * ez
                off = torch.where((self._ride_typ > 0)[:, None], ideal, self.offset)
                x = x.index_copy(0, self.ride_t, centre + off)

        u = theta.new_zeros((self.n_atoms, 6)).index_add(0, self.aniso_t, lay.view(theta, "u"))
        iso = lay.view(theta, "iso")
        u = u.index_add(0, self._iso_t, F.pad(iso[:, None].expand(-1, 3), (0, 3)))
        for index, maps in self._special_u:
            u = u.index_copy(0, index, torch.einsum("nij,nj->ni", maps, u[index]))
        if len(self.fixed_u):
            u = u.index_add(0, self._fixed_u_t, self._fixed_u)
        if len(self.ride_u_idx):
            ueq = u[self._u_parent_t, :3].mean(dim=1)
            u = u.index_add(
                0, self._ride_u_t, F.pad((self.u_factor * ueq)[:, None].expand(-1, 3), (0, 3))
            )

        fv = lay.view(theta, "fv")
        occ = self._occ_c0 + self.occ_c1 * torch.cat([theta.new_zeros(1), fv])[self.occ_slot]
        if self.occupancy_convention == "cif":
            occ = occ / self.occupancy_divisor
        none = theta.new_zeros(0)
        return Model(x, u, occ, theta.new_zeros(()), theta.new_zeros(()), none, none, fv)

    def atoms(self) -> Atoms:
        """The positions, ``U`` and occupancies of the current parameters, differentiable.

        Returns:
            The atoms of :meth:`unpack`.
        """
        model = self.unpack()
        return Atoms(model.x, model.u, model.occ)

    def positions(self) -> torch.Tensor:
        """Cartesian positions of the current parameters.

        Returns:
            Positions, ``(n, 3)``.
        """
        return self.unpack().x

    def u6(self) -> torch.Tensor:
        """Cartesian ``U`` of every atom at the current parameters.

        Returns:
            ``(n, 6)``: U11 U22 U33 U12 U13 U23.
        """
        return self.unpack().u

    def occupancies(self) -> torch.Tensor:
        """Site occupancies at the current parameters, free variables applied.

        Returns:
            Occupancies, ``(n,)``.
        """
        return self.unpack().occ

    def free_variable_values(self) -> dict[int, float]:
        """Refined ``FVAR`` values by index (2, 3, ...).

        Returns:
            Value of each refined free variable.
        """
        with torch.no_grad():
            return {k: float(v) for k, v in zip(self.fv_index, self.unpack().fv, strict=True)}

    def refined(self) -> tuple[np.ndarray, np.ndarray]:
        """The refined model on the host.

        Returns:
            ``(frac, u_cart)``: fractional coordinates ``(n, 3)`` and Cartesian ``U``
            ``(n, 3, 3)``.
        """
        with torch.no_grad():
            model = self.unpack()
            frac = model.x.cpu().numpy() @ self.structure.cell.inverse
            u = u_matrix(model.u).cpu().numpy()
        return frac, u
