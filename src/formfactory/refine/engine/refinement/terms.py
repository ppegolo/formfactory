"""The restraints of the least squares in one form: a residual function over index tensors.

A ``Term`` is one restraint kind over ``T`` instances. ``residual`` maps the positions and
``U`` of the ``a`` atoms of every instance and its ``target`` to a vector of residuals, and
``sigma`` scales them. The loss the Gauss-Newton curvature (``vmap`` of ``jacrev`` of the same
function) and the release of atoms all derive from that one function.

``DFIX``/``DANG``, ``SADI`` and ``FLAT`` come from the parsed geometric restraints
(``geometry_terms``), the ``RIGU``, ``DELU``, ``ISOR`` and ``SIMU`` from the
instructions and the bonding of the model (``adp_terms``).
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING

import numpy as np
import torch
from torch.func import jacrev, vmap

from formfactory.refine.engine.refinement.restraint_cards import adp_scopes
from formfactory.refine.engine.refinement.restraints import (
    DistanceRestraint,
    EqualDistanceRestraint,
    PlanarityRestraint,
    Restraint,
    merged_esd,
)
from formfactory.refine.parameters import u_matrix, u_vector
from formfactory.structure.cell import adp_cartesian_to_cif
from formfactory.structure.geometry import bonded_pairs, neighbour_pairs

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from torch import Tensor

    from formfactory.refine.engine.refinement.parameters import RefinementParameters
    from formfactory.refine.engine.refinement.restraints import AdpEsds
    from formfactory.structure.cell import Cell
    from formfactory.structure.structure import Structure

    Shift = Callable[[Tensor], Tensor]
    Residual = Callable[[Tensor, Tensor, Tensor, Shift], Tensor]

#: unit vector whose part normal to the interatomic vector is the y axis of the ``RIGU`` frame
RIGU_AXIS = (0.384491, 0.618470, 0.685318)
#: the ``p`` of the ``RIGU`` esd, Å (``U_eq`` is compared with ``p^2``)
RIGU_P = 0.4
#: ``RIGU`` leaves out ``U_zz`` for a pair whose atomic numbers differ by more than this
RIGU_ZZ_MAX_DZ = 7


@dataclass
class Term:
    """One restraint kind over ``T`` instances of ``a`` atoms.

    Attributes:
        kind: ``"DFIX"``, ``"SADI"``, ``"FLAT"``, ``"RIGU"``, ``"DELU"``, ``"ISOR"`` or
            ``"SIMU"``.
        residual: ``residual(x, u, target, shift)`` of the Cartesian positions ``(T, a, 3)``, the
            Cartesian ``U`` ``(T, a, 6)``, the targets ``(T,)`` and the function that gives the
            lattice vector nearest to a Cartesian difference
            (``formfactory.refine.engine.refinement.parameters.RefinementParameters.lattice_shift``);
            the residuals before the division by ``sigma``, ``(T, k)``.
        atoms: The atoms of every instance, ``(T, a)``.
        target: The target of every instance, ``(T,)``; unused by the kinds without one.
        sigma: The standard uncertainty of every instance, ``(T,)``.
    """

    kind: str
    residual: Residual
    atoms: Tensor
    target: Tensor
    sigma: Tensor

    def loss(self, x: Tensor, u: Tensor, shift: Shift) -> Tensor:
        """The sum of the squared weighted residuals.

        Args:
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            shift: The nearest-lattice-vector function of the parameters.

        Returns:
            The scalar loss.
        """
        r = self.residual(x[self.atoms], u[self.atoms], self.target, shift)
        return ((r / self.sigma[:, None]) ** 2).sum()

    def add_curvature(
        self,
        rx: Tensor,
        ru: Tensor,
        x: Tensor,
        u: Tensor,
        shift: Shift,
        owner: Tensor,
    ) -> None:
        """Add the diagonal of the Gauss-Newton matrix ``J^T J`` of the weighted residuals.

        Args:
            rx: The curvature of the positions, ``(n_atoms, 3)``, added to in place.
            ru: The curvature of ``U``, ``(n_atoms, 6)``, added to in place.
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            shift: The nearest-lattice-vector function of the parameters.
            owner: For every atom the atom whose position it follows (a rider's pivot).
        """

        def single(xi: Tensor, ui: Tensor, ti: Tensor) -> Tensor:
            return self.residual(xi[None], ui[None], ti[None], shift)[0]

        gx, gu = vmap(jacrev(single, argnums=(0, 1)))(x[self.atoms], u[self.atoms], self.target)
        for g, target, ids in ((gx, rx, owner[self.atoms]), (gu, ru, self.atoms)):
            # a parameter in several slots of an instance has the sum of their derivatives
            same = (ids[:, :, None] == ids[:, None, :]).to(g.dtype)
            shared = same.sum(-1)
            if bool((shared > 1).any()):
                g = torch.einsum("tsr,tkrc->tksc", same, g)
            weight = self.sigma[:, None, None] ** -2 / shared[:, :, None]
            target.index_add_(0, ids.reshape(-1), ((g**2).sum(1) * weight).reshape(-1, g.shape[-1]))

    def count(self, x: Tensor, u: Tensor, shift: Shift) -> int:
        """The number of restraints as SHELXL counts them, one per residual.

        Args:
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            shift: The nearest-lattice-vector function of the parameters.

        Returns:
            The number of restraints.
        """
        return self.residual(x[self.atoms], u[self.atoms], self.target, shift).numel()

    def release(self, free: Tensor) -> tuple[list[Term], int]:
        """Drop the instances that bind only atoms of a set.

        Args:
            free: Boolean mask of the released atoms, ``(n_atoms,)``.

        Returns:
            The terms that remain (none if every instance went) and the number of instances
            removed.
        """
        inside = free[self.atoms].all(1)
        keep = ~inside
        kept = replace(
            self, atoms=self.atoms[keep], target=self.target[keep], sigma=self.sigma[keep]
        )
        return ([kept] if len(kept.atoms) else []), int(inside.sum())


class _DistanceTerm(Term):
    """``DFIX``/``DANG``: a distance held at its target, or above it for a negative target."""

    def count(self, x: Tensor, u: Tensor, shift: Shift) -> int:
        """The number of restraints: a negative target counts while the pair is closer than it.

        Args:
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            shift: The nearest-lattice-vector function of the parameters.

        Returns:
            The number of restraints.
        """
        r = self.residual(x[self.atoms], u[self.atoms], self.target, shift)[:, 0]
        return int(((self.target >= 0) | (r < 0)).sum())


class _EqualDistanceTerm(Term):
    """``SADI``: the ``n`` distances of the pairs ``atoms.reshape(T, n, 2)`` held equal."""

    def count(self, x: Tensor, u: Tensor, shift: Shift) -> int:
        """The number of restraints: the ``n (n - 1) / 2`` differences of every two distances.

        Args:
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            shift: The nearest-lattice-vector function of the parameters.

        Returns:
            The number of restraints.
        """
        n = self.atoms.shape[1] // 2
        return len(self.atoms) * n * (n - 1) // 2

    def release(self, free: Tensor) -> tuple[list[Term], int]:
        """Drop the pairs inside a set of atoms, and the instances left with fewer than two.

        Args:
            free: Boolean mask of the released atoms, ``(n_atoms,)``.

        Returns:
            The terms that remain, one per number of surviving pairs, and the number of pairs
            removed.
        """
        pairs = self.atoms.reshape(len(self.atoms), -1, 2)
        inside = free[pairs].all(-1)
        left = (~inside).sum(1)
        terms: list[Term] = []
        for m in left.unique().tolist():
            if m < 2:
                continue
            rows = left == m
            terms.append(
                replace(
                    self,
                    atoms=pairs[rows][~inside[rows]].reshape(-1, 2 * m),
                    target=self.target[rows],
                    sigma=self.sigma[rows],
                )
            )
        return terms, int(inside.sum())


def _distance(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
    """``|x_j - x_i| - |target|``, over the nearest image; zero above it for a negative target."""
    d = x[:, 1] - x[:, 0]
    r = torch.linalg.norm(d - shift(d), dim=-1) - target.abs()
    return torch.where(target < 0, r.clamp(max=0), r)[:, None]


def _equal_distances(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
    """``sqrt(n) (d_k - mean d)``: squares to the sum over every two of the ``n`` distances."""
    d = x[:, 1::2] - x[:, 0::2]
    dist = torch.linalg.norm(d - shift(d), dim=-1)
    return dist.shape[1] ** 0.5 * (dist - dist.mean(1, keepdim=True))


def _plane(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
    """SHELXL's ``FLAT``: the triple products ``(x2 - x1) x (x3 - x1) . (xk - x1)``, ``k >= 4``."""
    e = x[:, 1:] - x[:, :1]
    e = e - shift(e)
    return (torch.linalg.cross(e[:, 0], e[:, 1])[:, None] * e[:, 2:]).sum(-1)


def _along_pair(x: Tensor, u: Tensor, shift: Shift) -> tuple[Tensor, Tensor, Tensor]:
    """The unit vector ``z`` from atom 0 to atom 1, ``|d|`` squared and ``(U_0 - U_1) z``.

    The positions are constants: SHELXL does not differentiate the direction.
    """
    d = (x[:, 1] - x[:, 0]).detach()
    d = d - shift(d)
    z = d / torch.linalg.norm(d, dim=-1, keepdim=True)
    dz = torch.einsum("pab,pb->pa", u_matrix(u[:, 0]) - u_matrix(u[:, 1]), z)
    return z, (d**2).sum(-1), dz


def _rigu(shrink: float, with_zz: bool) -> Residual:
    """RIGU (Thorn, Dittrich & Sheldrick, Acta A68, 448 (2012)) of a pair, as SHELXL has it.

    In a frame with z along the interatomic vector, y along the part of ``RIGU_AXIS`` normal to z
    and x = y z, the differences of ``U_zz``, ``U_xz`` and ``U_yz`` of the two atoms (the first
    left out without ``with_zz``) are restrained to zero with the esds ``s g``, ``s g^2`` and
    ``s g^3``, ``g = d sqrt(1 + (U_eq,A + U_eq,B) / p^2)`` with ``p = 0.4`` (``d`` the distance).
    SHELXL takes the frame vectors with their x and y components times ``shrink``, which is
    below 1 in an oblique cell. The esd scaling is held within an evaluation.
    """

    def residual(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
        z, d2, _ = _along_pair(x, u, shift)
        axis = torch.as_tensor(RIGU_AXIS, dtype=x.dtype, device=x.device)
        y = axis - (z @ axis)[:, None] * z
        y = y / torch.linalg.norm(y, dim=-1, keepdim=True)
        scale = torch.tensor([shrink, shrink, 1.0], dtype=x.dtype, device=x.device)
        frame = torch.stack([z, torch.linalg.cross(y, z), y], dim=1)[:, 0 if with_zz else 1 :]
        du = u_matrix(u[:, 0]) - u_matrix(u[:, 1])
        out = torch.einsum("pka,a,pab,b,pb->pk", frame, scale, du, scale, z)
        with torch.no_grad():
            g = (d2 * (1 + u[:, :, :3].mean(-1).sum(-1) / RIGU_P**2)).sqrt()
        return out / g[:, None] ** torch.arange(4 - out.shape[1], 4, device=g.device)

    return residual


def _delu(shrink: float) -> Residual:
    """DELU: ``U_zz`` along the vector of a pair restrained equal.

    As for ``RIGU``, SHELXL takes the x and y components of the unit vector times ``shrink``.
    """

    def residual(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
        z, _, _ = _along_pair(x, u, shift)
        z = z * torch.tensor([shrink, shrink, 1.0], dtype=x.dtype, device=x.device)
        du = u_matrix(u[:, 0]) - u_matrix(u[:, 1])
        return torch.einsum("pa,pab,pb->p", z, du, z)[:, None]

    return residual


def _isor(to_cif: Tensor) -> Residual:
    """ISOR: the six components of ``U - U_eq 1`` in the ``U^{ij}`` of the crystal axes.

    ``to_cif`` takes the Cartesian ``U`` there, as for :func:`_simu`.
    """

    def residual(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
        m = u_matrix(u[:, 0])
        ueq = torch.diagonal(m, dim1=1, dim2=2).mean(1)
        eye = torch.eye(3, dtype=m.dtype, device=m.device)
        return u_vector(m - ueq[:, None, None] * eye) @ to_cif.T

    return residual


def _simu(to_cif: Tensor, first_iso: bool, second_iso: bool) -> Residual:
    """SIMU of a pair, as SHELXL has it.

    The residuals are the six components of ``U_i - U_j`` of the ``U^{ij}`` of the crystal axes
    (``to_cif`` takes the Cartesian ``U`` there). An isotropic atom is ``U_iso 1``, except that its
    six components are all ``U_iso`` when it is the first of the pair and the second atom is
    anisotropic. Two isotropic atoms are restrained by ``U_iso`` alone.
    """

    def residual(x: Tensor, u: Tensor, target: Tensor, shift: Shift) -> Tensor:
        if first_iso and second_iso:
            return (u[:, 0, 0] - u[:, 1, 0])[:, None]
        first = u[:, 0, :1].expand(-1, 6) if first_iso else u[:, 0] @ to_cif.T
        return first - u[:, 1] @ to_cif.T

    return residual


def _to_cif(cell: Cell, device: torch.device | str) -> Tensor:
    """The ``(6, 6)`` matrix from the Cartesian ``U`` to the ``U^{ij}`` of the crystal axes.

    Both are ``U11 U22 U33 U12 U13 U23``.
    """
    basis = np.zeros((6, 3, 3))
    for k, (i, j) in enumerate([(0, 0), (1, 1), (2, 2), (0, 1), (0, 2), (1, 2)]):
        basis[k, i, j] = basis[k, j, i] = 1.0
    cif = adp_cartesian_to_cif(basis, cell)[:, [0, 1, 2, 0, 0, 1], [0, 1, 2, 1, 2, 2]]
    return torch.as_tensor(cif.T, device=device)


def _bond_counts(structure: Structure, atoms: np.ndarray) -> np.ndarray:
    """The number of atoms of ``atoms`` bonded to each, its symmetry and lattice images counted.

    The bonds are those of ``bonded_pairs``; an image bonded across a symmetry element or a lattice
    translation counts as a bond, as in SHELXL's connectivity table.
    """
    pairs = neighbour_pairs(
        structure,
        0.5,
        atoms=atoms,
        symmetry=True,
        wrap=True,
        self_images=True,
        min_distance=0.1,
        waters_apart=True,
    )
    ops = structure.operations
    rot, trans = ops.rot[pairs.symmetry], ops.trans[pairs.symmetry]
    images = (np.einsum("mab,mb->ma", rot, structure.frac[atoms][pairs.j] % 1.0) + trans) % 1.0
    found = {
        (i, *xyz)
        for i, xyz in zip(pairs.i.tolist(), np.round(images + pairs.shift, 3).tolist(), strict=True)
    }
    return np.bincount([i for i, *_ in found], minlength=len(atoms))


def _term(
    kind: str,
    residual: Residual,
    atoms: Sequence[Sequence[int]] | np.ndarray,
    sigma: Sequence[float] | np.ndarray,
    device: torch.device | str,
    target: Sequence[float] | None = None,
    cls: type[Term] = Term,
) -> Term:
    """A term over the instances ``atoms`` (one row each), as tensors on ``device``."""
    sigma_t = torch.as_tensor(np.asarray(sigma, dtype=float), device=device)
    return cls(
        kind,
        residual,
        torch.as_tensor(np.asarray(atoms, dtype=np.int64), device=device),
        torch.zeros_like(sigma_t)
        if target is None
        else torch.as_tensor(np.asarray(target, dtype=float), device=device),
        sigma_t,
    )


def geometry_terms(
    restraints: Sequence[Restraint],
    device: torch.device | str,
) -> list[Term]:
    """The terms of parsed ``DFIX``/``DANG``/``SADI``/``FLAT`` restraints.

    One ``DFIX`` term holds every distance; the ``SADI`` and ``FLAT`` restraints are grouped by
    their number of pairs and of atoms. ``FLAT`` restrains the triple products ``(x2 - x1) x
    (x3 - x1) . (xk - x1)`` to zero (Å^3, ``n - 3`` terms), ``SADI`` every pairwise difference of
    its distances (``n (n - 1) / 2`` terms).

    Args:
        restraints: The restraints, as
            ``formfactory.refine.engine.refinement.restraint_cards.parse_restraints`` returns
            them.
        device: Device of the index tensors.

    Returns:
        The terms.
    """
    pairs = [r for r in restraints if isinstance(r, DistanceRestraint)]
    terms = []
    if pairs:
        terms.append(
            _term(
                "DFIX",
                _distance,
                [[r.i, r.j] for r in pairs],
                [r.sigma for r in pairs],
                device,
                [r.target for r in pairs],
                cls=_DistanceTerm,
            )
        )
    for kind, residual, cls, rows in (
        (
            "SADI",
            _equal_distances,
            _EqualDistanceTerm,
            [
                ([a for pair in r.pairs for a in pair], r.sigma)
                for r in restraints
                if isinstance(r, EqualDistanceRestraint)
            ],
        ),
        (
            "FLAT",
            _plane,
            Term,
            [(r.atoms, r.sigma) for r in restraints if isinstance(r, PlanarityRestraint)],
        ),
    ):
        for size in sorted({len(atoms) for atoms, _ in rows}):
            group = [(atoms, sigma) for atoms, sigma in rows if len(atoms) == size]
            terms.append(
                _term(
                    kind,
                    residual,
                    [atoms for atoms, _ in group],
                    [sigma for _, sigma in group],
                    device,
                    cls=cls,
                )
            )
    return terms


def adp_terms(
    params: RefinementParameters,
    cards: dict[str, AdpEsds],
) -> list[Term]:
    """The terms of the ``RIGU``, ``DELU``, ``ISOR`` and ``SIMU`` cards.

    ``RIGU`` and ``DELU`` bind every 1,2 (``s1``) and 1,3 (``s2``) pair of the anisotropic
    non-hydrogen atoms (``RIGU`` without ``U_zz`` when the atomic numbers differ by more than
    ``RIGU_ZZ_MAX_DZ``) and ``ISOR`` each of those atoms, with ``st`` for the terminal ones: those
    with at most one bond to a non-hydrogen atom, isotropic ones included. As in SHELXL, a bond to a
    symmetry or lattice image counts for the terminal atoms, but no pair is made with an image.
    A card with a residue qualifier takes the atoms of each residue it names on their own, the
    pairs bonded within it, and a pair or atom that several cards of a kind restrain takes the
    esd that ``merged_esd`` merges. ``ISOR`` restrains the six components of ``U - U_eq 1`` of
    the crystal axes; an esd of zero leaves the atoms out.
    ``SIMU`` binds every pair of the listed atoms (all non-hydrogen atoms without a list) closer
    than ``dmax`` whatever their PART, isotropic atoms and hydrogens included, with esd ``s``
    (``st`` when either atom has exactly one bond to a non-hydrogen atom): the six components of
    ``U_i - U_j`` (an isotropic atom is ``U_iso 1``), one for a pair of isotropic atoms. A pair that
    several ``SIMU`` cards bind is restrained once, with the smallest of their esds, as in SHELXL.

    Args:
        params: The structure's parametrisation.
        cards: The ``RIGU``/``DELU``/``ISOR`` esds by card name with its qualifier
            (``formfactory.refine.engine.refinement.restraint_cards.adp_restraint_cards``).

    Returns:
        The terms; none when neither ``cards`` nor a ``SIMU`` card asks for one.

    A residue qualifier in ``cards`` that matches no residue is an ``InputError``.
    """
    structure, device = params.structure, params.device
    terms = []
    non_h = np.flatnonzero(structure.numbers != 1)
    bonds = dict(zip(non_h.tolist(), _bond_counts(structure, non_h).tolist(), strict=True))
    cell = structure.cell
    shrink = float(np.sqrt(3 / (cell.lengths * np.linalg.norm(cell.reciprocal, axis=1)).sum()))
    to_cif = _to_cif(cell, device)
    heavy = params.aniso_atoms[structure.numbers[params.aniso_atoms] != 1]
    if cards and len(heavy):
        residue = np.array([a.residue for a in structure.atoms])
        esds: dict[str, dict[tuple[int, ...], float]] = {"RIGU": {}, "DELU": {}, "ISOR": {}}
        for card, (s1, s2) in cards.items():
            kind = card.partition("_")[0]
            for scope in adp_scopes(structure, card):
                members = heavy if scope is None else heavy[residue[heavy] == scope]
                if kind == "ISOR":
                    found = [((i,), s2 if bonds[i] <= 1 else s1) for i in members.tolist()]
                else:
                    one_two, one_three, _ = bonded_pairs(structure, members)
                    found = [(tuple(p), s1) for p in one_two.tolist()]
                    found += [(tuple(p), s2) for p in one_three.tolist()]
                for atoms, esd in found:
                    held = esds[kind].get(atoms)
                    esds[kind][atoms] = esd if held is None else merged_esd(held, esd)
        pairs = np.array(list(esds["RIGU"]), dtype=int).reshape(-1, 2)
        sigma = np.array(list(esds["RIGU"].values()))
        if len(pairs):
            dz = np.abs(np.diff(structure.numbers[pairs], axis=1))[:, 0]
            for with_zz, rows in ((True, dz <= RIGU_ZZ_MAX_DZ), (False, dz > RIGU_ZZ_MAX_DZ)):
                if rows.any():
                    terms.append(
                        _term("RIGU", _rigu(shrink, with_zz), pairs[rows], sigma[rows], device)
                    )
        for kind, residual in (("DELU", _delu(shrink)), ("ISOR", _isor(to_cif))):
            kept = {atoms: esd for atoms, esd in esds[kind].items() if esd > 0}
            if kept:
                terms.append(_term(kind, residual, list(kept), list(kept.values()), device))
    simu_cards = params.problem.simu
    if simu_cards:
        aniso = set(params.aniso_atoms.tolist())
        simu_esd: dict[tuple[int, int], float] = {}
        for simu in simu_cards:
            members = non_h if simu.atoms is None else np.asarray(simu.atoms, dtype=int)
            for i, j in close_pairs(structure, members, simu.dmax, plain=True).tolist():
                here = simu.st if bonds.get(i) == 1 or bonds.get(j) == 1 else simu.s
                simu_esd[i, j] = min(simu_esd.get((i, j), here), here)
        groups: dict[tuple[bool, bool], tuple[list, list]] = {
            (a, b): ([], []) for a in (False, True) for b in (False, True)
        }
        for (i, j), value in simu_esd.items():
            pairs_, sigma_ = groups[i not in aniso, j not in aniso]
            pairs_.append((i, j))
            sigma_.append(value)
        terms += [
            _term("SIMU", _simu(to_cif, *iso), pairs_, sigma_, device)
            for iso, (pairs_, sigma_) in groups.items()
            if pairs_
        ]
    return terms


def close_pairs(
    structure: Structure,
    atoms: np.ndarray,
    dmax: float,
    *,
    plain: bool = False,
) -> np.ndarray:
    """Pairs of ``atoms`` closer than ``dmax`` (Å), as an ``(n, 2)`` array, first below second.

    Args:
        structure: Model the atoms belong to.
        atoms: Indices into ``structure.atoms``.
        dmax: Distance limit, Å.
        plain: Pair by distance alone: alternates of different PART, and waters with atoms of
            other residues, pair too.

    Returns:
        The ``(n, 2)`` pair indices.
    """
    atoms = np.asarray(atoms)
    near = neighbour_pairs(
        structure,
        dmax,
        atoms=atoms,
        radii=None,
        wrap=True,
        waters_apart=not plain,
        parts_apart=not plain,
    )
    upper = near.i < near.j
    pairs = set(zip(near.i[upper].tolist(), near.j[upper].tolist(), strict=True))
    return atoms[np.array(sorted(pairs), dtype=int).reshape(-1, 2)]
