"""The geometry table: bond lengths, angles and hydrogen bonds over symmetry images."""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

from formfactory.structure.constants import COVALENT_RADII
from formfactory.structure.geometry import BOND_TOLERANCE, covalent_radii, neighbour_pairs
from formfactory.tables.read import table_labels

if TYPE_CHECKING:
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.structure import Structure


def _symmetry_code(s: int, n: np.ndarray) -> str:
    """The CIF site-symmetry code ``s_klm`` of operation ``s`` and translation ``n``, or ``"."``."""
    n = np.asarray(n, dtype=int)
    if s == 0 and not n.any():
        return "."
    return f"{s + 1}_{5 + n[0]}{5 + n[1]}{5 + n[2]}"


HBOND_ACCEPTORS = ("N", "O", "F", "S", "CL", "BR", "I")


def _column(rows: list, k: int) -> np.ndarray:
    """Entry ``k`` of every row, as integers."""
    return np.array([r[k] for r in rows], dtype=int)


@dataclass(frozen=True)
class _Bonds:
    """Bonds from ``i`` to the image ``R_op x_j + t_op + shift`` of ``j``, one per row."""

    i: np.ndarray
    j: np.ndarray
    op: np.ndarray
    shift: np.ndarray


@dataclass(frozen=True)
class _Angles:
    """Angles at ``centre`` between the images of two atoms bonded to it, one per row.

    The images are ``R_op_a x_a + t_op_a + shift_a`` and the same for ``b``.
    """

    centre: np.ndarray
    a: np.ndarray
    op_a: np.ndarray
    shift_a: np.ndarray
    b: np.ndarray
    op_b: np.ndarray
    shift_b: np.ndarray


@dataclass(frozen=True)
class _Contacts:
    """Hydrogen bonds D-H...A, one per row, A the image ``R_op x + t_op + shift``."""

    hydrogen: np.ndarray
    donor: np.ndarray
    acceptor: np.ndarray
    op: np.ndarray
    shift: np.ndarray


class _Pairs:
    """The atoms, symmetry operations and lattice translations of what the table measures.

    ``bonds``, ``angles`` and ``contacts`` hold indices into the atoms and the operations and
    integer translations, one row per measurement; ``legs`` are the positions every measurement
    reads, each an atom and, for a symmetry image, its operation and translation.

    Args:
        model: The refined model.
        reach: Largest H...A distance beyond the covalent radius of A, Å.
    """

    def __init__(self, model: RefinedModel, reach: float) -> None:
        structure = model.structure
        cell = np.array(structure.cell.matrix)
        frac = model.frac
        self.rot = torch.tensor(structure.operations.rot, dtype=torch.float64)
        self.trans = torch.tensor(structure.operations.trans, dtype=torch.float64)
        self.cell = torch.as_tensor(cell)
        arms = bond_list(structure, frac, unique=False)
        rows = bond_list(structure, frac)
        self.bonds = _Bonds(
            _column(rows, 0), _column(rows, 1), _column(rows, 2), _column(rows, 3).reshape(-1, 3)
        )
        around: dict[int, list] = {}
        for i, j, s, n, _ in arms:
            around.setdefault(i, []).append((j, s, n))
        pairs = [
            (c, *a, *b)
            for c, near in sorted(around.items())
            for p, a in enumerate(near)
            for b in near[p + 1 :]
        ]
        self.angles = _Angles(
            _column(pairs, 0),
            _column(pairs, 1),
            _column(pairs, 2),
            _column(pairs, 3).reshape(-1, 3),
            _column(pairs, 4),
            _column(pairs, 5),
            _column(pairs, 6).reshape(-1, 3),
        )
        donors = {
            i: j
            for i, j, s, n, _ in arms
            if structure.atoms[i].atomic_number == 1
            and s == 0
            and not np.any(n)
            and structure.atoms[j].atomic_number != 1
        }
        acceptors = np.array(
            [k for k, a in enumerate(structure.atoms) if a.element.upper() in HBOND_ACCEPTORS],
            dtype=int,
        )
        limit = covalent_radii([structure.atoms[k] for k in acceptors]) + reach
        found = []  # a numpy screen of the contacts, before any gradient is taken
        for h in donors:
            for s, (r, t) in enumerate(
                zip(structure.operations.rot.astype(float), structure.operations.trans, strict=True)
            ):
                image = frac[acceptors] @ r.T + t
                n = -np.round(image - frac[h])
                d = np.linalg.norm((image + n - frac[h]) @ cell, axis=1)
                for m in np.flatnonzero((d > 1.2) & (d < limit)):
                    k = int(acceptors[m])
                    if not (s == 0 and not n[m].any() and k == donors[h]):
                        found.append((h, donors[h], k, s, n[m].astype(int)))
        self.contacts = _Contacts(
            _column(found, 0),
            _column(found, 1),
            _column(found, 2),
            _column(found, 3),
            _column(found, 4).reshape(-1, 3),
        )
        bonds, angles, contacts = self.bonds, self.angles, self.contacts
        self.legs: list[tuple[np.ndarray, np.ndarray | None, np.ndarray | None]] = [
            (bonds.i, None, None),
            (bonds.j, bonds.op, bonds.shift),
            (angles.centre, None, None),
            (angles.a, angles.op_a, angles.shift_a),
            (angles.b, angles.op_b, angles.shift_b),
            (contacts.hydrogen, None, None),
            (contacts.donor, None, None),
            (contacts.acceptor, contacts.op, contacts.shift),
        ]

    def image(
        self,
        frac: torch.Tensor,
        atom: np.ndarray,
        op: np.ndarray,
        shift: np.ndarray,
    ) -> torch.Tensor:
        """Cartesian positions of the images ``R_s x_atom + t_s + shift``.

        Args:
            frac: Fractional coordinates of the atoms, ``(n, 3)``.
            atom: Atom of every image, ``(g,)``.
            op: Symmetry operation of every image, ``(g,)``.
            shift: Lattice translation of every image, ``(g, 3)``.

        Returns:
            The positions, ``(g, 3)``.
        """
        s = torch.as_tensor(op)
        moved = torch.einsum("gab,gb->ga", self.rot[s], frac[torch.as_tensor(atom)]) + self.trans[s]
        return (moved + torch.as_tensor(shift, dtype=frac.dtype)) @ self.cell

    def positions(self, x: torch.Tensor) -> list[torch.Tensor]:
        """The Cartesian positions of the eight legs of the measurements, each ``(g, 3)``.

        Args:
            x: Cartesian positions of the atoms, ``(n, 3)``.

        Returns:
            The two atoms of every bond, the centre and two arms of every angle, and the
            hydrogen, donor and acceptor image of every contact.
        """
        frac = x @ torch.linalg.inv(self.cell)
        return [
            x[torch.as_tensor(atom)]
            if op is None or shift is None
            else self.image(frac, atom, op, shift)
            for atom, op, shift in self.legs
        ]

    @staticmethod
    def measure(legs: list[torch.Tensor]) -> list[torch.Tensor]:
        """The distances and angles of the table, from the positions of the legs.

        Args:
            legs: The positions of :meth:`positions`.

        Returns:
            The bond lengths, the angles, and for every contact D-H, H...A, D...A and D-H...A.
        """
        i, j, centre, a, b, h, d, k = legs
        return [
            torch.linalg.norm(j - i, dim=-1),
            _angle(a - centre, b - centre),
            torch.linalg.norm(h - d, dim=-1),
            torch.linalg.norm(k - h, dim=-1),
            torch.linalg.norm(k - d, dim=-1),
            _angle(d - h, k - h),
        ]

    def deviations(self, x: torch.Tensor, covariance: torch.Tensor) -> list[torch.Tensor]:
        """The standard uncertainty of every measurement, ordered as :meth:`measure`.

        Every measurement depends on the legs of its own row only, so one backward pass gives the
        gradient with respect to the positions of the legs, and the variance is the quadratic
        form of the covariance blocks of the atoms of those legs.

        Args:
            x: Cartesian positions of the atoms, ``(n, 3)``.
            covariance: Covariance of the Cartesian coordinates of the atoms, ``(3 n, 3 n)``.

        Returns:
            One tensor per measurement, on the device of ``covariance``.
        """
        legs = [p.detach().requires_grad_() for p in self.positions(x)]
        inverse = torch.linalg.inv(self.cell)
        axes = torch.arange(3, device=covariance.device)
        errors = []
        for value, used in zip(self.measure(legs), _USES, strict=True):
            grads = torch.autograd.grad(value.sum(), [legs[u] for u in used], retain_graph=True)
            gradient, atom = [], []
            for u, g in zip(used, grads, strict=True):
                at, op, _ = self.legs[u]
                if op is not None:
                    turn = inverse @ self.rot[torch.as_tensor(op)].transpose(1, 2) @ self.cell
                    g = torch.einsum("gij,gj->gi", turn, g)
                gradient.append(g.to(covariance))
                atom.append(torch.as_tensor(at, device=covariance.device))
            variance = torch.zeros_like(gradient[0][:, 0])
            for p, (gp, ap) in enumerate(zip(gradient, atom, strict=True)):
                for gq, aq in zip(gradient[p:], atom[p:], strict=True):
                    block = covariance[
                        (3 * ap)[:, None, None] + axes[None, :, None],
                        (3 * aq)[:, None, None] + axes[None, None, :],
                    ]
                    term = torch.einsum("gi,gij,gj->g", gp, block, gq)
                    variance = variance + (term if gq is gp else 2 * term)
            errors.append(variance.clamp(min=0).sqrt())
        return errors


_USES = ((0, 1), (2, 3, 4), (5, 6), (5, 7), (6, 7), (5, 6, 7))


def _angle(u: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    """The angle between the vectors of each row of ``u`` and ``v``, degrees."""
    cosine = (u * v).sum(-1) / (torch.linalg.norm(u, dim=-1) * torch.linalg.norm(v, dim=-1))
    return torch.rad2deg(torch.arccos(cosine.clamp(-1, 1)))


def geometry_table(
    model: RefinedModel,
    position_covariance: torch.Tensor | None = None,
    hbond_reach: float = 2.0,
    hbond_angle: float = 110.0,
) -> dict[str, list[dict]]:
    """Bond lengths, angles and hydrogen bonds of a refined model.

    Bond lengths and angles carry standard uncertainties when the covariance of the positions is
    given (none on quantities involving riding atoms or the hydrogens of a rigid group, nor on
    those within one rigid group, as SHELXL): the covariance propagated through the gradient of
    every value with respect to the positions of its own atoms. The cell is taken as exact, so
    unlike SHELXL's these leave out the standard uncertainties of the cell. Hydrogen bonds
    D-H...A are listed as SHELXL's HTAB does (any donor; A in ``HBOND_ACCEPTORS``; H...A below
    the covalent radius of A plus ``hbond_reach`` Å and D-H...A above ``hbond_angle`` degrees,
    over the symmetry images).

    Args:
        model: The refined model.
        position_covariance: Covariance of the Cartesian coordinates of the atoms, ``(3 n, 3 n)``
            (:meth:`~formfactory.refine.engine.refinement.uncertainties.Uncertainties.position_covariance`);
            no uncertainties when omitted.
        hbond_reach: Largest H...A distance beyond the covalent radius of A, Å.
        hbond_angle: Smallest D-H...A angle, degrees.

    Returns:
        ``{"bonds", "angles", "hbonds"}``, each a list of dicts.
    """
    structure = model.structure
    pairs = _Pairs(model, hbond_reach)
    x0 = torch.as_tensor(model.frac @ np.array(structure.cell.matrix))
    values = torch.cat(pairs.measure(pairs.positions(x0))).numpy()
    bonds, angles, contacts = pairs.bonds, pairs.angles, pairs.contacts
    sizes = [len(bonds.i), len(angles.centre), *[len(contacts.hydrogen)] * 4]
    edges = np.cumsum([0, *sizes])
    bond, angle, dh, ha, da, theta = (values[a:b] for a, b in zip(edges, edges[1:], strict=False))
    kept = theta >= hbond_angle

    errors = np.full(len(values), np.nan)
    if position_covariance is not None:
        errors = torch.cat(pairs.deviations(x0, position_covariance)).cpu().numpy()
    riding = np.zeros(len(structure.atoms), dtype=bool)
    riding[list(model.riding)] = True
    rigid = np.array([-1 if a.group is None else a.group for a in structure.atoms])
    riding |= (rigid >= 0) & (rigid != np.arange(len(rigid))) & (structure.numbers == 1)
    hh, hd, hk = contacts.hydrogen, contacts.donor, contacts.acceptor
    atoms = [
        (bonds.i, bonds.j),
        (angles.a, angles.centre, angles.b),
        (hd, hh),
        (hh, hk),
        (hd, hk),
        (hd, hh, hk),
    ]
    su: list[list[float | None]] = []
    for k, group in enumerate(atoms):
        ids = rigid[np.stack(group)]
        free = ~riding[np.stack(group)].any(axis=0) & ~((ids >= 0) & (ids == ids[0])).all(axis=0)
        su.append(
            [
                float(e) if f and e == e else None
                for e, f in zip(errors[edges[k] : edges[k + 1]], free, strict=True)
            ]
        )

    labels = table_labels(structure)
    out_bonds = [
        {
            "atom1": labels[i],
            "atom2": labels[j],
            "symm": _symmetry_code(s, n),
            "d": float(d),
            "su": e,
        }
        for i, j, s, n, d, e in zip(
            bonds.i, bonds.j, bonds.op, bonds.shift, bond, su[0], strict=True
        )
    ]
    out_angles = [
        {
            "atom1": labels[a],
            "atom2": labels[c],
            "atom3": labels[b],
            "symm1": _symmetry_code(sa, na),
            "symm3": _symmetry_code(sb, nb),
            "angle": float(g),
            "su": e,
        }
        for c, a, sa, na, b, sb, nb, g, e in zip(
            angles.centre,
            angles.a,
            angles.op_a,
            angles.shift_a,
            angles.b,
            angles.op_b,
            angles.shift_b,
            angle,
            su[1],
            strict=True,
        )
    ]
    out_hbonds = [
        {
            "donor": labels[d],
            "hydrogen": labels[h],
            "acceptor": labels[k],
            "symm": _symmetry_code(s, n),
            "d_DH": float(v1),
            "d_HA": float(v2),
            "d_DA": float(v3),
            "angle_DHA": float(g),
            "su_DA": e3,
            "su_DH": e1,
            "su_HA": e2,
            "su_angle": eg,
        }
        for d, h, k, s, n, v1, v2, v3, g, e1, e2, e3, eg in zip(
            hd[kept],
            hh[kept],
            hk[kept],
            contacts.op[kept],
            contacts.shift[kept],
            dh[kept],
            ha[kept],
            da[kept],
            theta[kept],
            *(np.array(e, dtype=object)[kept] for e in su[2:]),
            strict=True,
        )
    ]
    return {"bonds": out_bonds, "angles": out_angles, "hbonds": out_hbonds}


def bond_list(
    structure: Structure,
    frac: np.ndarray | None = None,
    *,
    unique: bool = True,
) -> list[tuple[int, int, int, np.ndarray, float]]:
    """List bonds of the asymmetric unit over every symmetry image and lattice translation.

    Follows SHELXL's CONN default: ``d < r_i + r_j + BOND_TOLERANCE`` (covalent radii, Å), never
    between different PARTs other than 0. The first atom is from the asymmetric unit, the second is
    the image ``R_s frac_j + t_s + n``.

    Args:
        structure: Model to read atoms, cell and symmetry operations from.
        frac: Fractional coordinates to use instead of ``structure.atoms``' own, same order.
        unique: List each bond once; when ``False``, list every neighbour of every atom.

    Returns:
        List of ``(i, j, s, n, d)``, ``s`` the index of the symmetry operation and ``n`` the
        lattice translation (3,).
    """
    pairs = neighbour_pairs(
        structure,
        BOND_TOLERANCE,
        frac=frac,
        radii=COVALENT_RADII,
        symmetry=True,
        wrap=True,
        max_images=1,
        min_distance=0.1,
        self_images=True,
    )
    frac = structure.frac if frac is None else np.asarray(frac, dtype=float)
    cell_index = np.floor(frac)
    rot = structure.operations.rot[pairs.symmetry]
    # the translation of the image of the unwrapped atom j that lies next to the unwrapped atom i
    rotated = np.einsum("mab,mb->ma", rot, frac[pairs.j] - cell_index[pairs.j])
    shifts = np.rint(
        pairs.shift
        - np.floor(rotated + structure.operations.trans[pairs.symmetry])
        + cell_index[pairs.i]
        - np.einsum("mab,mb->ma", rot, cell_index[pairs.j])
    )
    out, seen = [], set()
    for i, j, s, n, d in zip(
        pairs.i.tolist(),
        pairs.j.tolist(),
        pairs.symmetry.tolist(),
        shifts.astype(int),
        pairs.distance.tolist(),
        strict=True,
    ):
        if unique:
            # every bond once: from the lower-index atom (its reverse, seen from the
            # higher one, is an image of it); a bond to an image of the atom itself
            # appears for s and s^-1, told apart by its length
            if i > j:
                continue
            if i == j:
                key = (i, round(d, 4))
                if key in seen:
                    continue
                seen.add(key)
        out.append((i, j, s, n, d))
    return sorted(out, key=lambda b: (b[0], b[4]))
