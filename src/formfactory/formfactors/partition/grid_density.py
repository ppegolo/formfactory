"""The density of the Hirshfeld partition on its integration grid.

``ρ(r)`` of a predicted RI density is evaluated at the quadrature points of the atomic grids from
only the auxiliary shells that reach each spatial cell (``grid_integrand``). The CPU evaluation
uses the compiled kernels (:mod:`formfactory.core.native`) when they are built,
falling back to the torch implementation otherwise; CUDA always uses torch.
"""

from __future__ import annotations

from collections.abc import Iterator

import numpy as np
import torch
from scipy.spatial import cKDTree

from formfactory.core import native
from formfactory.model.basis import AuxBasis, cartesian_powers
from formfactory.model.density import RIDensity
from formfactory.structure.constants import BOHR


def box_atom_set(
    positions: np.ndarray,
    tree: cKDTree,
    lo: np.ndarray,
    hi: np.ndarray,
    radii: float | np.ndarray,
) -> np.ndarray:
    """Sorted indices of atoms whose reach (a scalar cutoff, or one radius each) touches the box.

    Args:
        positions: Candidate atom positions, Å, shape ``(n, 3)``.
        tree: ``cKDTree`` of ``positions``.
        lo: Lower corner of the box, Å, shape ``(3,)``.
        hi: Upper corner of the box, Å, shape ``(3,)``.
        radii: Reach of every atom, Å, scalar or shape ``(n,)``.

    Returns:
        Sorted indices into ``positions``.
    """
    centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
    radii = np.broadcast_to(np.asarray(radii, dtype=float), (len(positions),))
    reach = float(radii.max()) + float(np.linalg.norm(half))
    candidates = np.asarray(tree.query_ball_point(centre, reach), dtype=int)
    if candidates.size == 0:
        return candidates
    offset = np.maximum(np.abs(positions[candidates] - centre) - half, 0.0)
    return np.sort(candidates[np.linalg.norm(offset, axis=1) <= radii[candidates]])


#: Density below which an auxiliary function is treated as out of reach of a grid point. The
#: reach is set by the most diffuse ``jfit`` functions, so tightening this costs nothing
#: measurable; it is kept strict.
AUX_EPS = 1e-10

#: Lower bound (Å) on ``grid_integrand``'s spatial-cell size: without it a structure whose
#: auxiliary functions are unusually tight would bin into cells too small to amortise the
#: per-cell atom search.
_DENSITY_BIN_FLOOR = 3.0


def _shell_curve(ell: int, exps: np.ndarray, coeffs: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Unscaled bound ``r^l Σ|d_i| exp(-a_i r²)`` on a shell's radial magnitude at ``r`` (Bohr).

    ``exps`` are the primitive exponents in Bohr⁻² and ``coeffs`` the aligned contraction
    coefficients.
    """
    return (r**ell) * (np.abs(coeffs)[None, :] * np.exp(-np.outer(r**2, exps))).sum(axis=1)


def aux_shell_radius(basis: AuxBasis, density_coeffs: np.ndarray, eps: float) -> np.ndarray:
    """Radius (Å) beyond which each shell's contribution drops below ``eps``, one per shell.

    The radial bound is computed once per kind of shell (``AuxBasis.shell_kind``) and scaled
    by each shell's own largest expansion coefficient.

    Args:
        basis: Auxiliary basis.
        density_coeffs: Expansion coefficients on ``basis``, shape ``(basis.nao,)``.
        eps: Density threshold.

    Returns:
        Radius of every shell, shape ``(basis.n_shells,)``, Å.
    """
    r = np.linspace(0.1, 60.0, 600)  # Bohr
    peak = np.maximum.reduceat(np.abs(np.asarray(density_coeffs)), basis.shell_offset)
    first, kind = basis.kind_first, basis.shell_kind
    by_kind = np.argsort(kind, kind="stable")
    cuts = np.searchsorted(kind[by_kind], np.arange(len(first) + 1))
    radius = np.zeros(basis.n_shells)
    for k, shell in enumerate(first):
        curve = _shell_curve(
            int(basis.shell_l[shell]), basis.shell_exps[shell], basis.shell_coeffs[shell], r
        )
        tail = np.maximum.accumulate(curve[::-1])[::-1]  # non-increasing in r
        members = by_kind[cuts[k] : cuts[k + 1]]
        with np.errstate(divide="ignore"):
            threshold = eps / peak[members]
        n_above = len(r) - np.searchsorted(tail[::-1], threshold, side="right")
        radius[members] = np.where(n_above > 0, r[np.maximum(n_above - 1, 0)], 0.0)
    return radius * BOHR


def _is_cuda(device: str) -> bool:
    return torch.device(device).type == "cuda"


def _spatial_bins(points_ang: np.ndarray, size: float) -> list[np.ndarray]:
    """Point indices grouped into cubic cells of side ``size`` Å.

    The atomic grid is atom-ordered, not space-ordered: a slice of it spans one atom's whole
    radial extent, so the set of atoms within reach of any of its points is nearly the whole
    structure and the locality of the auxiliary expansion is lost. Binning by position restores
    it -- a cell of side ``size`` only ever sees the atoms within ``radius + sqrt(3)*size/2`` of
    its centre. Returns one index array per non-empty cell.
    """
    keys = np.floor(np.asarray(points_ang) / size).astype(np.int64)
    keys -= keys.min(axis=0)
    dims = keys.max(axis=0) + 1
    packed = np.ravel_multi_index(tuple(keys.T), tuple(dims))
    order = np.argsort(packed, kind="stable")
    cuts = np.flatnonzero(np.diff(packed[order]) != 0) + 1
    return np.split(order, cuts)


class LocalDensity:
    """``ρ(r)`` evaluated from only the auxiliary shells that reach each spatial cell.

    Each shell is held as its contracted radial function times one Cartesian polynomial,
    ``ρ_s(r) = R_s(|d|) Σ_ijk a_ijk x^i y^j z^k`` with ``d = r - R_A``.

    Args:
        basis: Auxiliary basis.
        positions_ang: Atom positions, Å, shape ``(n_atoms, 3)``.
        coeffs: Expansion coefficients on ``basis``, shape ``(basis.nao,)``.
        device: Torch device.
        eps: Density below which a shell is out of reach.
        block: Target point x shell x primitive budget per evaluation chunk.
    """

    def __init__(
        self,
        basis: AuxBasis,
        positions_ang: np.ndarray,
        coeffs: np.ndarray,
        device: str,
        eps: float = AUX_EPS,
        block: int = 1 << 25,
    ) -> None:
        positions_ang = np.asarray(positions_ang, dtype=float)
        coeffs = np.asarray(coeffs, dtype=float)
        self.block = block
        self.positions = positions_ang
        self.tree = cKDTree(positions_ang)
        self.shell_radius = aux_shell_radius(basis, coeffs, eps)
        atom_of = np.asarray(basis.shell_atom)
        self.radius = np.zeros(len(positions_ang))
        np.maximum.at(self.radius, atom_of, self.shell_radius)
        self.order = np.argsort(atom_of, kind="stable")
        self.starts = np.searchsorted(atom_of[self.order], np.arange(len(positions_ang) + 1))
        self.ang = np.asarray(basis.shell_l)
        self.shell_pos = positions_ang[atom_of]  # Å

        lmax = int(self.ang.max())
        n_shells = basis.n_shells
        first, kind = basis.kind_first, basis.shell_kind
        nprim = np.array([len(basis.shell_exps[s]) for s in first])[kind]
        exps = np.zeros((n_shells, nprim.max()))
        ctr = np.zeros_like(exps)
        poly = np.zeros((n_shells, (lmax + 1) * (lmax + 2) // 2))
        by_kind = np.argsort(kind, kind="stable")
        cuts = np.searchsorted(kind[by_kind], np.arange(len(first) + 1))
        for k, s in enumerate(first):
            ell, n = int(self.ang[s]), nprim[s]
            members = by_kind[cuts[k] : cuts[k + 1]]
            exps[members, :n] = basis.shell_exps[s]
            ctr[members, :n] = basis.shell_coeffs[s]
            c2s = basis.cart2sph(ell)
            columns = np.asarray(basis.shell_offset)[members][:, None] + np.arange(2 * ell + 1)
            poly[members, : c2s.shape[0]] = coeffs[columns] @ c2s.T

        dev = torch.device(device)
        self.device = dev
        positions_bohr = positions_ang / BOHR
        centres_bohr = positions_bohr[atom_of]
        self.centres = torch.as_tensor(centres_bohr, dtype=torch.float64, device=dev)
        self.exps = torch.as_tensor(exps, dtype=torch.float64, device=dev)
        self.ctr = torch.as_tensor(ctr, dtype=torch.float64, device=dev)
        self.poly = torch.as_tensor(poly, dtype=torch.float64, device=dev)
        self.n_prim = {int(ell): int(nprim[self.ang == ell].max()) for ell in np.unique(self.ang)}
        if dev.type == "cpu" and native.kernels is not None:
            self.centres_np = np.ascontiguousarray(centres_bohr)
            self.ell_np = np.ascontiguousarray(self.ang.astype(np.int64))
            self.exps_np = np.ascontiguousarray(exps)
            self.ctr_np = np.ascontiguousarray(ctr)
            self.poly_np = np.ascontiguousarray(poly)

    def __call__(
        self,
        pts_ang: np.ndarray,
        lo: np.ndarray,
        hi: np.ndarray,
        pts_dev: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Local density at ``pts_ang`` within one spatial cell (``lo``/``hi`` its box).

        Args:
            pts_ang: Points in the cell, Å, shape ``(n, 3)``.
            lo: Lower corner of the cell's box, Å, shape ``(3,)``.
            hi: Upper corner of the cell's box, Å, shape ``(3,)``.
            pts_dev: ``pts_ang`` already on this instance's device (Å); skips the host-to-device
                copy.

        Returns:
            The density at every point, shape ``(n,)``, a float64 tensor on this instance's
            device, so that ``grid_integrand`` can accumulate there.
        """
        shells = self.shells(lo, hi)
        if shells.size == 0:
            return torch.zeros(len(pts_ang), dtype=torch.float64, device=self.device)
        if self.device.type == "cpu" and native.kernels is not None:
            pts_bohr = np.ascontiguousarray(np.asarray(pts_ang, dtype=float) / BOHR)
            return torch.from_numpy(
                native.kernels.local_density(
                    pts_bohr,
                    self.centres_np[shells],
                    self.ell_np[shells],
                    self.exps_np[shells],
                    self.ctr_np[shells],
                    self.poly_np[shells],
                )
            )
        pts = (
            pts_dev / BOHR
            if pts_dev is not None
            else torch.as_tensor(
                np.asarray(pts_ang) / BOHR, dtype=torch.float64, device=self.device
            )
        )
        rho = torch.zeros(len(pts), dtype=torch.float64, device=self.device)
        # a GPU evaluates the terms in float32 from the float64 offsets on, and sums them in float64
        real = torch.float32 if self.device.type == "cuda" else torch.float64
        for ell in np.unique(self.ang[shells]):
            chosen = shells[self.ang[shells] == ell]
            sel = torch.as_tensor(chosen)
            if self.device.type == "cuda":  # a copy from pageable memory would wait for the stream
                sel = sel.pin_memory().to(self.device, non_blocking=True)
            n_prim, powers = self.n_prim[int(ell)], cartesian_powers(int(ell))
            centres, exps = self.centres[sel], self.exps[sel, :n_prim].to(real)
            ctr, poly = self.ctr[sel, :n_prim].to(real), self.poly[sel].to(real)
            step = max(1, self.block // (len(chosen) * max(n_prim, len(powers), 3)))
            for p0 in range(0, len(pts), step):
                d = (pts[p0 : p0 + step, None, :] - centres[None]).to(real)
                r2 = (d * d).sum(-1)
                radial = (ctr * torch.exp(-exps * r2[..., None])).sum(-1)
                if ell == 0:
                    rho[p0 : p0 + step] += (radial * poly[:, 0]).sum(-1, dtype=torch.float64)
                    continue
                xyz = []
                for axis in range(3):
                    component = d[..., axis].contiguous()
                    xyz.append([component] + [component**n for n in range(2, ell + 1)])
                angular = torch.zeros_like(radial)
                for c, exponents in enumerate(powers):
                    term = poly[:, c]
                    for axis, n in enumerate(exponents):
                        if n:
                            term = term * xyz[axis][n - 1]  # d_axis ** n
                    angular = angular + term
                rho[p0 : p0 + step] += (radial * angular).sum(-1, dtype=torch.float64)
        return rho

    def bins(self, points_ang: np.ndarray, scale: float = 1.0) -> list[np.ndarray]:
        """Point indices grouped into cubic cells, by default as wide as the median atom's reach.

        The side of a cell is ``scale`` times the median reach of the atoms or
        :data:`_DENSITY_BIN_FLOOR`, whichever is larger.

        Args:
            points_ang: Points, Å, shape ``(n, 3)``, at least one.
            scale: Factor on the side of a cell.

        Returns:
            One index array per non-empty cell.
        """
        return _spatial_bins(
            points_ang, scale * max(_DENSITY_BIN_FLOOR, float(np.median(self.radius)))
        )

    def terms(
        self,
        pts: torch.Tensor,
        shells: np.ndarray,
        centres: torch.Tensor,
        poly: torch.Tensor,
        real: torch.dtype = torch.float64,
    ) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The terms of the density point by shell, with their gradients.

        A shell contributes ``ρ_s(d) = R_s(|d|) Σ_c a_c m_c(d)`` at offset ``d`` from its
        centre, ``m_c`` the Cartesian monomials, so ``ρ`` is linear in the polynomial
        coefficients ``a`` and moves with ``d``.

        Args:
            pts: Points, Bohr, a float64 tensor of shape ``(n, 3)``.
            shells: Shell indices.
            centres: Centre of each of ``shells``, Bohr, ``(len(shells), 3)``.
            poly: Cartesian polynomial coefficients of each of ``shells``, ``(len(shells),
                n_cart)``.
            real: Precision of the terms, from the float64 offsets on.

        Yields:
            ``(rows, at, basis, gradient)`` per block of points and angular momentum: the
            points, the places in ``shells`` of the shells (a tensor), ``R_s m_c`` of shape
            ``(n_rows, n_at, n_cart of the angular momentum)`` and ``∂ρ_s/∂d`` of shape
            ``(n_rows, n_at, 3)``, Bohr⁻¹.
        """
        for ell in np.unique(self.ang[shells]):
            place = np.flatnonzero(self.ang[shells] == ell)
            sel, at = torch.as_tensor(shells[place]), torch.as_tensor(place)
            if self.device.type == "cuda":  # a copy from pageable memory would wait for the stream
                sel = sel.pin_memory().to(self.device, non_blocking=True)
                at = at.pin_memory().to(self.device, non_blocking=True)
            n_prim, powers = self.n_prim[int(ell)], cartesian_powers(int(ell))
            exponent = torch.as_tensor(powers, device=self.device)
            centre, exps = centres[at], self.exps[sel, :n_prim].to(real)
            ctr, coef = self.ctr[sel, :n_prim].to(real), poly[at][:, : len(powers)].to(real)
            # elements per (point, shell) of the temporaries of one block below
            step = max(1, self.block // (len(place) * (6 * len(powers) + n_prim + 3 * ell + 9)))
            for p0 in range(0, len(pts), step):
                rows = slice(p0, min(p0 + step, len(pts)))
                d = (pts[rows, None, :] - centre[None]).to(real)
                r2 = (d * d).sum(-1)
                gauss = ctr * torch.exp(-exps * r2[..., None])
                radial = gauss.sum(-1)
                slope = -2.0 * (exps * gauss).sum(-1)  # ∇R = slope d
                # d_axis ** n for n = 0..ell, and each monomial's factor along each axis
                pw = d[..., None] ** torch.arange(int(ell) + 1, device=d.device, dtype=real)
                factor = [pw[..., axis, :][..., exponent[:, axis]] for axis in range(3)]
                mono = factor[0] * factor[1] * factor[2]
                angular = (mono * coef).sum(-1)
                d_angular = []
                for axis in range(3):
                    lower = pw[..., axis, :][..., (exponent[:, axis] - 1).clamp(min=0)]
                    rest = factor[(axis + 1) % 3] * factor[(axis + 2) % 3]
                    d_angular.append((exponent[:, axis] * lower * rest * coef).sum(-1))
                gradient = (slope * angular)[..., None] * d + radial[..., None] * torch.stack(
                    d_angular, -1
                )
                yield rows, at, radial[..., None] * mono, gradient

    def shells(self, lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
        """The shells whose reach touches a spatial cell.

        Args:
            lo: Lower corner of the cell's box, Å, shape ``(3,)``.
            hi: Upper corner of the cell's box, Å, shape ``(3,)``.

        Returns:
            Shell indices, possibly none.
        """
        atoms = box_atom_set(self.positions, self.tree, lo, hi, self.radius)
        if atoms.size == 0:
            return atoms
        counts = self.starts[atoms + 1] - self.starts[atoms]
        shells = self.order[
            np.repeat(self.starts[atoms], counts)
            + np.arange(counts.sum())
            - np.repeat(np.cumsum(counts) - counts, counts)
        ]
        centre, half = 0.5 * (lo + hi), 0.5 * (hi - lo)
        offset = np.maximum(np.abs(self.shell_pos[shells] - centre) - half, 0.0)
        return shells[np.linalg.norm(offset, axis=1) <= self.shell_radius[shells]]


def grid_integrand(
    density: RIDensity,
    points_ang: np.ndarray,
    weights: np.ndarray,
    device: str | None = None,
) -> np.ndarray:
    """``ρ(r_G) w_quad(G)`` on the whole quadrature grid, evaluated cell by cell.

    The grid is binned into cubic cells (:meth:`LocalDensity.bins`), sized to the median
    auxiliary reach, and ``LocalDensity`` is evaluated once per cell against only the shells whose
    reach touches it. On a CUDA ``device`` every cell's result is scattered into one
    device-resident accumulator, since the per-cell host<->device round trip of thousands of cells
    would dominate the table build.

    Args:
        density: The density ``ρ`` is evaluated from.
        points_ang: Quadrature points, Å, shape ``(n, 3)``.
        weights: Quadrature weights, shape ``(n,)``.
        device: Torch device for the evaluation; ``None`` for CPU.

    Returns:
        The weighted integrand, shape ``(n,)``.
    """
    points_ang = np.asarray(points_ang, dtype=float)
    evaluate = LocalDensity(density.basis, density.positions, density.coeffs, device or "cpu")
    if device is not None and _is_cuda(device):
        dev = evaluate.device
        bins = evaluate.bins(points_ang)
        rho_t = torch.zeros(len(points_ang), dtype=torch.float64, device=dev)
        if bins:
            points_t = torch.as_tensor(points_ang, dtype=torch.float64, device=dev)
            offsets = np.cumsum([0, *(len(b) for b in bins)])
            flat_idx = torch.as_tensor(np.concatenate(bins), device=dev)
            for i, index in enumerate(bins):
                pts = points_ang[index]
                sl = flat_idx[offsets[i] : offsets[i + 1]]
                rho_t[sl] = evaluate(pts, pts.min(axis=0), pts.max(axis=0), pts_dev=points_t[sl])
        rho = rho_t.cpu().numpy()
    else:
        rho = np.empty(len(points_ang))
        for index in evaluate.bins(points_ang):
            pts = points_ang[index]
            rho[index] = evaluate(pts, pts.min(axis=0), pts.max(axis=0)).numpy()
    return rho * weights
