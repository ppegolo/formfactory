"""Hirshfeld atomic form factors of a predicted RI density.

The stockholder partition is integrated on one single-centre radial x Lebedev grid per target
atom and projected onto spherical harmonics shell by shell, so a reflection list is evaluated
from the tabulated multipole moments of :class:`HirshfeldExpansion`, not by summing the grid.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache, lru_cache
from typing import Literal, overload

import numpy as np
import torch
from scipy.spatial import cKDTree
from scipy.special import spherical_jn

from formfactory.core import native
from formfactory.core.device import Comm
from formfactory.core.errors import InputError
from formfactory.formfactors.partition.atoms import free_atom_radial_table, free_atom_table_stack
from formfactory.formfactors.partition.grid import atomic_grid
from formfactory.formfactors.partition.grid_density import (
    AUX_EPS,
    aux_shell_radius,
    grid_integrand,
)
from formfactory.formfactors.partition.harmonics import real_harmonics
from formfactory.model.density import RIDensity
from formfactory.structure.constants import BOHR

#: Granularity of the radial nodes a cached :class:`_ShellExpansion` holds.
_NODE_BLOCK = 100
#: First nodes of the radial table one device copy of :meth:`HirshfeldExpansion.evaluator` covers.
_WINDOW_NODES = 64
#: Free-atom density (electrons / Bohr^3) where an atom's reach ends, for :func:`periodic_images`.
_FREE_DENSITY_MIN = 1e-8


def grid_device(device: str | None) -> str:
    """The torch device for the Hirshfeld grid Fourier sum of a density model on ``device``.

    Args:
        device: The device the density model runs on; ``None`` for the CPU.

    Returns:
        ``device``, or ``"cpu"`` for ``None`` or when no GPU is available.
    """
    return device if device is not None and torch.cuda.is_available() else "cpu"


@cache
def _free_atom_torch_table(
    elements: tuple[int, ...],
    device: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    """``(radii, table)`` of the free-atom radial densities of ``elements``, stacked, on a device.

    Every element shares one radial grid, so a ``(points, atoms)`` block interpolates in one gather.
    """
    radii, table = free_atom_table_stack(elements)
    dev = torch.device(device)
    return (
        torch.as_tensor(radii, dtype=torch.float64, device=dev),
        torch.as_tensor(table, dtype=torch.float64, device=dev),
    )


def _free_atom_interpolation(
    elements: tuple[int, ...],
    device: str,
) -> Callable[[torch.Tensor, torch.Tensor | int], tuple[torch.Tensor, torch.Tensor]]:
    """Linear interpolation of the free-atom densities of ``elements``, as torch tensors.

    The returned function takes float64 or float32 distances (Bohr) and the row of each one's
    element (its place in ``elements``, or ``len(elements)`` for zero density) and returns the
    densities, zero beyond the table, and their derivatives by the distance, in the precision of
    the distances.
    """
    radii, table = _free_atom_torch_table(elements, device)
    # linear interpolation: node k of a row is (rho, slope, r) on [r_k, r_k+1], and node n_r - 1
    # (past the table's end) is zero
    n_r = len(radii)
    slope = (table[:, 1:] - table[:, :-1]) / (radii[1:] - radii[:-1])
    nodes = torch.stack((table[:, :-1], slope, radii[:-1].expand_as(slope)), -1)
    nodes = torch.cat((nodes, torch.zeros_like(nodes[:, :1])), 1)
    nodes = torch.cat((nodes, torch.zeros_like(nodes[:1])), 0).reshape(-1, 3)
    upper = radii[1:].contiguous()
    by_precision = {
        real: (nodes.to(real), upper.to(real)) for real in (torch.float64, torch.float32)
    }

    def interpolate(
        distance: torch.Tensor,
        row: torch.Tensor | int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        nodes, upper = by_precision[distance.dtype]
        rho, s, r = nodes[row * n_r + torch.searchsorted(upper, distance.contiguous())].unbind(-1)
        return rho + s * (distance - r), s

    return interpolate


class _ShellExpansion:
    """One element's single-centre grid as radial shells, for a multipole Fourier sum.

    A radial x Lebedev grid is a set of spheres. On sphere ``k`` the atom's share of the
    density has multipole moments ``M_klm = sum_j g_j S_lm(r_hat_j)`` (``g`` the integrand with
    its quadrature weight, ``S_lm`` the real harmonics), and the plane-wave expansion ``e^{i q.r}
    = 4 pi sum_lm i^l j_l(q r) S_lm(r_hat) S_lm(q_hat)`` turns the Fourier sum into ``f(q) =
    sum_lm i^l S_lm(q_hat) F_lm(|q|)``, ``F_lm(q) = 4 pi sum_k j_l(q r_k) M_klm``. ``F`` is real
    and depends on ``|q|`` alone, so it is tabulated once on a 1-D grid and each reflection
    costs ``(lmax+1)^2`` terms instead of a sum over the whole grid.

    Args:
        offsets_ang: Grid-point offsets from the nucleus, Å, shape ``(n, 3)``.
        lmax: Spherical-harmonic truncation order.
        q_grid: ``|q|`` nodes the moments are tabulated on, Å⁻¹.
    """

    def __init__(self, offsets_ang: np.ndarray, lmax: int, q_grid: np.ndarray) -> None:
        r = np.linalg.norm(offsets_ang, axis=1)
        radii, shell = np.unique(np.round(r, 9), return_inverse=True)
        self.order = np.argsort(shell, kind="stable")
        self.starts = np.flatnonzero(np.r_[True, np.diff(shell[self.order]) != 0])
        # (n_pts, n_lm), with the 4 pi of F
        self.harmonics = 4.0 * np.pi * real_harmonics(lmax, offsets_ang[self.order]).numpy()
        ell = np.concatenate([np.full(2 * k + 1, k) for k in range(lmax + 1)])
        bessel = spherical_jn(
            np.arange(lmax + 1)[None, None, :],
            q_grid[:, None, None] * radii[None, :, None],
        )  # (n_q, n_shells, lmax+1)
        self.bessel = np.ascontiguousarray(bessel[:, :, ell].transpose(2, 0, 1))

    def moments(self, integrand: np.ndarray) -> np.ndarray:
        """``4 pi M_klm``, from its whole-grid integrand.

        Args:
            integrand: The weighted integrand on the whole grid, shape ``(n_pts,)``.

        Returns:
            The moments, shape ``(n_shells, n_lm)``.
        """
        weighted = integrand[self.order, None] * self.harmonics
        return np.add.reduceat(weighted, self.starts, axis=0)

    def transpose(self, radial: np.ndarray) -> np.ndarray:
        """The transpose of :meth:`moments` followed by the Bessel sum of ``F_lm``.

        Args:
            radial: A linear form on one atom's ``F_lm`` at the first nodes, shape
                ``(n_nodes, n_lm)``.

        Returns:
            The same form on the whole-grid integrand, shape ``(n_pts,)``.
        """
        moments = np.einsum("lik,il->kl", self.bessel[:, : len(radial)], radial)
        sizes = np.diff(np.append(self.starts, len(self.order)))
        out = np.empty(len(self.order))
        out[self.order] = (self.harmonics * np.repeat(moments, sizes, axis=0)).sum(1)
        return out


@lru_cache(maxsize=16)
def _shell_expansion(
    z: int, grid_level: int, lmax: int, q_step: float, n_nodes: int
) -> _ShellExpansion:
    """The :class:`_ShellExpansion` of an element's atomic grid on ``|q| = (i - 1) q_step``.

    It depends on the element and the grid alone, so every structure and HAR iteration shares one;
    ``n_nodes`` is a multiple of :data:`_NODE_BLOCK`, so a slightly different ``q_max`` reuses it.
    One takes 50-110 MB at ``q_max = 15`` Å⁻¹ (level 2, ``lmax = 12``); the 16 most recent are
    kept, enough for the elements of one structure and at most about 2 GB.
    """
    q_grid = (np.arange(n_nodes) - 1) * q_step
    return _ShellExpansion(atomic_grid(z, grid_level)[0], lmax, q_grid)


def _table_nodes(q_max: float, q_step: float) -> int:
    """Radial nodes of a table that interpolates every ``|q| <= q_max``."""
    return int(np.ceil(float(q_max) / q_step)) + 4


def _cubic_nodes(q_norm: np.ndarray, step: float) -> tuple[np.ndarray, np.ndarray]:
    """Four-point Lagrange interpolation on the grid ``q_i = (i - 1) step`` (Å⁻¹).

    Returns the first node index and the four weights per point; the node below zero keeps
    ``q = 0`` interior.
    """
    t = q_norm / step + 1.0
    first = np.floor(t).astype(int)
    u = (t - first)[:, None]
    weights = np.hstack(
        [
            -u * (u - 1) * (u - 2) / 6,
            (u + 1) * (u - 1) * (u - 2) / 2,
            -(u + 1) * u * (u - 2) / 2,
            (u + 1) * u * (u - 1) / 6,
        ]
    )
    return first - 1, weights


def _batched(device: str) -> bool:
    """Whether the moments are projected in batches on ``device`` (CUDA) or atom by atom (CPU)."""
    return torch.device(device).type == "cuda"


def _free_device_bytes(device: str) -> int | None:
    """Memory a CUDA ``device`` can still allocate (cached blocks included), ``None`` elsewhere."""
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return None
    free, _ = torch.cuda.mem_get_info(torch.device(device))
    return free + torch.cuda.memory_reserved(device) - torch.cuda.memory_allocated(device)


def _hirshfeld_batch(n_pts: int, k_max: int, n_lm: int, device: str) -> int:
    """Atoms per batch of ``HirshfeldQuadrature._moments_batched``; on CUDA, half free memory."""
    # caps on the (point, free atom) and (point, harmonic) elements of a batch, which bound its
    # memory where the free memory is not known
    batch = min(1.5e8 // (n_pts * k_max), 5e7 // (n_pts * n_lm))
    free = _free_device_bytes(device)
    if free is not None:
        f64, c128 = torch.float64.itemsize, torch.complex128.itemsize
        per_atom = n_pts * (9 * k_max * f64 + 2 * n_lm * c128)
        batch = min(batch, 0.5 * free // per_atom)
    return int(max(1, batch))


class HirshfeldExpansion:
    """Hirshfeld atomic form factors of one structure as radial tables, for any ``q``.

    Built by :func:`hirshfeld_expansion`: the grid work is done once, and every atom's
    ``F_lm(|q|)`` is tabulated up to ``q_max``, so a table can be produced block by block for
    any list of reflections. Evaluating ``n`` reflections costs a real ``(2n x 4 n_lm) @ (4 n_lm
    x n_atoms)`` product per ``|q|`` bin, the real and imaginary parts of ``i^l`` side by side,
    the bins of a window of radial nodes in one batched product.

    Args:
        radial: ``F_lm(|q|)`` of all atoms side by side, the real coefficients of the real
            harmonics ``S_lm`` with ``f(q) = sum_lm i^l S_lm(q_hat) F_lm(|q|)``, a float64 tensor
            of shape ``(n_q, n_lm, n_atoms)``, on the device the table was built on until
            :meth:`to_host`.
        q_step: Radial tabulation spacing, Å⁻¹.
    """

    def __init__(self, radial: torch.Tensor, q_step: float) -> None:
        n_q, n_lm, _ = radial.shape
        self.radial = radial
        self.lmax = int(np.sqrt(n_lm)) - 1
        self.q_step = q_step
        self.q_max = (n_q - 3) * q_step  # the four nodes of |q| < q_max exist

    def to_host(self) -> None:
        """Move the radial table to host memory; :meth:`evaluator` copies windows to its device."""
        device = self.radial.device
        self.radial = self.radial.cpu()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    @classmethod
    def from_moments(
        cls,
        moments: list[torch.Tensor | None],
        numbers: np.ndarray,
        expansions: dict[int, _ShellExpansion],
        q_step: float,
        n_nodes: int,
        device: str,
    ) -> HirshfeldExpansion:
        """The expansion of the atoms whose multipole moments were projected.

        Args:
            moments: One atom's multipole moments in ``numbers`` order, real tensors of shape
                ``(n_shells, n_lm)``, or ``None`` for an atom that carried no integrand above
                ``integrand_min``.
            numbers: Atomic number of every tabulated atom.
            expansions: Single-centre grid of every distinct element present.
            q_step: Radial tabulation spacing, Å⁻¹.
            n_nodes: Number of radial nodes to tabulate, at most those of ``expansions``.
            device: Torch device of the table.

        Returns:
            The expansion.
        """
        n_lm = next(iter(expansions.values())).bessel.shape[0]
        # (n_q, n_lm, n_atoms): all atoms side by side, so a bin is one product each
        radial = torch.zeros((n_nodes, n_lm, len(numbers)), dtype=torch.float64, device=device)
        by_element: dict[int, list[tuple[int, torch.Tensor]]] = {}
        for i, m in enumerate(moments):
            if m is not None:
                by_element.setdefault(int(numbers[i]), []).append((i, m))
        for z, atoms in by_element.items():
            cols = [i for i, _ in atoms]
            bessel = torch.as_tensor(expansions[z].bessel[:, :n_nodes], device=device)
            # (n_lm, k, n): the moments of the element's atoms side by side
            stacked = torch.stack([m.to(device) for _, m in atoms], dim=2).transpose(0, 1)
            radial[:, :, cols] = (bessel @ stacked).transpose(0, 1)
        return cls(radial, q_step)

    def gathered(self, dist: Comm) -> HirshfeldExpansion:
        """The expansion of every rank's atoms, from this rank's own.

        Every atom's table is independent of the others, so ranks that built the expansions of
        disjoint, contiguous shares of the atoms (``hirshfeld_expansion(..., atoms=...)``) hold
        the columns of the table of all of them between them.

        Args:
            dist: This rank's place in the group; the ranks' shares are in rank order.

        Returns:
            The expansion with the columns of all ranks, the same on every rank.
        """
        return HirshfeldExpansion(dist.all_gather(self.radial), self.q_step)

    def radial_nodes(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """The first of the four tabulation nodes that interpolate each ``|q|``, and the weights.

        Args:
            q: Scattering vectors, Å⁻¹, shape ``(N, 3)``.

        Returns:
            The index of the first node and the four Lagrange weights of every vector.

        Raises:
            InputError: ``|q|`` exceeds the table's ``q_max``.
        """
        q_norm = np.linalg.norm(q, axis=1)
        if q_norm.size and q_norm.max() >= self.q_max:
            raise InputError(f"|q| {q_norm.max():.3f} beyond the table ({self.q_max:.3f})")
        return _cubic_nodes(q_norm, self.q_step)

    def evaluator(self, device: str, dtype: torch.dtype) -> Callable[[np.ndarray], torch.Tensor]:
        """The evaluation of the table at ``q``, as a complex tensor on ``device``.

        Each evaluation copies the table to ``device`` in windows of :data:`_WINDOW_NODES` first
        nodes, only those the reflections fall on, so the callable holds no device memory between
        calls and a call no more than one window.

        ``|q|`` beyond the table's ``q_max`` raises an ``InputError`` from the returned
        callable.

        Args:
            device: Torch device the form factors are computed and returned on.
            dtype: ``torch.complex128``, or ``torch.complex64`` to round the table once.

        Returns:
            A callable of scattering vectors, Å⁻¹, shape ``(N, 3)``, returning the X-ray form
            factors in electrons, shape ``(N, n_atoms)``.
        """
        _, n_lm, n_atoms = self.radial.shape
        real = torch.float32 if dtype == torch.complex64 else torch.float64
        ell = np.concatenate([np.full(2 * k + 1, k) for k in range(self.lmax + 1)])
        phase = np.stack([(1j**ell).real, (1j**ell).imag])  # (2, n_lm)

        def evaluate(q: np.ndarray) -> torch.Tensor:
            q = np.atleast_2d(np.asarray(q, dtype=float))
            first, weights = self.radial_nodes(q)
            order = np.argsort(first, kind="stable")
            node = first[order]
            # (n, 2, 4 n_lm): the four weights times the real harmonics times the real and
            # imaginary parts of i^l
            y = real_harmonics(self.lmax, torch.as_tensor(q[order], device=device)).to(real)
            y = torch.as_tensor(phase, dtype=real, device=device)[:, None, :] * y
            w = torch.as_tensor(weights[order], dtype=real, device=device)
            lhs = (w[None, :, :, None] * y[:, :, None, :]).reshape(2, len(q), 4 * n_lm)
            lhs = lhs.transpose(0, 1)
            out_sorted = torch.empty((len(q), n_atoms), dtype=dtype, device=device)
            lo = 0
            while lo < len(q):
                start = int(node[lo])
                hi = int(np.searchsorted(node, start + _WINDOW_NODES))
                # each reflection's bin (its first node in the window) and place in the bin
                bin_ = node[lo:hi] - start
                slot = np.arange(lo, hi) - np.searchsorted(node, node[lo:hi])
                n_bins, depth = int(bin_[-1]) + 1, int(slot.max()) + 1
                at = (torch.as_tensor(bin_, device=device), torch.as_tensor(slot, device=device))
                window = (
                    self.radial[start : start + n_bins + 3]
                    .to(device=device, dtype=real)
                    .contiguous()
                )
                # (bins, 4 n_lm, n_atoms): the four nodes of every bin, overlapping views
                rhs = window.as_strided((n_bins, 4 * n_lm, n_atoms), (n_lm * n_atoms, n_atoms, 1))
                padded = lhs.new_zeros((n_bins, depth, 2, 4 * n_lm))
                padded[at] = lhs[lo:hi]
                parts = torch.bmm(padded.reshape(n_bins, 2 * depth, 4 * n_lm), rhs)
                parts = parts.reshape(n_bins, depth, 2, n_atoms)[at]
                out_sorted[lo:hi] = torch.complex(parts[:, 0], parts[:, 1])
                lo = hi
            out = torch.empty_like(out_sorted)
            out[torch.as_tensor(order, device=device)] = out_sorted
            return out

        return evaluate

    def form_factors(self, q: np.ndarray) -> np.ndarray:
        """X-ray form factors (electrons) at ``q``; ``|q|`` beyond the table's ``q_max`` raises.

        Args:
            q: Scattering vectors, Å⁻¹, shape ``(N, 3)``.

        Returns:
            Form factors, shape ``(N, n_atoms)``.
        """
        return self.evaluator(str(self.radial.device), torch.complex128)(q).cpu().numpy()


def periodic_images(
    density: RIDensity, cell: np.ndarray, cutoff: float, density_min: float
) -> np.ndarray:
    """The copies of the cell along each axis whose atoms reach a grid point of ``density``'s atoms.

    A grid point counts out to the radius where its atom's free density, and with it about the
    atom's share of the density, drops below ``density_min``. The density there takes every shell
    within the shell's own radius (where it falls below ``AUX_EPS``), and the weights every atom
    within ``cutoff``. A copy of the cell farther than the first radius plus the larger of the
    other two along a lattice direction contributes nothing.

    Args:
        density: RI density of the atoms of one cell.
        cell: Lattice vectors as rows, Å.
        cutoff: Radius (Å) of the atoms that enter the stockholder weights.
        density_min: Free-atom density (electrons / Bohr^3) below which an atom's share is dropped.

    Returns:
        The number of copies on either side along each lattice vector, shape ``(3,)``.
    """
    cell = np.asarray(cell, dtype=float)
    shell_radius = aux_shell_radius(density.basis, density.coeffs, AUX_EPS).max()
    tables = [free_atom_radial_table(int(z)) for z in np.unique(density.numbers)]
    atom_radius = max(r[rho >= density_min].max() for r, rho in tables) * BOHR
    reach = atom_radius + max(cutoff, shell_radius)
    # distance between the planes of each lattice-vector pair: volume / area of the face
    widths = abs(np.linalg.det(cell)) / np.linalg.norm(
        np.cross(cell[[1, 2, 0]], cell[[2, 0, 1]]), axis=1
    )
    frac = np.asarray(density.positions) @ np.linalg.inv(cell)
    span = frac.max(axis=0) - frac.min(axis=0)
    return np.ceil(reach / widths + span).astype(int) - 1


class HirshfeldQuadrature:
    """The Hirshfeld partition of a density on one single-centre atomic grid per target atom.

    Atom ``A``'s integrand ``g_j = w_j rho(r_j) w_A(r_j)`` is taken at the points ``r_j = R_A +
    u_j`` of its radial x Lebedev grid where ``w_j rho(r_j)`` exceeds ``integrand_min`` (its kept
    points; ``w_j`` the quadrature weight). The stockholder weight ``w_A = rho^0_A / sum_B
    rho^0_B`` sums the free-atom densities of the promolecule atoms :meth:`neighbours` gives for
    the kept points, on every device. :meth:`expansion` projects ``g`` onto the radial table of
    :class:`HirshfeldExpansion`, which is linear in ``g`` (:meth:`project`).

    Args:
        density: Predicted RI density of the cell (or molecule).
        q_max: Highest ``|q|`` (Å⁻¹) the table will be evaluated at.
        atoms: Indices of the target atoms (all atoms still enter the stockholder weights);
            ``None`` for every atom.
        cell: Lattice vectors as rows (Å) for a periodic Hirshfeld partition; ``None`` for the
            isolated-molecule stockholder.
        lmax: Spherical-harmonic truncation order.
        device: Torch device of the table and the weights.

    Attributes:
        grid_level: Atomic-grid resolution (``formfactory.formfactors.partition.grid.atomic_grid``).
        cutoff: Distance (Å) from an atom's kept points within which other atoms enter its
            stockholder weight (:meth:`neighbours`). It also sets the periodic images of the
            promolecule (:func:`periodic_images`).
        integrand_min: Quadrature integrand below which a grid point is dropped.
        q_step: Radial tabulation spacing, Å⁻¹ (cubic interpolation).
        density: The density.
        positions: Positions of the density's atoms, Å, shape ``(n_atoms, 3)``.
        promolecule: The density of the atoms of the cell and its periodic images (image by image,
            the cell's atoms in their order within each), or the molecule's.
        promolecule_positions: Their positions, Å, shape ``(n_promolecule, 3)``.
        tree: ``cKDTree`` of ``promolecule_positions``.
        translations: Lattice translation of every image, Å, shape ``(n_images, 3)``.
        elements: Atomic numbers of the promolecule, sorted, one row of the free-atom table each.
        rows: Row of every promolecule atom in ``elements``.
        atoms: Indices of the target atoms.
        numbers: Their atomic numbers.
        grids: Grid-point offsets from the nucleus (Å) and quadrature weights of every element.
        own: Free-atom density of every element on its grid, electrons / Bohr^3, float64 on
            ``device``.
        kept: Per target atom, its kept points as indices into its element's grid.
        integrand: Per target atom, ``w_j rho(r_j)`` at its kept points.
        free_atoms: Per target atom, the promolecule atoms of its stockholder weight.
        expansions: Shell expansion of every target element's grid.
        lmax: Spherical-harmonic truncation order.
        n_nodes: Radial nodes of the table.
        device: Torch device.
    """

    grid_level = 2
    cutoff = 6.0
    integrand_min = 1e-8
    q_step = 0.02

    def __init__(
        self,
        density: RIDensity,
        q_max: float,
        *,
        atoms: np.ndarray | None = None,
        cell: np.ndarray | None = None,
        lmax: int = 12,
        device: str = "cpu",
    ) -> None:
        self.density, self.device = density, torch.device(device)
        self.lmax, self.n_nodes = lmax, _table_nodes(q_max, self.q_step)
        self.positions = positions = np.asarray(density.positions, dtype=float)
        self.promolecule = (
            density.with_periodic_images(
                cell, periodic_images(density, cell, self.cutoff, _FREE_DENSITY_MIN)
            )
            if cell is not None
            else density
        )
        self.promolecule_positions = np.asarray(self.promolecule.positions, dtype=float)
        self.tree = cKDTree(self.promolecule_positions)
        # the promolecule's atoms are the density's, image by image
        self.translations = self.promolecule_positions[:: len(positions)] - positions[0]
        self.elements = tuple(int(z) for z in np.unique(self.promolecule.numbers))
        self.rows = np.searchsorted(self.elements, self.promolecule.numbers)
        self._free = _free_atom_interpolation(self.elements, str(self.device))

        self.atoms = np.arange(len(positions)) if atoms is None else np.asarray(atoms, dtype=int)
        self.numbers = density.numbers[self.atoms]
        self.grids = {int(z): atomic_grid(int(z), self.grid_level) for z in np.unique(self.numbers)}
        self.own = {
            z: self._free(
                torch.as_tensor(
                    np.linalg.norm(offsets, axis=1) / BOHR, dtype=torch.float64, device=self.device
                ),
                self.elements.index(z),
            )[0]
            for z, (offsets, _) in self.grids.items()
        }
        n_cached = -(-self.n_nodes // _NODE_BLOCK) * _NODE_BLOCK
        self.expansions = {
            z: _shell_expansion(z, self.grid_level, lmax, self.q_step, n_cached) for z in self.grids
        }
        self.kept: list[np.ndarray] = []
        self.integrand: list[np.ndarray] = []
        self.free_atoms: list[np.ndarray] = []
        if not len(self.atoms):
            return
        blocks = [self.grids[int(z)] for z in self.numbers]
        bounds = np.cumsum([0] + [len(w) for _, w in blocks])
        points = np.concatenate(
            [offsets + positions[a] for (offsets, _), a in zip(blocks, self.atoms, strict=True)]
        )
        integrand = grid_integrand(
            self.promolecule, points, np.concatenate([w for _, w in blocks]), str(self.device)
        )
        for t in range(len(self.atoms)):
            span = slice(bounds[t], bounds[t + 1])
            kept = np.flatnonzero(np.abs(integrand[span]) > self.integrand_min)
            self.kept.append(kept)
            self.integrand.append(integrand[span][kept])
            self.free_atoms.append(
                self.neighbours(positions[self.atoms[t]], blocks[t][0][kept]) if len(kept) else kept
            )

    def neighbours(self, nucleus: np.ndarray, offsets: np.ndarray) -> np.ndarray:
        """The promolecule atoms that enter the stockholder weight of an atom at some of its points.

        These are the atoms within ``cutoff`` of the sphere about the nucleus through the farthest
        point: every atom within ``cutoff`` of a point, and some farther ones.

        Args:
            nucleus: Position of the atom, Å.
            offsets: The points from the nucleus, Å, shape ``(n, 3)``, at least one.

        Returns:
            Sorted indices into the promolecule.
        """
        reach = np.linalg.norm(offsets, axis=1).max()
        return np.sort(
            np.asarray(self.tree.query_ball_point(nucleus, reach + self.cutoff), dtype=int)
        )

    @overload
    def stockholder(
        self,
        distance: torch.Tensor,
        rows: torch.Tensor,
        own: torch.Tensor,
        slope: Literal[False] = False,
    ) -> torch.Tensor: ...

    @overload
    def stockholder(
        self,
        distance: torch.Tensor,
        rows: torch.Tensor,
        own: torch.Tensor,
        slope: Literal[True],
    ) -> tuple[torch.Tensor, torch.Tensor]: ...

    def stockholder(
        self,
        distance: torch.Tensor,
        rows: torch.Tensor,
        own: torch.Tensor,
        slope: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        """An atom's stockholder weight ``w_A = rho^0_A / sum_B rho^0_B``, zero where the sum is.

        Args:
            distance: Distance of every point from every free atom ``B`` of the weight, Bohr, a
                float64 or float32 tensor of shape ``(..., n, k)``.
            rows: Row of every free atom in ``elements``, ``len(elements)`` for none, a tensor
                that broadcasts to ``distance``.
            own: The atom's own free-atom density ``rho^0_A`` at every point, electrons /
                Bohr^3, a float64 tensor of shape ``(..., n)``.
            slope: Also return the derivative of the weight by the distance to every free atom
                with ``own`` held fixed, as for points that move with atom ``A``.

        Returns:
            ``w_A`` at every point, float64, shape ``(..., n)``; with ``slope``, also that
            derivative, Bohr⁻¹, shape ``(..., n, k)``.
        """
        free, free_slope = self._free(distance, rows)
        total = free.sum(-1, dtype=torch.float64)
        safe = torch.where(total > 0, total, 1.0)
        share = torch.where(total > 0, own / safe, 0.0)
        return (share, -(share / safe)[..., None] * free_slope) if slope else share

    def share(self, target: int) -> np.ndarray:
        """The stockholder weight of one target atom at its kept points.

        On the CPU it is the compiled kernel's when the kernels are built, else
        :meth:`stockholder`'s.

        Args:
            target: Place of the atom in ``atoms``.

        Returns:
            ``w_A`` at the kept points, float64.
        """
        z, near = int(self.numbers[target]), self.free_atoms[target]
        nucleus = self.positions[self.atoms[target]]
        points = self.grids[z][0][self.kept[target]] + nucleus
        if self.device.type == "cpu" and native.kernels is not None:
            centres = np.vstack([self.promolecule_positions[near], nucleus[None, :]]) / BOHR
            radii, table = _free_atom_torch_table(self.elements, "cpu")
            sums = native.kernels.free_atom_total_own(
                points / BOHR,
                centres,
                radii.numpy(),
                table.numpy(),
                np.append(self.rows[near], self.elements.index(z)),
            )
            total, own = sums[:, 0], sums[:, 1]
            with np.errstate(invalid="ignore", divide="ignore"):
                return np.where(total > 0, own / total, 0.0)
        f64 = torch.float64
        diff = (
            torch.as_tensor(points, dtype=f64, device=self.device)[:, None, :]
            - torch.as_tensor(self.promolecule_positions[near], dtype=f64, device=self.device)[None]
        )
        distance = torch.linalg.vector_norm(diff, dim=-1) / BOHR
        rows = torch.as_tensor(self.rows[near], device=self.device)
        own = self.own[z][torch.as_tensor(self.kept[target], device=self.device)]
        return self.stockholder(distance, rows, own).cpu().numpy()

    def project(self, integrands: list[np.ndarray | None]) -> HirshfeldExpansion:
        """The radial table of integrands at the kept points of the target atoms.

        Args:
            integrands: One per column of the table, column ``c`` at the kept points of target
                ``c % len(atoms)``; ``None`` for a zero column.

        Returns:
            The table, on ``device``.
        """
        n = len(self.atoms)
        moments: list[torch.Tensor | None] = []
        for c, g in enumerate(integrands):
            if g is None:
                moments.append(None)
                continue
            z = int(self.numbers[c % n])
            full = np.zeros(len(self.grids[z][1]))
            full[self.kept[c % n]] = g
            moments.append(torch.from_numpy(self.expansions[z].moments(full)))
        return HirshfeldExpansion.from_moments(
            moments,
            np.tile(self.numbers, len(integrands) // n),
            self.expansions,
            self.q_step,
            self.n_nodes,
            str(self.device),
        )

    def project_transpose(self, target: int, radial: np.ndarray) -> np.ndarray:
        """The transpose of :meth:`project` for one target atom's column.

        Args:
            target: Place of the atom in ``atoms``.
            radial: A linear form on the atom's ``F_lm`` at the first nodes of the table, shape
                ``(n_nodes, n_lm)``.

        Returns:
            The same form on the atom's integrand at its kept points.
        """
        return self.expansions[int(self.numbers[target])].transpose(radial)[self.kept[target]]

    def expansion(self) -> HirshfeldExpansion:
        """The radial table of ``g``, the Hirshfeld form factors of the target atoms.

        On a CUDA device the moments are projected in batches of atoms of one element there; on
        the CPU atom by atom.

        Returns:
            The table, on ``device``.
        """
        if not len(self.atoms):
            radial = torch.zeros(
                (self.n_nodes, (self.lmax + 1) ** 2, 0), dtype=torch.float64, device=self.device
            )
            return HirshfeldExpansion(radial, self.q_step)
        if not _batched(str(self.device)):
            return self.project(
                [g * self.share(t) if len(g) else None for t, g in enumerate(self.integrand)]
            )
        moments: list[torch.Tensor | None] = [None] * len(self.atoms)
        for z in np.unique(self.numbers):
            self._moments_batched(np.flatnonzero(self.numbers == z), moments)
        if self.device.type == "cuda":
            torch.cuda.empty_cache()  # cuBLAS handles are created outside the caching allocator
        return HirshfeldExpansion.from_moments(
            moments, self.numbers, self.expansions, self.q_step, self.n_nodes, str(self.device)
        )

    def _moments_batched(self, cols: np.ndarray, moments: list[torch.Tensor | None]) -> None:
        """Fill in the multipole moments of target atoms of one element, a batch at a time.

        Every atom of an element carries the same grid: its stockholder weight comes from a
        padded list of its free atoms, and the weighted integrand is projected shell by shell on
        the harmonics.
        """
        dev, f64 = self.device, torch.float64
        # a GPU computes the distances and the free-atom densities in float32, the sums in float64
        real = torch.float32 if dev.type == "cuda" else f64
        b = BOHR
        z = int(self.numbers[cols[0]])
        shells = self.expansions[z]
        n_shells, n_pts, n_lm = len(shells.starts), len(shells.order), shells.harmonics.shape[1]
        # the shells of one angular size, each a (points x harmonics) product of the batch
        sizes = np.diff(np.append(shells.starts, n_pts))
        by_size = []
        for size in np.unique(sizes):
            of_size = np.flatnonzero(sizes == size)
            rows = shells.starts[of_size][:, None] + np.arange(size)
            by_size.append(
                (
                    torch.as_tensor(of_size, device=dev),
                    torch.as_tensor(shells.order[rows], device=dev),
                    torch.as_tensor(shells.harmonics[rows], dtype=f64, device=dev),
                )
            )
        # one more free atom of zero density for the padding of the lists, at a dummy position
        free_rows = torch.as_tensor(np.append(self.rows, len(self.elements)), device=dev)
        free_pos = torch.as_tensor(
            np.vstack([self.promolecule_positions / b, np.zeros((1, 3))]), dtype=f64, device=dev
        )
        offsets_t = torch.as_tensor(self.grids[z][0] / b, dtype=real, device=dev)
        own = self.own[z][None, :]
        centres = self.positions[self.atoms[cols]]
        k_max = max(1, max(len(self.free_atoms[c]) for c in cols))
        batch = _hirshfeld_batch(n_pts, k_max, n_lm, str(dev))
        sym_block = torch.zeros((len(cols), n_shells, n_lm), dtype=f64, device=dev)
        start = 0
        while start < len(cols):
            stop = min(start + batch, len(cols))
            try:
                idx = np.full((stop - start, k_max), len(self.rows))
                rho = np.zeros((stop - start, n_pts))
                for i, c in enumerate(cols[start:stop]):
                    idx[i, : len(self.free_atoms[c])] = self.free_atoms[c]
                    rho[i, self.kept[c]] = self.integrand[c]
                idx_t = torch.as_tensor(idx, device=dev)
                centre_t = torch.as_tensor(centres[start:stop] / b, dtype=f64, device=dev)
                # the free atoms from the atom's centre, then the points from there
                near_t = (free_pos[idx_t] - centre_t[:, None, :]).to(real)
                distance = torch.linalg.vector_norm(
                    offsets_t[None, :, None, :] - near_t[:, None, :, :], dim=-1
                )
                share = self.stockholder(distance, free_rows[idx_t][:, None, :], own)
                weighted = torch.as_tensor(rho, dtype=f64, device=dev) * share
                for sel, members, harm in by_size:
                    w = weighted[:, members].transpose(0, 1)  # (shells, atoms, points)
                    sym_block[start:stop, sel] = torch.bmm(w, harm).transpose(0, 1)
            except torch.cuda.OutOfMemoryError:
                if batch == 1:
                    raise
                batch //= 2
                torch.cuda.empty_cache()
                continue
            start = stop
        for i, c in enumerate(cols):
            if len(self.kept[c]):
                moments[c] = sym_block[i]


def hirshfeld_expansion(
    density: RIDensity,
    q_max: float,
    *,
    cell: np.ndarray | None = None,
    device: str = "cpu",
    lmax: int = 12,
    atoms: np.ndarray | None = None,
) -> HirshfeldExpansion:
    """Hirshfeld form factors of ``density``, up to ``q_max``, as a block-evaluable table.

    The stockholder weight confines ``w_A rho`` to atom A, so the integral is atomic and wants
    an atomic grid, not a slice of a molecular Becke grid; it is sound because ``w_A`` is tiny
    wherever another nucleus sits, so the integrand carries no cusp but its own. The table is
    :meth:`HirshfeldQuadrature.expansion`, with that class's grid, neighbour cutoff, integrand
    threshold and radial spacing.

    Args:
        density: Predicted RI density of the cell (or molecule).
        q_max: Highest ``|q|`` (Å⁻¹) the returned expansion will be evaluated at.
        cell: Lattice vectors as rows (Å) for a periodic Hirshfeld partition; ``None`` for the
            isolated-molecule stockholder.
        device: Torch device of the table. On a CUDA device the moments are projected in
            batches there; on ``"cpu"`` they are projected atom by atom.
        lmax: Spherical-harmonic truncation order.
        atoms: Atom indices whose expansion is wanted (all atoms still enter the stockholder
            weights); ``None`` for every atom.

    Returns:
        The tabulated expansion.
    """
    return HirshfeldQuadrature(
        density, q_max, atoms=atoms, cell=cell, lmax=lmax, device=device
    ).expansion()
