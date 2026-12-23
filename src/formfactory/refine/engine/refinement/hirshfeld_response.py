"""The Hirshfeld tables of some atoms as a differentiable function of the density and positions.

:class:`HirshfeldResponse` gives the derivatives of the tables that a
:class:`~formfactory.formfactors.partition.hirshfeld.HirshfeldQuadrature` builds, for the density
response of :mod:`~formfactory.refine.engine.refinement.density_response`.
"""

from __future__ import annotations

from collections.abc import Iterable, Iterator

import numpy as np
import torch

from formfactory.formfactors.partition.atoms import RADII
from formfactory.formfactors.partition.grid_density import LocalDensity, box_atom_set
from formfactory.formfactors.partition.hirshfeld import HirshfeldExpansion, HirshfeldQuadrature
from formfactory.structure.constants import BOHR


class HirshfeldResponse:
    """The Hirshfeld tables of some atoms as a function of the coefficients and the positions.

    :meth:`HirshfeldQuadrature.expansion` projects, for each atom ``A``, the integrand ``g_j =
    w_j rho(r_j) w_A(r_j)`` at the points ``r_j = R_A + u_j`` of its grid (``w_j`` the
    quadrature weight) onto the radial table, which is linear in ``g``. ``g`` depends on the
    coefficients ``c`` of the density, in which ``rho`` is linear, and on the positions of all
    atoms: the grid moves with ``R_A``, every auxiliary shell and every free atom of the
    stockholder weight with its own atom, and a periodic image with the atom it copies. The
    images, the kept points, the shells reaching them and the free atoms of the weight are those
    of the quadrature, at the geometry of its density, so :meth:`vjp` and :meth:`jvp` are the
    derivatives of the table it builds, quadrature and interpolation included.

    Args:
        quadrature: The quadrature of the atoms whose tables are differentiated; its device is
            that of the derivatives, all in float64.
        block: Point x shell x primitive budget of one evaluation of the density.
    """

    def __init__(self, quadrature: HirshfeldQuadrature, *, block: int = 1 << 22) -> None:
        self.quadrature = quad = quadrature
        dev = self.device = quad.device
        density, positions = quad.density, quad.positions
        n = len(positions)
        self.basis, self.coeffs = density.basis, np.asarray(density.coeffs, dtype=float)
        self.positions_t = torch.as_tensor(positions, dtype=torch.float64, device=dev)
        # a GPU evaluates the terms of the density in float32, as grid_integrand does there
        self.real = torch.float32 if dev.type == "cuda" else torch.float64
        self.atoms, self.numbers = quad.atoms, quad.numbers
        self.translations = torch.as_tensor(quad.translations, dtype=torch.float64, device=dev)
        source = quad.promolecule
        self.local = LocalDensity(
            source.basis, quad.promolecule_positions, source.coeffs, str(dev), block=block
        )
        n_cell_shells = self.basis.n_shells
        src_atom = np.asarray(source.basis.shell_atom)

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(a, device=dev)

        # the Cartesian polynomials of the shells: per angular momentum, the coefficient columns
        ang, offset = np.asarray(self.basis.shell_l), np.asarray(self.basis.shell_offset)
        self.n_cart = self.local.poly.shape[1]
        self._poly_blocks = []
        for ell in np.unique(ang):
            members = np.flatnonzero(ang == ell)
            self._poly_blocks.append(
                (
                    tensor(members),
                    tensor(offset[members][:, None] + np.arange(2 * ell + 1)),
                    torch.as_tensor(
                        self.basis.cart2sph(int(ell)).T, dtype=torch.float64, device=dev
                    ),
                )
            )

        reach = RADII[-1] * BOHR
        #: per atom: offsets (Å) of its kept points, quadrature weights, quadrature weights times
        #: rho, own free-atom density, bins (points, shells, their atom, image and shell of the
        #: density's basis, free atoms of the weight (atom, image, element row))
        self.targets = []
        for t, a in enumerate(self.atoms):
            offsets, w = (part[quad.kept[t]] for part in quad.grids[int(self.numbers[t])])
            points = offsets + positions[a]
            bins = []
            for index in self.local.bins(points, 3 if dev.type == "cuda" else 1) if len(w) else []:
                pts = points[index]
                lo, hi = pts.min(axis=0), pts.max(axis=0)
                shells = self.local.shells(lo, hi)
                # the free atoms of the weight whose table reaches the bin
                free = np.intersect1d(
                    quad.free_atoms[t],
                    box_atom_set(quad.promolecule_positions, quad.tree, lo, hi, reach),
                )
                bins.append(
                    (
                        tensor(index),
                        shells,
                        tensor(src_atom[shells] % n),
                        tensor(src_atom[shells] // n),
                        tensor(shells % n_cell_shells),
                        (tensor(free % n), tensor(free // n), tensor(quad.rows[free])),
                    )
                )
            self.targets.append(
                (
                    torch.as_tensor(offsets, dtype=torch.float64, device=dev),
                    torch.as_tensor(w, dtype=torch.float64, device=dev),
                    torch.as_tensor(quad.integrand[t], dtype=torch.float64, device=dev),
                    quad.own[int(self.numbers[t])][tensor(quad.kept[t])],
                    bins,
                )
            )

    def polynomials(self, coeffs: torch.Tensor) -> torch.Tensor:
        """The Cartesian polynomial of every shell, linear in the coefficients.

        Args:
            coeffs: Coefficients on the density's basis, shape ``(..., nao)``.

        Returns:
            The polynomial coefficients, shape ``(..., n_shells, n_cart)``, as ``LocalDensity``
            holds them.
        """
        parts, members = [], []
        for rows, columns, c2s in self._poly_blocks:
            block = coeffs[..., columns] @ c2s
            parts.append(torch.nn.functional.pad(block, (0, self.n_cart - block.shape[-1])))
            members.append(rows)
        order = torch.argsort(torch.cat(members))
        return torch.cat(parts, dim=-2)[..., order, :]

    def _terms(self, target: int, bin_: int, poly: torch.Tensor) -> Iterator[tuple]:
        """``LocalDensity.terms`` of the shells that reach one spatial bin."""
        offsets, *_, bins = self.targets[target]
        index, shells, atom, shell_image, shell, _ = bins[bin_]
        positions = self.positions_t
        pts = (positions[self.atoms[target]] + offsets[index]) / BOHR
        centres = (positions[atom] + self.translations[shell_image]) / BOHR
        return self.local.terms(pts, shells, centres, poly[shell], self.real)

    def share(self, target: int, bin_: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """The atom's stockholder weight ``w_A`` at the kept points of one spatial bin.

        Args:
            target: Place of the atom in ``atoms``.
            bin_: The bin, in the atom's order.

        Returns:
            ``w_A`` at the bin's points, in their order among the kept points, its derivative by
            the offset ``r - R_B`` of each point from each free atom ``B`` of the weight, Å⁻¹,
            as a factor of that offset, ``(n_points, n_free)``, and the offsets, Å,
            ``(n_points, n_free, 3)``.
        """
        offsets, _, _, own, bins = self.targets[target]
        index, *_, (near, image, row) = bins[bin_]
        positions = self.positions_t
        pts = positions[self.atoms[target]] + offsets[index]
        diff = pts[:, None, :] - (positions[near] + self.translations[image])[None]
        distance = torch.linalg.vector_norm(diff, dim=-1) / BOHR
        share, slope = self.quadrature.stockholder(distance, row[None, :], own[index], slope=True)
        factor = slope / (BOHR**2 * torch.where(distance > 0, distance, 1.0))
        return share, factor, diff

    def vjp(
        self,
        cotangents: Iterable[tuple[np.ndarray, torch.Tensor]],
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The derivative of ``Re sum_q sum_A u_A(q) f_A(q)`` by the coefficients and positions.

        Args:
            cotangents: Blocks of ``(q, u)``: scattering vectors, Å⁻¹, shape ``(n, 3)``, and the
                complex weight of every atom's form factor there, shape ``(n, len(atoms))``.

        Returns:
            The derivatives by the coefficients, ``(nao,)``, and by the positions (Å),
            ``(n_atoms, 3)``.
        """
        dev, f64 = self.device, torch.float64
        quad = self.quadrature
        radial = torch.zeros(
            (quad.n_nodes, (quad.lmax + 1) ** 2, len(self.atoms)),
            dtype=f64,
            device=dev,
            requires_grad=True,
        )
        evaluate = HirshfeldExpansion(radial, quad.q_step).evaluator(str(dev), torch.complex128)
        for q, u in cotangents:
            torch.autograd.backward((u * evaluate(q)).real.sum())
        assert radial.grad is not None
        radial_bar = radial.grad.cpu().numpy()
        coeffs = torch.as_tensor(self.coeffs, dtype=f64, device=dev).requires_grad_()
        poly = self.polynomials(coeffs)
        poly_bar = torch.zeros_like(poly)
        position_bar = torch.zeros_like(self.positions_t)
        for t, (_, w, w_rho, _, bins) in enumerate(self.targets):
            g_bar = torch.as_tensor(
                quad.project_transpose(t, radial_bar[:, :, t]), dtype=f64, device=dev
            )
            for b, (index, _, atom, _, shell, (near, *_)) in enumerate(bins):
                share, factor, diff = self.share(t, b)
                moved = (g_bar * w_rho)[index, None, None] * factor[..., None] * diff
                position_bar[self.atoms[t]] += moved.sum((0, 1))
                position_bar.index_add_(0, near, -moved.sum(0))
                weight = ((g_bar * w)[index] * share).to(self.real)[:, None, None]
                for rows, at, basis, gradient in self._terms(t, b, poly.detach()):
                    poly_bar[:, : basis.shape[-1]].index_add_(
                        0, shell[at], (basis * weight[rows]).sum(0, dtype=f64)
                    )
                    moved = (gradient * weight[rows]).sum(0, dtype=f64) / BOHR
                    position_bar[self.atoms[t]] += moved.sum(0)
                    position_bar.index_add_(0, atom[at], -moved)
        (coeffs_bar,) = torch.autograd.grad(poly, coeffs, poly_bar)
        return coeffs_bar, position_bar

    def jvp(
        self,
        d_coeffs: torch.Tensor,
        d_positions: torch.Tensor,
    ) -> HirshfeldExpansion:
        """The change of the tables along tangents of the coefficients and positions.

        Args:
            d_coeffs: Coefficient tangents, shape ``(k, nao)``.
            d_positions: Position tangents, Å, shape ``(k, n_atoms, 3)``.

        Returns:
            The change of the tables, columns tangent by tangent and within a tangent in
            ``atoms`` order.
        """
        dev, f64 = self.device, torch.float64
        k = len(d_coeffs)
        poly = self.polynomials(torch.as_tensor(self.coeffs, dtype=f64, device=dev))
        d_poly = self.polynomials(d_coeffs.to(f64))
        d_positions = d_positions.to(f64)
        n = len(self.atoms)
        integrands: list[np.ndarray | None] = [None] * (k * n)
        for t, (_, w, w_rho, _, bins) in enumerate(self.targets):
            d_own = d_positions[:, self.atoms[t]]
            dg = torch.zeros((k, len(w)), dtype=f64, device=dev)
            for b, (index, _, atom, _, shell, (near, *_)) in enumerate(bins):
                share, factor, diff = self.share(t, b)
                d_share = torch.einsum("jl,jlx,kx->kj", factor, diff, d_own) - torch.einsum(
                    "jl,jlx,klx->kj", factor, diff, d_positions[:, near]
                )
                d_rho = torch.zeros((k, len(index)), dtype=f64, device=dev)
                for rows, at, basis, gradient in self._terms(t, b, poly):
                    real = basis.dtype
                    d_rho[:, rows] += (
                        torch.einsum(
                            "jsc,ksc->kj", basis, d_poly[:, shell[at], : basis.shape[-1]].to(real)
                        )
                        + (
                            torch.einsum("jsx,kx->kj", gradient, d_own.to(real))
                            - torch.einsum(
                                "jsx,ksx->kj", gradient, d_positions[:, atom[at]].to(real)
                            )
                        )
                        / BOHR
                    ).to(f64)
                dg[:, index] = w[index] * d_rho * share + w_rho[index] * d_share
            integrands[t::n] = dg.cpu().numpy()
        return self.quadrature.project(integrands)
