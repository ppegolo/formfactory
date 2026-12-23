"""Standard uncertainties: the normal matrix, esds, full covariance.

:class:`Uncertainties` builds the normal matrix ``A = J^T W J`` of the refined parameters
analytically (:meth:`Uncertainties.normal_matrix`) for models small enough to hold it, and
:meth:`Uncertainties.parameter_covariance` and :meth:`Uncertainties.esd` invert it.
``Uncertainties.normal_matvec``, a matrix-free product by autograd, covers what the analytic
build does not (twins, the density response); :meth:`Uncertainties.esd` falls back on conjugate
gradients on it for models too large to hold ``A``. The normal matrix is singular by
construction along the parameters a special position fixes
(``RefinementParameters.site_null``) and, in a polar space group, along the common translation of
every atom, which ``Uncertainties.origin_null`` finds; the covariance drops these directions, the
latter as SHELXL's floating-origin restraint does. Any other singular direction is a parameter
the data do not determine: its variance is NaN, with a warning that names it.

SHELXL's esds count a Friedel pair of a non-centrosymmetric structure (``MERG 2``) once, not
twice: its covariance equals that of the same data with each pair's weight halved.
``shelxl_friedel_pairs``, on by default, follows it; off, the covariance is the plain least-squares
covariance of the objective.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

from formfactory.refine.engine.refinement.gauss_newton import (
    ExactJacobian,
    normal_matrix,
    parametrisation_jacobian,
)
from formfactory.refine.parameters import u_matrix

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.engine.refinement.objective import Objective
    from formfactory.refine.engine.refinement.parameters import RefinementParameters
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)

#: Rows of the Jacobian that :meth:`Uncertainties.propagate` holds at once
PROPAGATE_ROWS = 1024


def _row_variances(jacobian: Tensor, covariance: Tensor) -> Tensor:
    """``J C J^T`` of each row ``J`` of a ``(m, n)`` Jacobian with few non-zeros per row.

    Only the non-zeros of ``J`` meet ``C``, so a row is NaN only where it has a share in a
    parameter whose variance is.
    """
    return (torch.sparse.mm(jacobian.to_sparse(), covariance) * jacobian).sum(-1)


class Uncertainties:
    """Normal-matrix products, esds and the full-matrix covariance.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        objective: The refinement objective.
        shelxl_friedel_pairs: Weigh a Friedel pair as one observation in the normal matrix, as
            SHELXL does, instead of its two members separately.
    """

    def __init__(
        self,
        params: RefinementParameters,
        kernel: Kernel,
        objective: Objective,
        shelxl_friedel_pairs: bool = True,
    ) -> None:
        self.params = params
        self.kernel = kernel
        self.objective = objective
        self.shelxl_friedel_pairs = shelxl_friedel_pairs
        self._null: tuple[Tensor, Tensor] | None = None
        # dV/dx of the density response and _kfc2_dfc(), held while parameter_covariance builds A
        self._density_jacobian: Tensor | None = None
        self._dfc: tuple[Tensor, Tensor] | None = None
        self._friedel_mult: Tensor | None = None

    def normal_weights(self) -> Tensor:
        """Data weights of the normal matrix ``A``: the objective's, halved within Friedel pairs.

        Returns:
            The weights, one per reflection.
        """
        weights = self.objective.weights
        if not self.shelxl_friedel_pairs:
            return weights
        if self._friedel_mult is None or len(self._friedel_mult) != len(weights):
            self._friedel_mult = weights.new_tensor(
                friedel_multiplicity(self.params.structure, self.kernel.data.hkl)
            )
        return weights / self._friedel_mult

    def origin_null(self, a: Tensor | None = None) -> Tensor:
        """Orthonormal null directions of the normal matrix from the floating origin.

        A common Cartesian translation of every atom leaves the structure factors unchanged
        wherever it commutes with the space group (the polar axes: one direction in ``P2_1``,
        three in ``P1``). The candidates are the three Cartesian shifts; those on which ``A``
        vanishes are kept.

        Args:
            a: The normal matrix (:meth:`normal_matrix`), when held; the products are then its.

        Returns:
            The null directions as the columns of a ``(n_parameters, k)`` matrix, with no column
            if the origin is fixed by the space group or no position is refined.
        """
        p = self.params
        if self._null is not None and torch.equal(self._null[0], p.scale):
            return self._null[1]
        dtype, dev = p.p.dtype, p.p.device
        x, n = p.layout["x"], p.layout.n
        sx = p.layout.view(p.scale, "x")
        cand = torch.zeros((n, 3), dtype=dtype, device=dev)
        for c in range(3):
            cand[x.start + c : x.stop : 3, c] = 1 / sx[:, c]
        cand = cand[:, cand.any(0)]
        cand = cand / torch.linalg.norm(cand, dim=0)

        def matvec(v: Tensor) -> Tensor:
            return a @ v if a is not None else self.normal_matvec(v)

        gen = torch.Generator(device="cpu").manual_seed(0)
        rand = torch.randn(n, dtype=dtype, generator=gen).to(dev)
        size = torch.linalg.norm(matvec(rand / torch.linalg.norm(rand)))
        products = torch.zeros_like(cand)
        for c in range(cand.shape[1]):
            products[:, c] = matvec(cand[:, c])
        _, sv, vh = torch.linalg.svd(products)
        null = cand @ vh[sv < 1e-4 * size].T
        self._null = (p.scale.clone(), null)
        return null

    @property
    def has_normal_matrix(self) -> bool:
        """Whether :meth:`normal_matrix` covers the model (no twin, Friedel mean or response)."""
        return not (
            self.params.has_twin
            or self.kernel.friedel_mean
            or self.objective.density_response is not None
        )

    def normal_matrix(self) -> Tensor:
        """The normal matrix ``A = J^T W J`` plus half the restraint Hessian, formed explicitly.

        The Jacobian of the data is analytic
        (``formfactory.refine.engine.refinement.gauss_newton.ExactJacobian``), the Hessian of the
        restraints comes from autograd. Equal to ``normal_matvec`` on every column, for the
        models ``has_normal_matrix`` accepts.

        Returns:
            ``A``, ``(n_parameters, n_parameters)``, float64.
        """
        jacobian = ExactJacobian(self.params, self.kernel)
        a = normal_matrix(self.kernel, self.normal_weights(), jacobian, jacobian.n)
        a += self._restraint_hessian()
        return a

    def _restraint_hessian(self) -> Tensor:
        """Half the Hessian of the scaled restraint penalty in the scaled parameters."""
        p, obj = self.params, self.objective
        n = p.layout.n
        rest = obj.restraint_scale * obj.restraint_penalty(p.unpack())
        if not rest.requires_grad:
            return torch.zeros((n, n), dtype=torch.float64, device=p.device)
        (g,) = torch.autograd.grad(rest, p.p, create_graph=True)
        if not g.requires_grad:
            return torch.zeros((n, n), dtype=torch.float64, device=p.device)
        return parametrisation_jacobian(g, p.p).double().detach().mul_(0.5)

    def normal_matvec(self, v: Tensor) -> Tensor:
        """``A v`` with ``A = J^T W J`` of the data plus the restraint Gauss-Newton part.

        ``J = d k F_c^2 / d p`` in the scaled parameters, restraints contribute half their
        Hessian. Two extra backward passes per reflection chunk, no matrix formed. With the density
        response, ``J v`` adds its JVP along the positions' tangent and the backward pass its
        cotangent.

        Args:
            v: A vector over the parameters.

        Returns:
            ``A v``.
        """
        p, kern, obj = self.params, self.kernel, self.objective
        out = torch.zeros_like(p.p)
        weights = self.normal_weights()
        resp = obj.density_response
        with kern.eager():
            if resp is not None:
                x = p.unpack().x
                r = torch.zeros_like(x, requires_grad=True)
                (g,) = torch.autograd.grad(x, p.p, grad_outputs=r, create_graph=True)
                gv = g @ v
                dx = (
                    torch.autograd.grad(gv, r)[0].detach()
                    if gv.requires_grad
                    else torch.zeros_like(x)
                )
                with torch.no_grad():
                    model = p.unpack()
                    u_cart = u_matrix(model.u)
                    occ = model.occ.cpu().numpy()
                jac = self._density_jacobian
                if jac is None:
                    dv = torch.as_tensor(
                        resp.jvp(
                            x.detach().cpu().numpy(), u_cart.cpu().numpy(), dx.cpu().numpy(), occ
                        ),
                        dtype=torch.complex128,
                        device=p.device,
                    )
                else:
                    dv = jac @ dx.reshape(-1).to(torch.complex128)
                a, b = self._dfc if self._dfc is not None else self._kfc2_dfc()
                cot = torch.zeros(kern.n_refl, dtype=torch.complex128, device=p.device)
            for _, rows in kern.chunks():
                y = kern.kfc2(p.unpack(), rows)
                r = torch.zeros_like(y, requires_grad=True)
                (g,) = torch.autograd.grad(y, p.p, grad_outputs=r, create_graph=True)
                jv = torch.autograd.grad(g @ v, r)[0].detach()
                if resp is not None:
                    jv = jv + a[rows] * dv[rows].real + b[rows] * dv[rows].imag
                wj = weights[rows] * jv
                out += torch.autograd.grad(y, p.p, grad_outputs=wj)[0]
                if resp is not None:
                    cot[rows] = wj * (a[rows] - 1j * b[rows])
            if resp is not None:
                if jac is None:
                    gx = torch.as_tensor(
                        resp.gradient(
                            x.detach().cpu().numpy(), u_cart.cpu().numpy(), cot.cpu().numpy(), occ
                        ),
                        dtype=x.dtype,
                        device=x.device,
                    )
                else:
                    gx = (cot @ jac).real.reshape(x.shape).to(x.dtype)
                out += torch.autograd.grad(x, p.p, grad_outputs=gx)[0]
            self._add_restraint_hessian(v, out)
        return out.detach()

    def _kfc2_dfc(self) -> tuple[torch.Tensor, torch.Tensor]:
        """``(d kF_c^2/d Re F_c, d kF_c^2/d Im F_c)`` per reflection.

        Each ``kF_c^2`` depends on its own ``F_c`` only, so the gradient of the sum is diagonal.
        """
        p, kern = self.params, self.kernel
        dre = torch.zeros(kern.n_refl, dtype=torch.float64, device=p.device, requires_grad=True)
        dim = torch.zeros_like(dre, requires_grad=True)
        with kern.probe(dre, dim):
            with torch.no_grad():
                model = p.unpack()
            for _, kfc2 in kern.kfc2_chunks(model):
                kfc2.sum().backward()
        assert dre.grad is not None and dim.grad is not None  # the backward reached both probes
        return dre.grad.detach(), dim.grad.detach()

    def _add_restraint_hessian(self, v: Tensor, out: Tensor) -> None:
        """Add half the Hessian of the scaled restraint penalty times ``v`` to ``out``."""
        p, obj = self.params, self.objective
        rest = obj.restraint_scale * obj.restraint_penalty(p.unpack())
        if rest.requires_grad:
            (g,) = torch.autograd.grad(rest, p.p, create_graph=True)
            gv = g @ v
            if gv.requires_grad:
                out += 0.5 * torch.autograd.grad(gv, p.p)[0]

    def esd(
        self,
        quantity: Callable,
        *,
        covariance: Tensor | None = None,
        tol: float = 1e-6,
        max_iter: int = 500,
        max_parameters: int = 3000,
    ) -> float | None:
        """Standard uncertainty of the scalar ``quantity(positions, u6, occupancies)``.

        ``sigma^2 = GooF^2 g^T A^-1 g``: ``g^T`` times :meth:`parameter_covariance` times ``g``
        when ``covariance`` is given, or for a model ``has_normal_matrix`` accepts and at most
        ``max_parameters`` parameters, otherwise conjugate gradients on ``normal_matvec`` (the
        parameters have unit curvature after the preconditioner's update). CG started from zero
        approaches ``g^T A^-1 g`` from below, so an esd whose CG has not reached ``tol`` within
        ``max_iter`` iterations is not returned, and a warning gives the residual.

        Args:
            quantity: Scalar function of the positions, ``U`` and occupancies.
            covariance: :meth:`parameter_covariance` of the current parameters, if already formed.
            tol: Relative residual at which CG stops.
            max_iter: Maximum number of CG iterations.
            max_parameters: Largest number of refined parameters for which the covariance is
                formed; more, or a model without a normal matrix, take CG.

        Returns:
            The standard uncertainty; NaN when ``quantity`` depends on a parameter the data do
            not determine (:meth:`parameter_covariance`), ``None`` when CG has not converged.
        """
        p = self.params
        model = p.unpack()
        (g,) = torch.autograd.grad(quantity(model.x, model.u, model.occ), p.p)
        if covariance is None and self.has_normal_matrix and p.layout.n <= max_parameters:
            covariance = self.parameter_covariance(max_parameters)
        if covariance is not None:
            return float(_row_variances(g[None].to(covariance.dtype), covariance)[0].sqrt())

        null = self.origin_null()

        def project(v: Tensor) -> Tensor:
            return v - null @ (null.T @ v)

        g = project(g)
        y = torch.zeros_like(g)
        res = g.clone()
        d = res.clone()
        rr = res @ res
        g_norm = float(torch.sqrt(rr))
        for _ in range(max_iter):
            ad = project(self.normal_matvec(d))
            alpha = rr / (d @ ad)
            y = y + alpha * d
            res = res - alpha * ad
            rr_new = res @ res
            if float(torch.sqrt(rr_new)) < tol * g_norm:
                break
            d = res + (rr_new / rr) * d
            rr = rr_new
        else:
            log.warning(
                f"no esd: conjugate gradients stopped at {max_iter} iterations with a "
                f"relative residual of {float(torch.sqrt(rr)) / g_norm:.2g}, above {tol:g}"
            )
            return None
        return float(self.objective.fit().goof * torch.sqrt(g @ y))

    def swat_esd(
        self,
        *,
        covariance: Tensor | None = None,
        tol: float = 1e-6,
        max_iter: int = 500,
    ) -> tuple[float | None, float | None]:
        """Standard uncertainties of the diffuse solvent ``g`` and ``U``, as :meth:`esd`.

        Args:
            covariance: :meth:`parameter_covariance` of the current parameters, if already formed.
            tol: Relative residual at which CG stops.
            max_iter: Maximum number of CG iterations.

        Returns:
            ``(esd of g, esd of U)``; ``None`` for a parameter held at its bound
            (``RefinementParameters.swat_at_bound``) or whose CG has not converged.
        """
        p = self.params
        g, u = (
            None
            if held
            else self.esd(
                lambda x, u, o, k=k: p.swat[k], covariance=covariance, tol=tol, max_iter=max_iter
            )
            for k, held in enumerate(p.swat_at_bound())
        )
        return g, u

    def parameter_covariance(self, max_parameters: int = 3000) -> torch.Tensor:
        """``GooF^2 A^-1`` in the (scaled) parameters, the full-matrix covariance.

        ``A`` is :meth:`normal_matrix` when ``has_normal_matrix``, else built column by column
        from ``normal_matvec``. The directions a special position fixes
        (``RefinementParameters.site_null``), in a polar space group the common shift along the
        polar axis (``origin_null``), and the global parameters held at a bound
        (``RefinementParameters.held``) are removed from the covariance, which stays finite for
        every atom's own coordinate. ``A`` is then factored with unit diagonal; a parameter with
        a share in a remaining null direction (an eigenvalue below the rounding of its
        precision), which the data do not determine, has a NaN variance and no covariance with
        the others, and a warning names it.

        Args:
            max_parameters: Largest number of refined parameters accepted.

        Returns:
            The covariance, ``(n_parameters, n_parameters)``.

        Raises:
            ValueError: More than ``max_parameters`` parameters are refined.
        """
        p = self.params
        n = p.layout.n
        if n > max_parameters:
            raise ValueError(f"{n} parameters > max_parameters={max_parameters}: use esd()")
        dtype, dev = p.p.dtype, p.p.device
        if self.has_normal_matrix:
            a = self.normal_matrix()
            null = self.origin_null(a)
        else:
            resp = self.objective.density_response
            if resp is not None:
                with torch.no_grad():
                    model = p.unpack()
                    jac = resp.jacobian(
                        model.x.cpu().numpy(),
                        u_matrix(model.u).cpu().numpy(),
                        model.occ.cpu().numpy(),
                    )
                self._density_jacobian = torch.as_tensor(jac, device=dev)
                self._dfc = self._kfc2_dfc()
            columns = []
            try:
                for j in range(n):
                    e = torch.zeros(n, dtype=dtype, device=dev)
                    e[j] = 1.0
                    columns.append(self.normal_matvec(e))
                null = self.origin_null()
            finally:
                self._density_jacobian = None
                self._dfc = None
            a = torch.stack(columns, dim=1)
        a = (a + a.T).mul_(0.5)
        dtype = a.dtype
        held = torch.nonzero(p.held())[:, 0]
        bounds = torch.zeros((n, len(held)), dtype=dtype, device=dev)
        bounds[held, torch.arange(len(held), device=dev)] = 1
        known = torch.cat(
            [p.site_null.to(dtype) / p.scale[:, None].to(dtype), null.to(dtype), bounds], dim=1
        )
        q = torch.linalg.qr(known).Q

        def project(m: Tensor) -> Tensor:
            mq = m @ q
            return m - mq @ q.T - q @ mq.T + q @ (q.T @ mq) @ q.T

        a = project(a) + a.diagonal().mean() * (q @ q.T)
        d = a.diagonal().clamp(min=0).sqrt()
        inv_d = torch.where(d > 0, 1 / d.clamp(min=1e-300), torch.zeros_like(d))
        lam, v = torch.linalg.eigh(a * inv_d[:, None] * inv_d[None, :])
        del a
        eps = torch.finfo(p.precision.dtype).eps
        kept = lam > n**0.5 * eps * lam[-1]
        undetermined = torch.nonzero((v[:, ~kept] ** 2).sum(1) > 1e-6)[:, 0]
        v = v[:, kept]
        cov = project(inv_d[:, None] * ((v / lam[kept]) @ v.T) * inv_d[None, :])
        cov *= self.objective.fit().goof ** 2
        if len(undetermined):
            cov[undetermined] = 0
            cov[:, undetermined] = 0
            cov[undetermined, undetermined] = torch.nan
            log.warning(
                "not determined by the data, without standard uncertainty: "
                + ", ".join(p.parameter_label(int(i)) for i in undetermined)
            )
        return cov

    def shift_over_su(
        self,
        before: Tensor,
        covariance: Tensor | None = None,
        max_parameters: int = 3000,
    ) -> tuple[float, int]:
        """The largest shift of a position or displacement parameter over its standard uncertainty.

        The shift of a parameter is its value now minus its value in ``before``; the standard
        uncertainty comes from the covariance. Only the refined coordinates and
        displacement parameters count, and of those not the ones a special position or the
        floating origin fixes (a variance below ``1e-9`` of the largest) or the data do not
        determine (a NaN variance).

        Args:
            before: The values of the parameters
                (``RefinementParameters.values``) to measure the shifts from.
            covariance: :meth:`parameter_covariance` of the current parameters; computed when
                not given.
            max_parameters: Forwarded to :meth:`parameter_covariance` when it is computed.

        Returns:
            The largest ratio and the index of its parameter in the parameter vector.
        """
        p = self.params
        if covariance is None:
            covariance = self.parameter_covariance(max_parameters)
        variance = covariance.diagonal().nan_to_num(nan=0.0)
        with torch.no_grad():
            shift = (p.values() - before).abs()
            su = p.scale * variance.clamp(min=0).sqrt()
            ratio = torch.where(variance > 1e-9 * variance.max(), shift / su, torch.zeros_like(su))
            counted = torch.zeros_like(ratio, dtype=torch.bool)
            for name in ("x", "u", "iso"):
                counted[p.layout[name]] = True
            i = int(torch.where(counted, ratio, torch.zeros_like(ratio)).argmax())
        return float(ratio[i]), i

    def propagate(
        self,
        quantity: Callable[[Tensor], Tensor],
        covariance: Tensor,
        rows: int = PROPAGATE_ROWS,
    ) -> Tensor:
        """Standard uncertainties of functions of the parameters: ``sqrt(J C J^T)``.

        The Jacobian of ``quantity`` by reverse mode, ``rows`` rows at a time, so that its size
        does not grow with the square of the number of atoms.

        Args:
            quantity: A function of the parameter vector
                (``RefinementParameters.p``, through
                ``RefinementParameters.unpack``) that returns a vector of ``m`` values.
            covariance: :meth:`parameter_covariance`.
            rows: Values whose Jacobian rows are held at once.

        Returns:
            The standard uncertainty of each value, ``(m,)``; NaN for a value that depends on a
            parameter the data do not determine.
        """
        v = self.params.p.detach()
        variances = [
            _row_variances(
                torch.func.jacrev(lambda w, s=start: quantity(w)[s : s + rows])(v), covariance
            )
            for start in range(0, quantity(v).numel(), rows)
        ]
        return torch.cat(variances).clamp(min=0).sqrt()

    def position_covariance(self, covariance: Tensor) -> Tensor:
        """The covariance of the Cartesian coordinates of the atoms.

        Args:
            covariance: :meth:`parameter_covariance`.

        Returns:
            ``(3 n, 3 n)``, the coordinates of an atom after one another.
        """
        p = self.params
        jacobian = torch.func.jacrev(lambda v: p.unpack(v).x.reshape(-1))(p.p.detach())
        half = torch.sparse.mm(jacobian.to_sparse(), covariance)  # J C, which C J^T transposes
        return torch.sparse.mm(jacobian.to_sparse(), half.T)

    def site_uncertainties(
        self,
        max_parameters: int = 3000,
        covariance: torch.Tensor | None = None,
    ) -> dict[str, np.ndarray]:
        """Standard uncertainties of the atom sites and of the twin fractions.

        The fractional coordinates, the CIF ``U^ij``, ``U_eq`` and the occupancies of the sites,
        and the fractions of the twin components, the first one ``1 - sum(BASF)`` (a model without
        ``TWIN`` has one component of fraction 1). Full matrix (:meth:`parameter_covariance`);
        zero for what is not refined, NaN for what depends on a parameter the data do not
        determine. A riding atom inherits its pivot's position and ``U`` (SHELXL does not report
        them); an atom of a rigid group has those of the group's position and rotation, as SHELXL
        reports them for its atoms other than hydrogen. ``U^ij`` order: U11 U22 U33 U23 U13 U12.

        Args:
            max_parameters: Forwarded to :meth:`parameter_covariance`.
            covariance: A previously computed :meth:`parameter_covariance`, reused instead of
                recomputing it.

        Returns:
            ``{"frac": (n, 3), "u_cif": (n, 6), "u_eq": (n,), "occupancy": (n,),
            "twin": (n_components,)}``.
        """
        p = self.params
        cov = self.parameter_covariance(max_parameters) if covariance is None else covariance
        cell = p.structure.cell
        inv = torch.tensor(cell.inverse, dtype=cov.dtype, device=cov.device)
        m_inv = torch.tensor(cell.adp_inverse, dtype=cov.dtype, device=cov.device)
        idx = ([0, 1, 2, 1, 0, 0], [0, 1, 2, 2, 2, 1])

        def outputs(v: Tensor) -> Tensor:
            model = p.unpack(v)
            u_cif = m_inv @ u_matrix(model.u) @ m_inv.T
            return torch.cat(
                [
                    (model.x @ inv).reshape(-1),
                    u_cif[:, idx[0], idx[1]].reshape(-1),
                    model.u[:, :3].sum(1) / 3,
                    model.occ,
                    1 - model.basf.sum().reshape(1),
                    model.basf,
                ]
            )

        su = self.propagate(outputs, cov).cpu().numpy()
        n = p.n_atoms
        return {
            "frac": su[: 3 * n].reshape(n, 3),
            "u_cif": su[3 * n : 9 * n].reshape(n, 6),
            "u_eq": su[9 * n : 10 * n],
            "occupancy": su[10 * n : 11 * n],
            "twin": su[11 * n :],
        }


def friedel_multiplicity(structure: Structure, hkl: np.ndarray) -> np.ndarray:
    """How many reflections of ``hkl`` ``(n, 3)`` form each one's Friedel pair.

    Args:
        structure: Model to read the space-group operations from.
        hkl: Miller indices, ``(n, 3)``, one per distinct reflection of the point group.

    Returns:
        ``2`` for a reflection whose Friedel opposite (not symmetry-equivalent to it) is also in
        the list, otherwise ``1``; all ones in a centrosymmetric structure or when Friedel
        opposites are merged.
    """
    own = structure.operations.orbit_key(hkl)
    mate = structure.operations.orbit_key(-np.asarray(hkl))
    return np.where((mate != own) & np.isin(mate, own), 2.0, 1.0)
