"""The refinement objective: weights, restraint losses, the density-response linear term.

:class:`Objective` computes the SHELX-weighted least-squares data term plus restraints
(``formfactory.refine.engine.refinement.terms.Term``: ``DFIX``/``DANG``/``SADI``/``FLAT``, global
``RIGU``/``DELU``/``ISOR``/``SIMU``; ``SUMP`` on the free variables) and the
density-response linear term that
``formfactory.refine.engine.refinement.lbfgs.refine`` sets once per macrocycle, and reports the
agreement of the model with the data (:class:`Fit`).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch

from formfactory.core.errors import UnsupportedModel
from formfactory.refine.engine.refinement.specs import Exact, RestraintSpec
from formfactory.refine.engine.refinement.terms import adp_terms, geometry_terms
from formfactory.refine.parameters import Model, u_matrix

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.core.device import Comm
    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.engine.refinement.parameters import RefinementParameters


#: share of the refitted weights in a refresh after the first (the rest is the previous weights)
WEIGHT_BLEND = 0.3


@dataclass
class Fit:
    """Agreement of the current model."""

    R1: float  # F_o > 4 sigma(F_o)
    R1_all: float
    wR2: float
    goof: float
    n_refl: int
    history: list[dict] = field(default_factory=list)
    #: on the reflections held out of the objective (Engine free=); None if none is observed
    R1_free: float | None = None
    wR2_free: float | None = None
    #: the values of the parameters at the start of the last macrocycle, which its shifts are
    #: measured from; set by ``formfactory.refine.engine.refinement.lbfgs.refine``
    cycle_start: Tensor | None = None


class LinearTerm(NamedTuple):
    """The density-response term ``v . (x - x0) + prox |x - x0|^2 / 2`` of the objective.

    The proximal part vanishes at the fixed point ``x = x0`` and keeps a macrocycle from running
    along ``-v`` where the data barely hold an atom.

    Attributes:
        v: The gradient of the density response, ``(n_atoms, 3)``.
        x0: The positions it was evaluated at, ``(n_atoms, 3)``.
        prox: The weight of the proximal part.
    """

    v: Tensor
    x0: Tensor
    prox: float


class Objective:
    """Weights, restraint losses and the least-squares objective.

    Over a kernel that holds one rank's share of the reflections, everything that adds up over
    the reflections (the objective and its gradient, the agreement indices, the scale fit) is
    summed across the ranks, so that every rank sees the numbers of one process holding all of
    them. The restraints do not depend on a reflection: rank 0 keeps them.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        weight: SHELX ``WGHT a b``; that of ``params.problem`` (its own ``WGHT`` card, or SHELX
            defaults) when omitted.
        restraints: The restraints
            (:class:`~formfactory.refine.engine.refinement.specs.RestraintSpec`); those of
            ``params.problem`` when omitted.
        free: Boolean mask (per reflection) held out of the objective for cross-validation.
        exact: The exact-gradient density term
            (:class:`~formfactory.refine.engine.refinement.specs.Exact`); none when omitted.

    Attributes:
        terms: The restraints, one ``formfactory.refine.engine.refinement.terms.Term`` per kind
            (and size); empty on every rank but 0.
        adp_cards: The ``RIGU``/``DELU``/``ISOR`` esds read from the instructions.

    Raises:
        ValueError: The ``scaling`` of the restraints is not ``"goof"`` or ``"none"``.
        UnsupportedModel: A ``free`` mask over a kernel that is split across ranks.
    """

    def __init__(
        self,
        params: RefinementParameters,
        kernel: Kernel,
        *,
        weight: tuple[float, float] | None = None,
        restraints: RestraintSpec | None = None,
        free: np.ndarray | None = None,
        exact: Exact | None = None,
    ) -> None:
        restraints = restraints or RestraintSpec()
        exact = exact or Exact()
        self.params = params
        self.kernel = kernel
        if restraints.scaling not in ("goof", "none"):
            raise ValueError(f"scaling must be 'goof' or 'none', not {restraints.scaling!r}")
        # SHELXL adds the restraints to the data term multiplied by the mean weighted squared
        # residual of the data, sum w dF^2 / n, of the current cycle, so that the restraint esds
        # act as absolute uncertainties; "none": raw sum
        self.restraint_scaling = restraints.scaling
        self.restraint_scale = 1.0
        # normal_matvec (and esd) then include the density columns of the Jacobian,
        # J = J_frozen + J_density; refine() turns it into the linear term below at the start of
        # every macrocycle
        self.density_response = exact.response
        # proximal esd (A) on each macrocycle's move under density_response
        self.exact_prox = exact.prox
        #: The density-response term, set by ``update_density_response``
        self.linear_term: LinearTerm | None = None
        # cross-validation: reflections (bool per data row) given zero weight in the objective
        # and every least-squares quantity; fit() reports R1/wR2 on them separately
        self.free_refl = None if free is None else np.asarray(free, dtype=bool)
        if self.free_refl is not None and self.comm.world > 1:
            raise UnsupportedModel(
                "sharded objectives do not yet support a free (cross-validation) reflection mask"
            )
        self.weight_ab = weight if weight is not None else params.problem.weight

        # global RIGU / ISOR on the anisotropic atoms (SHELXL: all non-H atoms), in their global
        # numeric form only (RIGU/ISOR s1 s2), the one the problem accepts; adp=False skips them
        self.adp_cards = params.problem.adp if restraints.adp else {}
        geometry = params.problem.geometry if restraints.geometry is None else restraints.geometry
        self.terms = geometry_terms(list(geometry), params.device)
        if restraints.adp:
            self.terms += adp_terms(params, self.adp_cards)
        if not self.comm.is_root:  # no restraint depends on a reflection: one rank counts them
            self.terms = []

        #: The data weights of the objective, zero on the free set
        self.weights: Tensor
        #: The data weights of every reflection, the free set's included
        self.weights_all: Tensor
        self.fit_scale()
        self.refresh_weights()

    @property
    def comm(self) -> Comm:
        """The ranks that share the reflections, the kernel's."""
        return self.kernel.comm

    def refresh_weights(self, damp: bool = False) -> None:
        """SHELX ``w = 1 / (sigma^2 + (aP)^2 + bP)``, ``P = (max(F_o^2, 0) + 2 F_c^2) / 3``.

        Computed as SHELXL evaluates them: on the absolute scale, with ``F_o^2`` and sigma
        corrected for extinction (``F_o^2 / (k e)``, ``e`` the extinction factor of ``F_c^2``)
        and ``F_c^2`` free of it. In the units of the data, ``w = 1 / (sigma^2 + (aP)^2 +
        b k e P)`` with ``P = (max(F_o^2, 0) + 2 k e F_c^2) / 3`` (the ``b`` term is not scale
        invariant).
        A damped refresh keeps ``1 - WEIGHT_BLEND`` of the previous weights, which stops the
        weights from running away from a model whose GooF is far from 1 when they are refitted
        between minimisations. The restraint scale is then ``sum w (F_o^2 - k F_c^2)^2 / n`` over
        the ``n`` reflections of the work set (``GooF^2 (n - p) / n``, ``fit``) at the weights
        just set, for ``restraint_scaling`` of ``"goof"``.

        Args:
            damp: Blend the refitted weights with the previous ones; ``False`` sets the refitted
                weights, as the agreement indices and the uncertainties need them.
        """
        p = self.params
        with torch.no_grad():
            fc2, eps, kfc2 = self.kernel.intensities_all()
            k = torch.exp(p.log_k)
            weights = self._shelx_weights(k * eps * fc2, k * eps)
            if damp:
                weights = WEIGHT_BLEND * weights + (1 - WEIGHT_BLEND) * self.weights_all
            self.weights_all = weights
            self.weights = self._without_free(weights)
            if self.restraint_scaling == "goof":
                fit = self._fit(kfc2, eps)
                self.restraint_scale = (
                    fit.goof**2 * max(fit.n_refl - p.n_parameters, 1) / fit.n_refl
                )

    def _shelx_weights(self, kfc2: Tensor, ke: Tensor) -> Tensor:
        """``1 / (sigma^2 + (aP)^2 + b k e P)`` for ``kfc2``, ``k e F_c^2``, and ``ke``, ``k e``."""
        a, b = self.weight_ab
        prob = (torch.clamp(self.kernel.fo2, min=0) + 2 * kfc2) / 3
        return 1.0 / (self.kernel.sig**2 + (a * prob) ** 2 + b * ke * prob)

    def _without_free(self, weights: Tensor) -> Tensor:
        """``weights`` with the held-out (cross-validation) reflections at zero."""
        if self.free_refl is None:
            return weights
        return weights * torch.as_tensor(
            ~self.free_refl, dtype=weights.dtype, device=weights.device
        )

    def fit_scale(self) -> None:
        """Set the overall scale ``k`` to its least-squares value at the current geometry."""
        p, kern = self.params, self.kernel
        with torch.no_grad():
            fc2, eps, _ = kern.intensities_all()
            fc2 = eps * fc2
            work = self._without_free(torch.ones_like(fc2))
            sums = torch.stack([(work * kern.fo2 * fc2).sum(), (work * fc2 * fc2).sum()])
            self.comm.sum_(sums)
            k = sums[0] / sums[1]
            for _ in range(10):  # least squares with the SHELX weights at the current scale
                w = self._without_free(self._shelx_weights(k * fc2, k * eps))
                sums = torch.stack([(w * kern.fo2 * fc2).sum(), (w * fc2 * fc2).sum()])
                self.comm.sum_(sums)
                k = sums[0] / sums[1]
            p.set_log_scale(float(torch.log(k)))

    def sump_loss(self, model: Model) -> torch.Tensor:
        """Sum of squared ``SUMP`` deviations in units of their standard uncertainty.

        Args:
            model: The parameters of the structure.

        Returns:
            The scalar loss.
        """
        dev = self.params.sump_deviations(model.fv)
        return (dev**2).sum() if self.comm.is_root else dev.sum() * 0

    def restraint_penalty(self, model: Model) -> torch.Tensor:
        """The unscaled restraint loss: the :attr:`terms` and ``SUMP``.

        Args:
            model: The parameters of the structure.

        Returns:
            The scalar loss.
        """
        loss = model.x.sum() * 0.0
        for term in self.terms:
            loss = loss + term.loss(model.x, model.u, self.params.lattice_shift)
        return loss + self.sump_loss(model)

    def n_restraints(self) -> int:
        """The number of restraints of the current model, as SHELXL counts them.

        Returns:
            The restraints of the :attr:`terms` (``Term.count``) and one for each ``SUMP``.
        """
        with torch.no_grad():
            model = self.params.unpack()
            return len(self.params.sump) + sum(
                term.count(model.x, model.u, self.params.lattice_shift) for term in self.terms
            )

    def objective(self, backward: bool = True) -> float:
        """``sum w (F_o^2 - k F_c^2)^2 + s * restraints``.

        ``s = restraint_scale``, the mean weighted squared residual of the data at the last weight
        refresh, as SHELXL. The chunks are differentiated one at a time, so memory is bounded by
        one chunk. Over several ranks, the value and the gradients are the sums of the ranks'.

        Args:
            backward: Whether gradients accumulate on the parameters.

        Returns:
            The objective value.
        """
        p, kern = self.params, self.kernel
        weights = self.weights
        # summed on the device, read on the host once
        total = torch.zeros((), dtype=torch.float64, device=p.device)
        model = p.unpack()
        if backward:
            # each chunk differentiates into detached copies of the model, which one backward
            # through the parametrisation then continues
            leaf = Model(*(t.detach().requires_grad_(t.requires_grad) for t in model))
            for window, resid in kern.residuals(leaf):
                loss = (weights[window] * resid * resid).sum()
                loss.backward()
                total = total + loss.detach()
            pairs = [(a, b.grad) for a, b in zip(model, leaf, strict=True) if b.grad is not None]
            if pairs:
                torch.autograd.backward([a for a, _ in pairs], [g for _, g in pairs])
        else:
            with torch.no_grad():
                for window, resid in kern.residuals(model):
                    total = total + (weights[window] * resid * resid).sum()
        with torch.set_grad_enabled(backward):
            model = p.unpack()
            rest = self.restraint_scale * self.restraint_penalty(model)
            if self.linear_term is not None:
                v, x0, prox = self.linear_term
                rest = rest + (v * (model.x - x0)).sum()
                rest = rest + 0.5 * prox * ((model.x - x0) ** 2).sum()
            if backward and rest.requires_grad:
                rest.backward()
            total = total + rest.detach()
        if backward:
            assert p.p.grad is not None  # the data term has been backpropagated
            self.comm.sum_(p.p.grad)
        self.comm.sum_(total)
        return float(total)

    def fit(self) -> Fit:
        """R1 (``F_o > 4 sigma(F_o)``, i.e. ``F_o^2 > 2 sigma(F_o^2)``), R1(all), wR2, GooF.

        With extinction, R1 compares F_o corrected for it with F_c free of it, as SHELXL reports
        R1 (wR2 and GooF compare F_o^2 with the attenuated F_c^2 either way). A negative F_c^2 (a
        twin fraction below zero) counts as F_c = 0 in R1, as SHELXL writes it to the ``.fcf``.

        Returns:
            The agreement indices, with the free-set ones when a free set is held out.
        """
        with torch.no_grad():
            _, eps, kfc2 = self.kernel.intensities_all()
            return self._fit(kfc2, eps)

    def _fit(self, kfc2: Tensor, eps: Tensor) -> Fit:
        """``fit`` of the current model from its ``k F_c*^2`` and extinction factor."""
        p, kern = self.params, self.kernel
        with torch.no_grad():
            fo2, sig, w = kern.fo2, kern.sig, self.weights
            fo2_r, kfc2_r = fo2 / eps, kfc2 / eps
            fo = torch.sqrt(torch.clamp(fo2_r, min=0))
            dfo = torch.abs(fo - torch.sqrt(torch.clamp(kfc2_r, min=0)))
            obs = fo2 > 2 * sig
            work = (
                torch.ones_like(obs)
                if self.free_refl is None
                else torch.as_tensor(~self.free_refl, device=obs.device)
            )
            sums = torch.stack(
                [
                    dfo[obs & work].sum(),
                    fo[obs & work].sum(),
                    dfo[work].sum(),
                    fo[work].sum(),
                    (w * (fo2 - kfc2) ** 2).sum(),
                    (w * fo2**2).sum(),
                    work.sum().double(),
                ]
            )
            self.comm.sum_(sums)
            n_work = int(sums[6])
            fit = Fit(
                R1=float(sums[0] / sums[1]),
                R1_all=float(sums[2] / sums[3]),
                wR2=float(torch.sqrt(sums[4] / sums[5])),
                goof=float(torch.sqrt(sums[4] / max(n_work - p.n_parameters, 1))),
                n_refl=n_work,
            )
            if self.free_refl is not None and (~work).any():
                free, wf = ~work, self.weights_all
                if (obs & free).any():
                    fit.R1_free = float(dfo[obs & free].sum() / fo[obs & free].sum())
                fit.wR2_free = float(
                    torch.sqrt(
                        (wf[free] * (fo2 - kfc2)[free] ** 2).sum()
                        / (wf[free] * fo2[free] ** 2).sum()
                    )
                )
            return fit

    def reflection_table(self) -> dict[str, np.ndarray]:
        """Per-reflection comparison, as SHELXL's ``.fcf`` and disagreeable-reflection list see it.

        Arrays: ``hkl``, ``d`` (Å), ``fo2`` and ``sigma`` as measured, ``fc2`` on the same scale
        (extinction applied), ``extinction`` (the factor ``fc2`` carries, 1 without ``EXTI``),
        ``weight``, ``observed`` (``F_o^2 > 2 sigma``), ``work`` (not in the free set) and
        ``delta`` = ``(F_o^2 - F_c^2) / sigma``; plus the scalars ``scale``
        (``k``), ``n_parameters`` and ``weight_ab`` (the WGHT ``a, b`` in use).

        Returns:
            The arrays and scalars above, by name.
        """
        p, kern = self.params, self.kernel
        with torch.no_grad():
            _, extinction, fc2 = (t.cpu().numpy() for t in kern.intensities_all())
            fo2, sig = kern.fo2.cpu().numpy(), kern.sig.cpu().numpy()
            weight = self.weights_all.cpu().numpy()
        hkl = np.asarray(kern.data.hkl, dtype=int)
        d = 2 * np.pi / np.linalg.norm(kern.images.q[0], axis=1)
        work = (
            np.ones(len(fo2), dtype=bool)
            if self.free_refl is None
            else ~np.asarray(self.free_refl, dtype=bool)
        )
        return {
            "hkl": hkl,
            "d": d,
            "fo2": fo2,
            "sigma": sig,
            "fc2": fc2,
            "extinction": extinction,
            "weight": weight,
            "observed": fo2 > 2 * sig,
            "work": work,
            "delta": (fo2 - fc2) / np.where(sig > 0, sig, np.inf),
            "scale": np.float64(torch.exp(p.log_k).item()),
            "n_parameters": np.int64(p.n_parameters),
            "weight_ab": np.asarray(self.weight_ab, dtype=float),
        }

    def release_restraints(self, atoms: np.ndarray) -> int:
        """Drop every restraint that binds only atoms of a set.

        Covers DFIX/DANG/SADI (a SADI loses the pairs inside the set), FLAT, RIGU, DELU and SIMU
        pairs and ISOR atoms. Used to refine the well-ordered part of a high-resolution protein
        against the data alone while the rest stays restrained.

        Args:
            atoms: Indices of the atoms to release.

        Returns:
            The number of terms removed.
        """
        free = torch.zeros(self.params.n_atoms, dtype=torch.bool, device=self.params.device)
        free[torch.as_tensor(np.asarray(atoms, dtype=np.int64), device=free.device)] = True
        kept, removed = [], 0
        for term in self.terms:
            rest, n = term.release(free)
            kept += rest
            removed += n
        self.terms = kept
        return removed

    def update_density_response(self) -> None:
        """Evaluate ``density_response`` at the current geometry and set ``linear_term``."""
        p = self.params
        assert self.density_response is not None  # only called when refine() found one set
        with torch.no_grad():
            model = p.unpack()
            x = model.x.clone()
            u = u_matrix(model.u)
            occ = model.occ.cpu().numpy()
        cot = self.kernel.fc_cotangent(self.weights)
        v = self.density_response.gradient(x.cpu().numpy(), u.cpu().numpy(), cot, occ)
        self.linear_term = LinearTerm(
            torch.as_tensor(v, dtype=x.dtype, device=x.device),
            x,
            self.restraint_scale / self.exact_prox**2,
        )
