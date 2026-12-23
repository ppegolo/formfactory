"""Least-squares refinement of a SHELX model on the GPU, sized for proteins.

The form factors of the reflections and their symmetry images are tabulated once per macrocycle;
the least squares is matrix-free, over reflection chunks (L-BFGS on autograd gradients).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import torch

from formfactory.core.device import Precision
from formfactory.refine.refined import RefinedModel

from .kernel import Kernel
from .lbfgs import refine as lbfgs_refine
from .objective import Fit, Objective
from .parameters import RefinementParameters
from .preconditioner import Preconditioner
from .specs import Exact, RestraintSpec, SolventSpec, TableSpec
from .uncertainties import Uncertainties

if TYPE_CHECKING:
    from formfactory.core.device import Comm
    from formfactory.formfactors.scattering.provider import FormFactorSource
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.structure import Structure


class Engine:
    """Structure factors, objective and refinement of one model against one data set.

    A coordinator over ``parameters``, ``kernel``, ``loss``, ``preconditioner`` and
    ``uncertainties``, each of which depends only on the ones before it. It keeps the run verbs and
    what combines collaborators; everything else is read off the collaborator, as
    ``engine.parameters.positions()`` or ``engine.loss.fit()``. A model the engine cannot refine
    has been refused by :meth:`RefinementProblem.of
    <formfactory.refine.engine.refinement.problem.RefinementProblem.of>`, and a run whose options
    do not go with it (``TWIN`` with the exact density response) by
    :func:`~formfactory.refine.compatibility.check`; construction raises ``UnsupportedModel`` for a
    wavelength too long for the data.

    Args:
        problem: The model to refine, with whether its ``SWAT`` pair is refined, which riding
            hydrogens refine their own position and how riders are placed.
        data: The reflections to refine against.
        form_factors: Form-factor provider, tabulated once at construction.
        device: Torch device; ``"auto"`` is a GPU if there is one.
        chunk: Reflections per structure-factor evaluation chunk; a default sized to a fixed
            memory budget, smaller on a CPU, when omitted.
        weight: SHELX ``WGHT a b``; read from ``structure`` (or SHELX defaults) when omitted.
        restraints: The restraints of the objective; those of ``problem`` when omitted.
        solvent: The bounds of the ``SWAT`` pair and the ``.fab`` mask; no mask when omitted.
        precision: The :class:`~formfactory.core.device.Precision` of the structure factors.
        free: Boolean mask (per reflection) held out of the objective for cross-validation.
        exact: The exact-gradient density term; none when omitted.
        shelxl_friedel_esd: Count a Friedel pair once in the normal matrix of the esds, as
            SHELXL does.
        table: Where the form-factor table is kept and in what precision.
        max_u: Ceiling on the principal values of the displacement parameters, Å^2, as SHELXL
            holds ``U_iso`` at 2 at most; ``None``: no ceiling.
        comm: The ranks that split the reflections, each holding its share of the table; one
            rank holding all of them when omitted. Every rank builds the same engine and takes
            the same calls, and :meth:`formfactory.refine.engine.refinement.core.Engine.unshard`
            gives rank 0 the whole data set.
    """

    def __init__(
        self,
        problem: RefinementProblem,
        data: Reflections,
        form_factors: FormFactorSource,
        *,
        device: str = "auto",
        chunk: int | None = None,
        weight: tuple[float, float] | None = None,
        restraints: RestraintSpec | None = None,
        solvent: SolventSpec | None = None,
        precision: Precision = Precision.SINGLE,
        free: np.ndarray | None = None,
        exact: Exact | None = None,
        shelxl_friedel_esd: bool = True,
        table: TableSpec | None = None,
        max_u: float | None = 2.0,
        comm: Comm | None = None,
    ) -> None:
        solvent = solvent or SolventSpec()
        exact = exact or Exact()
        self.parameters = RefinementParameters(
            problem,
            device=device,
            precision=precision,
            swat_bounds=solvent.bounds,
            max_u=max_u,
        )
        self.kernel = Kernel(
            problem.structure,
            data,
            form_factors,
            self.parameters,
            chunk=chunk,
            table=table,
            solvent=solvent,
            comm=comm,
        )
        self.loss = Objective(
            self.parameters,
            self.kernel,
            weight=weight,
            restraints=restraints,
            free=free,
            exact=exact,
        )
        self.preconditioner = Preconditioner(self.parameters, self.kernel, self.loss)
        self.uncertainties = Uncertainties(
            self.parameters,
            self.kernel,
            self.loss,
            shelxl_friedel_pairs=shelxl_friedel_esd,
        )

    def unshard(self, form_factors: FormFactorSource) -> None:
        """Give rank 0 the whole data set, for what needs every reflection (maps, tables, esds).

        Collective: every rank takes part in gathering the weights. Rank 0 then
        tabulates ``form_factors`` over all the reflections and leaves its communicator, so that
        its engine continues as one process; the other ranks are not changed and have nothing
        more to compute. Nothing happens for one rank.

        Args:
            form_factors: The provider the table was tabulated from.
        """
        comm = self.kernel.comm
        if comm.world == 1:
            return
        weights = comm.all_gather(self.loss.weights)
        self.kernel.unshard(form_factors)
        if comm.is_root:
            self.loss.weights = self.loss.weights_all = weights

    def snapshot(self) -> RefinedModel:
        """The refined model as arrays.

        Returns:
            The refined model.
        """
        p = self.parameters
        frac, u_cart = p.refined()
        with torch.no_grad():
            occupancy = p.occupancies().cpu().numpy()
        return RefinedModel(
            p.structure,
            frac,
            u_cart,
            occupancy,
            riding=tuple(int(i) for i in p.ride),
            n_parameters=p.n_parameters,
            n_restraints=self.loss.n_restraints(),
            weight_ab=self.loss.weight_ab,
            osf=float(np.sqrt(np.exp(float(p.log_k.detach())))),
            exti=self.exti,
            free_variables=p.free_variable_values(),
            swat=self.swat,
            basf=None if self.basf is None else tuple(self.basf),
        )

    @property
    def structure(self) -> Structure:
        """The SHELX model being refined."""
        return self.parameters.structure

    @property
    def problem(self) -> RefinementProblem:
        """The model being refined with what its instructions add to it."""
        return self.parameters.problem

    @property
    def exti(self) -> float | None:
        """The ``EXTI`` extinction parameter, ``None`` without an extinction correction."""
        return float(self.parameters.exti.detach()) if self.parameters.has_exti else None

    @property
    def basf(self) -> list[float] | None:
        """Twin fractions of the components after the first, ``None`` for an untwinned model."""
        if not self.parameters.has_twin:
            return None
        return [float(v) for v in self.parameters.basf.detach()]

    @property
    def swat(self) -> tuple[float, float] | None:
        """Diffuse-solvent ``(g, U)`` (``solvent="swat"``), ``None`` otherwise."""
        if not self.parameters.has_swat:
            return None
        g, u = self.parameters.swat.detach()
        return float(g), float(u)

    def fc(self) -> np.ndarray:
        """Complex ``F_c`` of every reflection at the current model.

        The atomic sum with the ``.fab`` term, the bulk-solvent term and the ``SWAT`` factor; no
        twin components, extinction or overall scale.

        Returns:
            Complex structure factors, ``(n_refl,)``, on the host.
        """
        return self.kernel.fc_all().cpu().numpy()

    def fc2(self) -> np.ndarray:
        """``|F_c|^2`` of every reflection at the current model, twin components included.

        Without extinction or overall scale.

        Returns:
            ``|F_c|^2``, ``(n_refl,)``, on the host.
        """
        with torch.no_grad():
            return self.kernel.fc2_all().cpu().numpy()

    def statistics(self, form_factors: FormFactorSource | None = None) -> Fit:
        """R1, R1(all), wR2, GooF of the current model, without a refinement step.

        The overall scale is fitted first, as a refinement's first macrocycle sees it.

        Args:
            form_factors: Tabulated first when given; otherwise the loaded table is used.

        Returns:
            The agreement indices.
        """
        if form_factors is not None:
            self.kernel.set_form_factors(form_factors)
        self.loss.fit_scale()
        self.loss.refresh_weights(damp=False)
        return self.loss.fit()

    def refine(
        self,
        macrocycles: int = 5,
        iterations: int = 50,
        precondition: bool = True,
        disorder_steps: int = 0,
    ) -> Fit:
        """L-BFGS on the objective (``formfactory.refine.engine.refinement.lbfgs.refine``).

        Args:
            macrocycles: Number of macrocycles.
            iterations: L-BFGS iterations per macrocycle.
            precondition: Whether to rescale the parameters at the start of every macrocycle.
            disorder_steps: Number of disorder Gauss-Newton steps per macrocycle.

        Returns:
            The final agreement, with ``history`` set to one entry per macrocycle.
        """
        return lbfgs_refine(
            self.parameters,
            self.kernel,
            self.loss,
            self.preconditioner,
            macrocycles=macrocycles,
            iterations=iterations,
            precondition=precondition,
            disorder_steps=disorder_steps,
        )
