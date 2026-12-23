"""The L-BFGS macrocycle loop: weights, preconditioner and disorder step, then L-BFGS with retries.

Every macrocycle refreshes the data weights (damped), rescales the parameters
(:class:`~formfactory.refine.engine.refinement.preconditioner.Preconditioner`), optionally takes
a dense Gauss-Newton step on the disordered-atom subspace
(``formfactory.refine.engine.refinement.gauss_newton.disorder_step``) and runs L-BFGS on the
objective, restarting with shorter steps if a trial makes the model non-finite.
"""

from __future__ import annotations

import logging
import time
from typing import TYPE_CHECKING

import numpy as np
import torch

from formfactory.core.errors import FormfactoryError
from formfactory.refine.engine.refinement.gauss_newton import disorder_step
from formfactory.refine.minimise import lbfgs_minimise

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.engine.refinement.objective import Fit, Objective
    from formfactory.refine.engine.refinement.parameters import RefinementParameters
    from formfactory.refine.engine.refinement.preconditioner import Preconditioner

log = logging.getLogger(__name__)


def refine(
    params: RefinementParameters,
    kernel: Kernel,
    objective: Objective,
    preconditioner: Preconditioner,
    macrocycles: int = 5,
    iterations: int = 50,
    precondition: bool = True,
    disorder_steps: int = 0,
) -> Fit:
    """L-BFGS on the objective, weights and the preconditioner refreshed every macrocycle.

    With an exact-gradient term, the density-response term is evaluated at the current geometry
    at the start of every macrocycle and added as a linear term to the objective.

    Over several ranks, every rank runs this loop on its share of the reflections and takes the
    steps of one process holding all of them.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        objective: The refinement objective.
        preconditioner: The preconditioner.
        macrocycles: Number of macrocycles.
        iterations: L-BFGS iterations per macrocycle.
        precondition: Whether to rescale the parameters at the start of every macrocycle.
        disorder_steps: Number of disorder Gauss-Newton steps per macrocycle, while the
            structure has ``PART`` atoms and the subspace has not converged.

    Returns:
        The agreement at the final model, with the weights refreshed there, ``history`` set to
        one entry per macrocycle (numbered from 1, as SHELXL numbers its cycles) and
        ``cycle_start`` to the parameter values at the start of the last one (the values on
        entry without a macrocycle).

    Raises:
        IndexError: The objective raised one; that of the line search on a non-finite objective
            restarts the macrocycle instead.
        FormfactoryError: The objective is non-finite at the start of a macrocycle.
    """
    p, kern, obj = params, kernel, objective
    history = []
    gn_gain = 1.0
    last = float("nan")  # the objective at the last evaluation
    cycle_start = p.values()

    def evaluate() -> Tensor:
        nonlocal last
        last = obj.objective()
        return torch.tensor(last, dtype=torch.float64)

    for cycle in range(1, macrocycles + 1):
        cycle_start = p.values()
        t_prep = time.perf_counter()
        obj.refresh_weights(damp=cycle > 1)
        if obj.density_response is not None:
            obj.update_density_response()
        if precondition:
            preconditioner.update()
        t_gn = time.perf_counter()
        has_disorder = bool(p.structure.parts.any())
        # once an accepted step gains less than 1e-5 of the objective, the disorder subspace has
        # converged and later macrocycles leave it to L-BFGS (saves one data pass each)
        converged = cycle > 1 and gn_gain < 1e-5
        for _ in range(disorder_steps if has_disorder and not converged else 0):
            step = disorder_step(p, kern, obj)
            gn_gain = (
                (step.before - step.after) / max(abs(step.before), 1e-300)
                if step.after < step.before
                else 1.0
            )
        prep_seconds, gn_seconds = t_gn - t_prep, time.perf_counter() - t_gn
        evaluations, last = 0, float("nan")
        t0 = time.perf_counter()
        # a trial that makes the objective non-finite restarts the macrocycle with shorter steps
        stalled = True
        saved = p.p.detach().clone()
        for lr in (1.0, 0.3, 0.1, 0.03):
            try:
                evaluations += lbfgs_minimise(
                    [p.p],
                    evaluate,
                    iterations=iterations,
                    lr=lr,
                    tolerance_grad=1e-9,
                    tolerance_change=1e-12,
                )
            except IndexError:  # torch's strong-Wolfe search on a NaN objective
                if np.isfinite(last):
                    raise
            if np.isfinite(last) and bool(torch.isfinite(p.p).all()):
                stalled = False
                break
            p.set_p(saved)
            log.info(
                f"  cycle {cycle}: non-finite objective at step length {lr}, "
                "restarted from the macrocycle start"
            )
        if stalled:  # the macrocycle leaves the model where it started
            if not np.isfinite(obj.objective()):
                raise FormfactoryError(
                    f"cycle {cycle}: the objective is non-finite at the model the macrocycle "
                    "started from: a form factor, weight or scale is not finite"
                )
            log.warning(
                f"cycle {cycle}: the objective turned non-finite at every step "
                "length; the macrocycle made no progress"
            )
        # at single or mixed precision, no step may lower the objective beyond its rounding noise
        moved = not torch.equal(p.p, saved)
        if not stalled and not moved:
            log.warning(
                f"cycle {cycle}: the line search found no lower objective; the model did not move"
            )
        npd = p.enforce_xnpd()
        p.project_swat()
        fit = obj.fit()
        with torch.no_grad():
            restraints = float(obj.restraint_penalty(p.unpack()))
        entry = {
            "cycle": cycle,
            "R1": fit.R1,
            "wR2": fit.wR2,
            "goof": fit.goof,
            "exti": float(p.exti.detach()),
            "swat": [float(v) for v in p.swat.detach()] if p.has_swat else None,
            "evaluations": evaluations,
            "seconds": time.perf_counter() - t0,
            "objective": last,
            "restraints": restraints,
            "restraint_scale": obj.restraint_scale,
            "xnpd_raised": npd,
            "u_ceiling": p.n_u_ceiling,
            "precondition_seconds": prep_seconds,
            "disorder_seconds": gn_seconds,
            "stalled": stalled,
            "moved": moved,
            "shift_caps": preconditioner.max_scale_x is not None,
        }
        history.append(entry)
        log.info(
            f"  cycle {cycle}: R1 {fit.R1 * 100:.2f} %, wR2 {fit.wR2 * 100:.2f} %, "
            f"GooF {fit.goof:.3f}"
            + (f", SWAT g {p.swat[0]:.4f} U {p.swat[1]:.3f}" if p.has_swat else "")
            + (f", XNPD raised {npd}" if npd else "")
            + f" ({time.perf_counter() - t_prep:.1f} s)"
        )
        log.debug(
            f"  cycle {cycle}: objective {last:.6g}, restraints {restraints:.4g}, "
            f"{evaluations} evaluations in {entry['seconds']:.1f} s; weights and "
            f"preconditioner {prep_seconds:.1f} s, disorder step {gn_seconds:.1f} s"
        )
        if p.n_u_ceiling:
            log.warning(
                f"cycle {cycle}: {p.n_u_ceiling} atoms at the U ceiling "
                f"({p.max_u:g} Å^2), where the displacement parameters are held"
            )
    obj.refresh_weights(damp=False)
    fit = obj.fit()
    fit.history, fit.cycle_start = history, cycle_start
    return fit
