"""The preconditioner: every parameter scaled by its Gauss-Newton curvature to the power -1/2.

With unit curvature in every direction, L-BFGS needs no warm-up to learn the order-of-magnitude
differences between Å, Å^2 and occupancies.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from formfactory.refine.engine.refinement.gauss_newton import (
    Columns,
    FoldedJacobian,
    normal_diagonal,
    restraint_curvature,
)
from formfactory.refine.engine.refinement.parameters import GLOBAL_BLOCKS

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.engine.refinement.objective import Objective
    from formfactory.refine.engine.refinement.parameters import RefinementParameters

#: Largest shift per unit preconditioned step, Å for coordinates and Å^2 for U
SHIFT_CAPS = (0.1, 0.02)


class Preconditioner:
    """Rescales every parameter by the inverse square root of its Gauss-Newton curvature.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        objective: The refinement objective.

    Attributes:
        max_scale_x: Largest shift per unit preconditioned step of the positions, Å, and of
            the rotations of the rigid groups, rad (``SHIFT_CAPS[0]`` by default, ``None`` for
            no cap).
        max_scale_u: Likewise for ``U``, Å^2 (``SHIFT_CAPS[1]``).
        columns: The index sets of every parameter.
    """

    def __init__(
        self,
        params: RefinementParameters,
        kernel: Kernel,
        objective: Objective,
    ) -> None:
        self.params = params
        self.kernel = kernel
        self.objective = objective
        self.max_scale_x: float | None = SHIFT_CAPS[0]
        self.max_scale_u: float | None = SHIFT_CAPS[1]
        self.columns = Columns.of(params, "all")

    def update(self) -> None:
        """Rescale every parameter by the inverse square root of its Gauss-Newton curvature.

        The diagonal of ``J^T W J`` (``J = d k F_c*^2 / d p``) comes analytically, chunk by chunk,
        from the per-atom contributions to ``F_c`` and the global parameters' columns
        (``formfactory.refine.engine.refinement.gauss_newton.FoldedJacobian``): positions from
        ``i q c_a``, ``U`` from ``-q q^T c_a / 2``, free variables from ``c_a / o_a``; riding
        atoms count for their pivot, the atoms of a rigid group for its first atom and its
        rotation. The restraints add their curvature
        (``formfactory.refine.engine.refinement.gauss_newton.restraint_curvature``).

        An atom the data barely see (a very large U, a tiny occupancy) has almost no curvature;
        caps at physical per-step shifts (``SHIFT_CAPS``, far above the 1e-3 Å and 1e-4 Å^2 of a
        well-determined atom) keep its scale on that of the rest.

        Over several ranks, every accumulator is summed across the ranks before its nonlinear
        (clamp/sqrt) finish, and so is the restraint curvature, which only rank 0 holds; every
        rank then has the same ``params.scale``.
        """
        p, kern, obj = self.params, self.kernel, self.objective
        comm, lay = obj.comm, p.layout
        weights = obj.weights
        p.fold()
        cols = self.columns
        with torch.no_grad():
            model = p.unpack()
            jacobian = FoldedJacobian(p, kern, cols, model, extras=True)
            curvature = torch.zeros_like(p.p)
            curvature[cols.flat] = normal_diagonal(kern, weights, jacobian.blocks)
            curvature[lay["fv"]] += obj.restraint_scale * comm.is_root * p.sump_curvature()
            comm.sum_(curvature)
            scale = p.scale.clone()
            for name in GLOBAL_BLOCKS:
                scale[lay[name]] = 1 / torch.sqrt(curvature[lay[name]].clamp(min=1e-12))
            curvature += restraint_curvature(p, obj, model)

            def inverse_root(d: Tensor, fallback: float, cap: float | None) -> Tensor:
                floor = d[d > 0].max() * 1e-10 if torch.any(d > 0) else 1.0
                out = 1 / torch.sqrt(torch.clamp(d, min=floor))
                out = torch.where(d > 0, out, torch.full_like(out, fallback))
                return out if cap is None else torch.clamp(out, max=cap)

            for name, fallback, cap in (
                ("x", 0.01, self.max_scale_x),
                ("u", 0.001, self.max_scale_u),
                ("iso", 0.001, self.max_scale_u),
                ("fv", 0.01, None),
                ("phi", 0.05, None),
                ("rot", 0.01, self.max_scale_x),
                ("size", 0.01, None),
            ):
                scale[lay[name]] = inverse_root(curvature[lay[name]], fallback, cap)
            p.rescale(scale)
