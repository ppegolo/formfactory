"""Dense Gauss-Newton on a subset of the parameters: the Jacobian, ``J^T W J``, the disorder step.

``FoldedJacobian`` builds the columns of ``J = d k F_c*^2 / d p`` for the parameters of a
:class:`Columns` from the per-atom blocks of
``formfactory.refine.engine.refinement.kernel.Kernel.jacobian_chunk``; ``normal_matrix`` and
``normal_diagonal`` accumulate ``J^T W J`` and its diagonal over the reflection chunks (the
diagonal is the preconditioner of :mod:`formfactory.refine.engine.refinement.preconditioner`), and
``disorder_step`` solves ``(A + damping diag A) d = -g / 2`` for the disorder subspace.
Overlapping alternates, their occupancies and ADPs are strongly correlated, which no diagonal
preconditioner removes: L-BFGS then crawls on the disordered atoms long after the ordered ones
have converged.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from formfactory.refine.engine.refinement.parameters import GLOBAL_BLOCKS
from formfactory.refine.parameters import Model, u_matrix

if TYPE_CHECKING:
    from collections.abc import Callable

    from torch import Tensor

    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.engine.refinement.objective import Objective
    from formfactory.refine.engine.refinement.parameters import RefinementParameters

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class Columns:
    """Index sets of the parameters of a Gauss-Newton problem.

    The columns run over the positions of ``x_row`` (three per atom), the ``U`` of ``u_row``
    (six), the isotropic ``U`` of ``i_row``, the rotors ``rot``, the rotations of the rigid groups
    ``group`` (three each), the sizes ``size``, the refined free variables and the global
    parameters (``GLOBAL_BLOCKS``).

    Attributes:
        x_atom: The atoms whose positions are columns (``u_atom``, ``i_atom`` likewise for the
            anisotropic and isotropic ``U``).
        x_row: Their rows of the position parameter (``u_row``, ``i_row`` likewise).
        rot: The rotor groups whose torsions are columns.
        group: The rigid groups whose rotations are columns.
        size: The places in ``"size"`` of the rigid groups whose sizes are columns.
        sub: The atoms whose contributions the Jacobian needs.
        pos: The place of every atom in ``sub``, -1 for the others.
        ride_sel: The riders of the rotors.
        flat: The places of the columns in the parameter vector, in the order of the columns.
        n: The number of columns.
    """

    x_atom: Tensor
    x_row: Tensor
    u_atom: Tensor
    u_row: Tensor
    i_atom: Tensor
    i_row: Tensor
    rot: Tensor
    group: Tensor
    size: Tensor
    sub: Tensor
    pos: Tensor
    ride_sel: Tensor
    flat: Tensor
    n: int

    @classmethod
    def of(cls, params: RefinementParameters, which: str) -> Columns:
        """The index sets of a kind of Gauss-Newton problem of a parametrisation.

        Args:
            params: The structure's parametrisation.
            which: ``"disorder"`` (the atoms with ``PART``, their rotors and the rigid groups
                whose first atom has ``PART``, the free variables and the global parameters) or
                ``"all"`` (every atom).

        Returns:
            The index sets.
        """
        p = params
        dev = p.device
        sel = p.structure.parts > 0 if which == "disorder" else np.ones(p.n_atoms, dtype=bool)
        free_pos = {int(i): f for f, i in enumerate(p.free)}
        aniso_pos = {int(i): k for k, i in enumerate(p.aniso_idx)}
        iso_pos = {int(i): k for k, i in enumerate(p.iso_idx)}
        xs = [(i, free_pos[i]) for i in map(int, np.flatnonzero(sel)) if i in free_pos]
        us = [(i, aniso_pos[i]) for i in map(int, np.flatnonzero(sel)) if i in aniso_pos]
        isos = [(i, iso_pos[i]) for i in map(int, np.flatnonzero(sel)) if i in iso_pos]
        rot = sorted(
            {
                int(g)
                for r, g in enumerate(p.ride_rotor.tolist())
                if g < p.n_rotors and sel[p.ride_pivot[r]]
            }
        )
        group = np.flatnonzero(sel[p.group_first])
        size = np.flatnonzero(np.isin(p.size_groups, group))

        def t(v: list | np.ndarray) -> Tensor:
            return torch.as_tensor(np.array(v, dtype=int).reshape(-1), dtype=torch.long, device=dev)

        lay = p.layout

        def places(name: str, rows: list, width: int) -> np.ndarray:
            return lay[name].start + (
                np.array(rows, dtype=int)[:, None] * width + np.arange(width)
            ).reshape(-1)

        flat = np.concatenate(
            [
                places("x", [f for _, f in xs], 3),
                places("u", [k for _, k in us], 6),
                places("iso", [k for _, k in isos], 1),
                places("phi", rot, 1),
                places("rot", group.tolist(), 3),
                places("size", size.tolist(), 1),
                *(np.arange(lay[name].start, lay[name].stop) for name in ("fv", *GLOBAL_BLOCKS)),
            ]
        )
        # the atoms whose contributions the Jacobian needs: its own, the atoms of the rigid groups
        # and the riders that fold into them or turn with its rotors, the free-variable atoms,
        # the atoms whose U rides on them, and their pivots
        owner = np.arange(p.n_atoms)
        dependents = p.group_t.cpu().numpy()
        owner[dependents] = p.group_pivot_t.cpu().numpy()
        riders, pivots = np.asarray(p.ride, dtype=int), np.asarray(p.ride_pivot, dtype=int)
        owner[riders] = owner[pivots]
        need = {a for a, _ in xs} | {a for a, _ in us} | {a for a, _ in isos}
        need |= {int(a) for a in p.group_first[group]}
        need |= {int(a) for a in dependents if owner[a] in need}
        rotor = p.ride_rotor.cpu().numpy()
        need |= {
            int(r)
            for r, pv, g in zip(riders, pivots, rotor, strict=True)
            if pv in need or g in set(rot)
        }
        need |= set(map(int, np.flatnonzero(p.occ_slot.cpu().numpy() != 0)))
        need |= {
            int(a) for a, parent in zip(p.ride_u_idx, p.u_parent, strict=True) if parent in need
        }
        need |= {int(owner[a]) for a in need}
        sub = np.array(sorted(need), dtype=int)
        pos = np.full(p.n_atoms, -1)
        pos[sub] = np.arange(len(sub))
        ride_sel = np.flatnonzero(np.isin(rotor, rot))  # riders of the rotors
        return cls(
            x_atom=t([a for a, _ in xs]),
            x_row=t([f for _, f in xs]),
            u_atom=t([a for a, _ in us]),
            u_row=t([k for _, k in us]),
            i_atom=t([a for a, _ in isos]),
            i_row=t([k for _, k in isos]),
            rot=t(rot),
            group=t(group),
            size=t(size),
            sub=t(sub),
            pos=t(pos),
            ride_sel=t(ride_sel),
            flat=t(flat),
            n=len(flat),
        )


def _fold_columns(values: Tensor, index: Tensor, width: int | None = None) -> Tensor:
    """Sum the slices of ``values`` ``(m, k, ...)`` along axis 1 that share an ``index`` entry."""
    width = values.shape[1] if width is None else width
    return values.new_zeros((values.shape[0], width, *values.shape[2:])).index_add_(
        1, index, values
    )


def pivot_owner(params: RefinementParameters) -> Tensor:
    """For every atom, the atom whose position parameters it follows.

    That is the first atom of the rigid group of an atom in one, the owner of a rider's pivot,
    else the atom itself.

    Args:
        params: The structure's parametrisation.

    Returns:
        The owning atom of every atom, ``(n_atoms,)``.
    """
    owner = torch.arange(params.n_atoms, device=params.device)
    owner[params.group_t] = params.group_pivot_t
    owner[params.ride_t] = owner[params.pivot_t]
    return owner


def restraint_curvature(params: RefinementParameters, objective: Objective, model: Model) -> Tensor:
    """The Gauss-Newton curvature of the scaled restraints on the positions and ``U``.

    Every restraint adds the diagonal of its own ``J^T J``
    (``formfactory.refine.engine.refinement.terms.Term.add_curvature``), that of a rider's position
    on its pivot's. Only rank 0 holds the restraints; the sum over the ranks gives every rank the
    same curvature.

    Args:
        params: The structure's parametrisation.
        objective: The refinement objective, whose restraints and restraint scale are taken.
        model: The parameters of the structure, without gradient.

    Returns:
        The curvature in physical units over the parameter vector, zero beyond the positions and
        ``U``.
    """
    p, obj = params, objective
    owner = pivot_owner(p)
    out = torch.zeros_like(p.p)
    rx = torch.zeros((p.n_atoms, 3), dtype=out.dtype, device=p.device)
    ru = torch.zeros((p.n_atoms, 6), dtype=out.dtype, device=p.device)
    for term in obj.terms:
        term.add_curvature(rx, ru, model.x, model.u, p.lattice_shift, owner)
    out[p.layout["x"]] = (obj.restraint_scale * rx[p.free_t]).reshape(-1)
    out[p.layout["u"]] = (obj.restraint_scale * ru[p.aniso_t]).reshape(-1)
    obj.comm.sum_(out)
    return out


class FoldedJacobian:
    """The columns of the analytic Jacobian ``J = d k F_c*^2 / d p`` of a chunk of reflections.

    The per-atom blocks of ``formfactory.refine.engine.refinement.kernel.Kernel.jacobian_chunk``
    are folded onto the parameters: a rider's position derivative goes to its pivot (the rider
    follows it rigidly) and that of an atom of a rigid group or of its riders to the first atom
    of the group, a rotor's from the riders' tangent, a group rotation's from ``r x g`` summed over
    the atoms that turn with it (``r`` the offset from the first atom, ``g`` the position
    derivative) and a group size from ``r . g``, both exact at zero rotation and size, where
    ``fold`` leaves them, a riding ``U`` to the diagonal of its parent's, the isotropic ``U``
    from the trace of the atom's block and an occupancy derivative to the free variable of its
    slot. The observable's slope and the global parameters' columns are those of
    ``formfactory.refine.engine.refinement.kernel.Kernel.observable_jacobian``. The columns equal
    those of ``ExactJacobian`` but where it projects the special positions, follows the frame of
    an idealised rider, covers twins and the Friedel mean, which this Jacobian leaves out, or
    holds ``EXTI`` or ``SWAT`` at a bound, which this Jacobian does not.
    Column order: the positions of ``columns.x_row``, the ``U`` of ``columns.u_row``, the
    isotropic ``U``, the rotors, the group rotations and sizes, the free variables and, with
    ``extras``, the overall scale, ``EXTI``, ``SWAT`` and the twin fractions.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        columns: The parameters whose columns are built.
        model: The parameters of the structure, without gradient.
        scale: A factor on every column, ``(columns.n,)``; none when omitted.
        extras: Whether the columns of the overall scale, ``EXTI``, ``SWAT`` and the twin
            fractions follow.
        subset: Whether the Jacobian takes only the atoms the columns depend on.
    """

    def __init__(
        self,
        params: RefinementParameters,
        kernel: Kernel,
        columns: Columns,
        model: Model,
        scale: Tensor | None = None,
        extras: bool = False,
        subset: bool = True,
    ) -> None:
        p = params
        self.params, self.kernel, self.columns, self.extras = p, kernel, columns, extras
        self.model = model
        x, occ = model.x, model.occ
        self.scale = None if scale is None else scale[None, :].to(torch.float32)
        inv_occ = torch.where(occ.abs() > 1e-6, p.occ_c1 / occ.clamp(min=1e-6), 0.0)
        n_rot = len(columns.rot)
        if n_rot:
            _, _, ez = p.ride_frames(x)
            tangent = torch.linalg.cross(ez, x[p.ride_t] - x[p.pivot_t])
        if subset:
            sub, self.pos, ride_sel = columns.sub, columns.pos, columns.ride_sel
        else:
            sub = torch.arange(p.n_atoms, device=p.device)
            self.pos, ride_sel = sub, torch.arange(len(p.ride), device=p.device)
        self.atoms = None if len(sub) == p.n_atoms else sub
        owner = pivot_owner(p)
        self.fold = self.pos[owner[sub]]
        group_of = torch.full((p.n_atoms,), len(p.group_first), device=p.device)
        group_of[torch.as_tensor(p.group_first, device=p.device)] = torch.arange(
            len(p.group_first), device=p.device
        )
        self.group_sel = group_of[owner[sub]]
        self.lever = (x[sub] - x[owner[sub]]).to(torch.float32)
        self.rotor_sel = p.ride_rotor[ride_sel]
        self.ride_pos = self.pos[p.ride_t[ride_sel]]
        self.tangent = tangent[ride_sel].to(torch.float32) if n_rot else None
        self.inv_occ = inv_occ[sub].to(torch.float32)
        self.slot = p.occ_slot[sub]
        rider = self.pos[torch.as_tensor(p.ride_u_idx, dtype=torch.long, device=p.device)]
        parent = self.pos[torch.as_tensor(p.u_parent, dtype=torch.long, device=p.device)]
        kept = parent >= 0
        self.u_rider, self.u_parent = rider[kept], parent[kept]
        self.u_factor = (p.u_factor[kept] / 3).to(torch.float32)
        self.table = kernel.table.subset(sub) if subset and self.atoms is not None else None

    def blocks(self, rows: slice) -> list[Tensor]:
        """The columns of a chunk of reflections, in blocks.

        Args:
            rows: The reflection chunk.

        Returns:
            The blocks of the positions, ``U``, isotropic ``U``, rotors, group rotations and
            sizes, free variables and, with ``extras``, the global parameters, each
            ``(m, columns)``, float32.
        """
        p, kern, cols = self.params, self.kernel, self.columns
        f32 = torch.float32
        jx_raw, ju, jocc, fc2 = kern.jacobian_chunk(self.model, rows, self.atoms, f32, self.table)
        slope, extras = kern.observable_jacobian(self.model, fc2, rows)
        m = len(jx_raw)
        jx = _fold_columns(jx_raw, self.fold)
        if len(self.u_rider):
            ride = self.u_factor * ju[:, self.u_rider, :3].sum(-1)
            ju = ju.index_add(1, self.u_parent, F.pad(ride[..., None].expand(-1, -1, 3), (0, 3)))
        out = [
            jx[:, self.pos[cols.x_atom]].reshape(m, 3 * len(cols.x_atom)),
            ju[:, self.pos[cols.u_atom]].reshape(m, 6 * len(cols.u_atom)),
            ju[:, self.pos[cols.i_atom], :3].sum(-1),
        ]
        if len(cols.rot):
            jphi = torch.einsum("rk,mrk->mr", self.tangent, jx_raw[:, self.ride_pos])
            out.append(_fold_columns(jphi, self.rotor_sel, p.n_rotors + 1)[:, cols.rot])
        if len(cols.group):
            jrot = torch.linalg.cross(self.lever.expand_as(jx_raw), jx_raw)
            out.append(
                _fold_columns(jrot, self.group_sel, len(p.group_first) + 1)[:, cols.group].reshape(
                    m, 3 * len(cols.group)
                )
            )
        if len(cols.size):
            jsize = (self.lever * jx_raw).sum(-1)
            groups = torch.as_tensor(p.size_groups, device=p.device)[cols.size]
            out.append(_fold_columns(jsize, self.group_sel, len(p.group_first) + 1)[:, groups])
        if len(p.fv_index):
            out.append(_fold_columns(jocc * self.inv_occ, self.slot, len(p.fv_index) + 1)[:, 1:])
        out = [b * slope[:, None].to(f32) for b in out]
        if self.extras:
            out.append(torch.stack(extras, dim=1).to(f32))
        return out

    def __call__(self, rows: slice) -> Tensor:
        """The Jacobian of a chunk of reflections.

        Args:
            rows: The reflection chunk.

        Returns:
            ``J`` times ``scale``, ``(m, columns.n)``, float32.
        """
        j = torch.cat(self.blocks(rows), dim=1)
        return j if self.scale is None else j * self.scale


def parametrisation_jacobian(y: Tensor, p: Tensor, batch: int = 512) -> Tensor:
    """``d y / d p``, the derivatives of ``y`` with respect to the parameter vector.

    One batched backward pass per ``batch`` rows.

    Args:
        y: A flat tensor computed from ``p``.
        p: The parameter vector.
        batch: Rows of the Jacobian per backward pass.

    Returns:
        The Jacobian, ``(len(y), len(p))``.
    """
    jacobian = torch.empty((len(y), len(p)), dtype=p.dtype, device=p.device)
    for start in range(0, len(y), batch):
        stop = min(start + batch, len(y))
        seed = torch.zeros((stop - start, len(y)), dtype=y.dtype, device=y.device)
        seed[torch.arange(stop - start), torch.arange(start, stop)] = 1
        jacobian[start:stop] = torch.autograd.grad(
            y, p, grad_outputs=seed, is_grads_batched=True, retain_graph=True
        )[0]
    return jacobian


class ExactJacobian:
    """The Jacobian ``J = d k F_c*^2 / d p`` of a chunk of reflections for every refined parameter.

    The per-atom blocks of ``formfactory.refine.engine.refinement.kernel.Kernel.jacobian_chunk``
    and the global parameters' columns of
    ``formfactory.refine.engine.refinement.kernel.Kernel.observable_jacobian`` are pulled through
    the derivatives of the parametrisation ``d (x, U, o, globals) / d p``, taken once by autograd,
    so riders, special positions, riding ``U`` and the bounds of ``EXTI`` and ``SWAT`` are exact.
    The atoms' blocks are scaled by the observable's slope. The columns follow
    the order of the parameters; a twin, the Friedel mean of the intensities and the density
    response are not covered.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
    """

    def __init__(self, params: RefinementParameters, kernel: Kernel) -> None:
        p = params
        self.params, self.kernel = p, kernel
        self.dtype = p.precision.dtype
        model = p.unpack()
        atoms = [model.x.reshape(-1), model.u.reshape(-1), model.occ]
        exti = [model.exti.reshape(1)] if p.has_exti else []
        b = parametrisation_jacobian(
            torch.cat([*atoms, model.logk.reshape(1), *exti, model.swat, model.basf]), p.p
        )
        n_atoms = sum(len(t) for t in atoms)
        self.b, self.b_globals = b[:n_atoms].to(self.dtype), b[n_atoms:].to(self.dtype)
        self.model = Model(*(t.detach() for t in model))
        self.inv_occ = (
            torch.where(model.occ.abs() > 1e-6, 1 / model.occ.clamp(min=1e-6), 0.0)
            .detach()
            .to(self.dtype)
        )
        self.n = self.b.shape[1]

    @torch.no_grad()
    def __call__(self, rows: slice) -> Tensor:
        """The Jacobian of a chunk of reflections.

        Args:
            rows: The reflection chunk.

        Returns:
            ``J``, ``(m, n_parameters)``.
        """
        kern, dt, model = self.kernel, self.dtype, self.model
        jx, ju, jocc, fc2 = kern.jacobian_chunk(model, rows, None, dt)
        m = len(jx)
        atoms = torch.cat([jx.reshape(m, -1), ju.reshape(m, -1), jocc * self.inv_occ], dim=1)
        slope, extras = kern.observable_jacobian(model, fc2.to(dt), rows)
        return atoms @ self.b * slope[:, None] + torch.stack(extras, dim=1) @ self.b_globals


def _chunk_step(kernel: Kernel) -> int:
    """Reflections per chunk of the Jacobian, whose blocks are larger than the kernel's own."""
    return max(16, kernel.chunk // 2)


def normal_matrix(
    kernel: Kernel, weights: Tensor, jacobian: Callable[[slice], Tensor], n: int
) -> Tensor:
    """``J^T W J`` over every reflection.

    Args:
        kernel: The structure-factor kernel, which chunks the reflections.
        weights: The data weights, ``(n_refl,)``.
        jacobian: The Jacobian of a chunk of reflections, ``(m, n)``.
        n: Number of columns.

    Returns:
        The normal matrix, ``(n, n)``, float64.
    """
    a = torch.zeros((n, n), dtype=torch.float64, device=weights.device)
    for window, _ in kernel.chunks(_chunk_step(kernel)):
        jw = jacobian(window)
        jw = jw * torch.sqrt(weights[window])[:, None].to(jw.dtype)
        a += (jw.T @ jw).double()
    return a


def normal_diagonal(
    kernel: Kernel,
    weights: Tensor,
    blocks: Callable[[slice], list[Tensor]],
) -> Tensor:
    """The diagonal of ``J^T W J`` over every reflection.

    Args:
        kernel: The structure-factor kernel, which chunks the reflections.
        weights: The data weights, ``(n_refl,)``.
        blocks: The columns of a chunk of reflections in blocks (``FoldedJacobian.blocks``).

    Returns:
        The diagonal, float64, one entry per column.
    """
    parts: list[Tensor] | None = None
    for window, _ in kernel.chunks(_chunk_step(kernel)):
        w = weights[window][:, None].to(torch.float32)
        sums = [(w * b**2).sum(0).double() for b in blocks(window)]
        parts = sums if parts is None else [a + s for a, s in zip(parts, sums, strict=True)]
    assert parts is not None  # a kernel has reflections
    return torch.cat(parts)


class GaussNewtonStep(NamedTuple):
    """The objective before and after a ``disorder_step``.

    Attributes:
        before: The objective at the start.
        after: The objective after the step, equal to ``before`` if the step was rejected.
    """

    before: float
    after: float


def disorder_step(
    params: RefinementParameters,
    kernel: Kernel,
    objective: Objective,
    *,
    damping: float = 1e-3,
) -> GaussNewtonStep:
    """One Gauss-Newton step on the disorder subspace, with its dense normal matrix.

    ``J_S^T W J_S`` for the ``PART`` atoms' parameters and the global parameters is built
    analytically (``FoldedJacobian``), chunk by chunk, restraints entering through their diagonal
    (``restraint_curvature``), and ``(A + damping diag A) d = -g_S / 2`` is solved directly, in
    the units of the step sizes ``params.scale``, at the cost of one extra pass through the data.
    Backtracks if the objective rises. Over several ranks, the normal matrix is summed across
    them and the restraint curvature joins its diagonal on every rank, so all ranks take the same
    step and the same accept/reject decisions. The atoms' columns are those of the first twin
    component: ``refine kinematical`` refines a model with ``TWIN`` without disorder steps.

    Args:
        params: The structure's parametrisation.
        kernel: The structure-factor kernel.
        objective: The refinement objective.
        damping: Levenberg-Marquardt damping added to the diagonal.

    Returns:
        The objective before and after the step.
    """
    p = params
    kern, obj = kernel, objective
    weights = obj.weights
    p.fold()
    cols = Columns.of(p, "disorder")
    p.p.grad = None
    f0 = obj.objective(backward=True)
    assert p.p.grad is not None  # the objective has been backpropagated
    g = p.p.grad[cols.flat]
    scale = p.scale[cols.flat]
    with torch.no_grad():
        model = p.unpack()
        jacobian = FoldedJacobian(p, kern, cols, model, scale=scale, extras=True)
        a = normal_matrix(kern, weights, jacobian, cols.n)
        obj.comm.sum_(a)
        # restraint curvature on the diagonal (physical -> scaled units)
        curvature = restraint_curvature(p, obj, model)
        curvature[p.layout["fv"]] = obj.restraint_scale * p.sump_curvature()
        a += torch.diag(curvature[cols.flat] * scale**2)
        a += damping * torch.diag(torch.diagonal(a))
        chol, info = torch.linalg.cholesky_ex(a)
        if int(info) != 0:
            log.warning(
                f"disorder step skipped: the damped normal matrix is not positive "
                f"definite (Cholesky info {int(info)})"
            )
            return GaussNewtonStep(f0, f0)
        step = torch.cholesky_solve((-0.5 * g)[:, None], chol)[:, 0]
        step = _limit_shifts(cols, step, scale, model)
        before = p.p.detach().clone()
        for frac in (1.0, 0.5, 0.25, 0.125):
            p.set_p(before.index_add(0, cols.flat, step * frac))
            f1 = obj.objective(backward=False)
            if f1 < f0:
                log.info(
                    f"  disorder step: {cols.n} parameters, objective {f0:.6e} -> "
                    f"{f1:.6e} (x{frac})"
                )
                return GaussNewtonStep(f0, f1)
        p.set_p(before)
        return GaussNewtonStep(f0, f0)


def _limit_shifts(
    cols: Columns, step: Tensor, scale: Tensor, model: Model, max_shift: float = 0.1
) -> Tensor:
    """Per-atom shift limits on a disorder step, keeping the Gauss-Newton model valid.

    Positions at most ``max_shift`` Å, U kept positive definite (smallest eigenvalue at least
    30 % of its current value), U_iso at least 30 %, occupancy free variables inside (0.01,
    0.99). A few ill-determined alternates would otherwise take the whole step outside the region
    where the Gauss-Newton model holds (a U turning non-positive-definite makes exp(-q U q / 2)
    explode at high q).
    """
    u = model.u
    step = step.clone()
    o = 0
    n = 3 * len(cols.x_row)
    if n:
        sx = step[o : o + n].reshape(-1, 3)
        dx = sx * scale[o : o + n].reshape(-1, 3)
        alpha = torch.clamp(max_shift / dx.norm(dim=1).clamp(min=1e-12), max=1.0)
        step[o : o + n] = (sx * alpha[:, None]).reshape(-1)
    o += n
    n = 6 * len(cols.u_row)
    if n:
        su = step[o : o + n].reshape(-1, 6)
        du = su * scale[o : o + n].reshape(-1, 6)
        u0 = u_matrix(u[cols.u_atom])
        floor = 0.3 * torch.linalg.eigvalsh(u0)[:, 0].clamp(min=0.0)
        alpha = torch.zeros(len(su), dtype=su.dtype, device=su.device)
        for trial in (1.0, 0.5, 0.25, 0.125, 0.0625):
            ok = torch.linalg.eigvalsh(u0 + trial * u_matrix(du))[:, 0] >= floor
            alpha = torch.where((alpha == 0) & ok, torch.full_like(alpha, trial), alpha)
        step[o : o + n] = (su * alpha[:, None]).reshape(-1)
    o += n
    n = len(cols.i_row)
    if n:
        du = step[o : o + n] * scale[o : o + n]
        u_iso = u[cols.i_atom, 0]
        alpha = torch.where(du < -0.7 * u_iso, -0.7 * u_iso / du, torch.ones_like(du))
        step[o : o + n] = step[o : o + n] * alpha
    o += n + len(cols.rot) + 3 * len(cols.group) + len(cols.size)
    n = len(model.fv)
    if n:
        fv = model.fv
        dfv = step[o : o + n] * scale[o : o + n]
        hi = torch.where(dfv > 0, (0.99 - fv) / dfv.clamp(min=1e-12), torch.ones_like(dfv))
        lo = torch.where(dfv < 0, (fv - 0.01) / (-dfv).clamp(min=1e-12), torch.ones_like(dfv))
        step[o : o + n] = step[o : o + n] * torch.clamp(torch.minimum(hi, lo), 0.0, 1.0)
    return step
