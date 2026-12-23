"""The parameters only the least squares has: scale, ``EXTI``, ``SWAT``, twin fractions, ``SUMP``.

:class:`RefinementParameters` adds to
:class:`~formfactory.refine.parameters.StructureParameters` (positions, ``U``
and occupancies, which every structure-factor route shares) the overall scale, the extinction, the
diffuse-solvent pair and the twin fractions, all as blocks of the one parameter vector with their
step scales, the ``SUMP`` constraints, the bounds on the moves and the degrees of freedom the site
symmetry removes.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import torch

from formfactory.core.device import Precision
from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.iam import electron_radiation
from formfactory.refine.options import SWAT_G_RANGE, SWAT_U_RANGE
from formfactory.refine.parameters import Model, StructureParameters, u_matrix, u_vector

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)

#: The blocks of the global parameters, in the order of the parameter vector and of the columns
#: of ``formfactory.refine.engine.refinement.kernel.Kernel.observable_jacobian``
GLOBAL_BLOCKS = ("lk", "ext", "swat", "basf")
#: starting ``(g, U)`` of the diffuse-solvent model when the input has no (or an empty) ``SWAT``
SWAT_START = (0.4, 2.0)
#: SHELXL's diffuse-solvent term is constant for reflections with d above this (Å)
SWAT_D_MAX = 6.5


def swat_factor(swat: Tensor, inv_d2: Tensor) -> tuple[Tensor, Tensor]:
    """SHELXL's diffuse-solvent factor ``1 - g e`` and ``e = exp(-8 pi^2 U s^2)``.

    ``s = sin(theta) / lambda`` is at least ``1 / (2 SWAT_D_MAX)``: SHELXL evaluates the term at
    ``SWAT_D_MAX`` for every reflection of lower resolution.

    Args:
        swat: The diffuse-solvent ``(g, U)``.
        inv_d2: ``1 / d^2 = 4 s^2`` of the reflections.

    Returns:
        The factor and ``e``, each shaped like ``inv_d2``.
    """
    g, u = swat
    e = torch.exp(-2 * np.pi**2 * u * inv_d2.clamp(min=SWAT_D_MAX**-2))
    return 1 - g * e, e


def swat_warning(g: float, u: float) -> str | None:
    """A sentence when the refined ``SWAT`` parameters are outside the range of a solvent layer.

    A refinement with ``SolventSpec.bounds`` never ends there.

    Args:
        g: The refined ``g``.
        u: The refined ``U``, Å^2.

    Returns:
        The warning for ``g`` outside ``SWAT_G_RANGE`` or ``U`` outside ``SWAT_U_RANGE``;
        ``None`` otherwise.
    """
    (g_min, g_max), (u_min, u_max) = SWAT_G_RANGE, SWAT_U_RANGE
    if g_min <= g <= g_max and u_min <= u <= u_max:
        return None
    factor = float(
        swat_factor(
            torch.tensor([g, u], dtype=torch.float64),
            torch.tensor(SWAT_D_MAX**-2, dtype=torch.float64),
        )[0]
    )
    return (
        f"SWAT g {g:.3g} U {u:.3g} Å^2 (factor {factor:.2f} at d = {SWAT_D_MAX:g} Å) is "
        f"outside the range of a solvent layer, {g_min:g} <= g <= {g_max:g} and "
        f"{u_min:g} <= U <= {u_max:g} Å^2; --swat-bounds on holds them in it, "
        "--solvent none drops the term"
    )


class RefinementParameters(StructureParameters):
    """Optimiser parameters of the least squares: the structure's and the global ones.

    The model, how it is parametrised and the cards read with it are those of ``problem``, which
    has refused what the engine cannot refine.

    Args:
        problem: The model to refine. The SHELXL diffuse-solvent parameters ``g`` and ``U``
            (``SWAT``) are refined when ``problem.swat``, starting at the card's values
            (``SWAT_START`` if the input has none).
        device: Torch device; ``"auto"`` is a GPU if there is one.
        precision: The :class:`~formfactory.core.device.Precision` of the structure factors.
        occupancy_convention: As for
            :class:`~formfactory.refine.parameters.StructureParameters`.
        swat_bounds: Whether ``g`` and ``U`` are held in ``SWAT_G_RANGE`` and ``SWAT_U_RANGE``
            of ``formfactory.refine.options`` (a start outside is moved into them); otherwise
            ``U`` is kept at or above the smaller of 0.05 Å^2 and its start.
        max_u: Ceiling on the principal values of the displacement parameters, Å^2
            (``enforce_xnpd``), as SHELXL holds ``U_iso`` at 2 at most; ``None``: no ceiling.
    """

    def __init__(
        self,
        problem: RefinementProblem,
        *,
        device: str = "auto",
        precision: Precision,
        occupancy_convention: str = "shelx",
        swat_bounds: bool = True,
        max_u: float | None = 2.0,
    ) -> None:
        structure, swat = problem.structure, problem.swat
        if missing_dispersion(structure):
            log.warning(
                f"no dispersion for {' '.join(missing_dispersion(structure))}: SHELXL "
                "and Olex2 would apply International Tables f', f''"
            )
        super().__init__(
            problem.constraints,
            device=device,
            precision=precision,
            occupancy_convention=occupancy_convention,
        )
        self.problem = problem
        dt, dev = torch.float64, self.device

        self.sump = problem.sump

        self.u_min = problem.u_floor
        self.max_u = max_u
        self.n_u_ceiling = 0  # atoms whose principal U enforce_xnpd lowered to the ceiling

        # SHELX extinction, F_c* = F_c (1 + 0.001 x F_c^2 lambda^3 / sin 2theta)^(-1/4), whose
        # per-reflection coefficient the kernel holds
        exti = problem.exti
        self.has_exti: bool = exti is not None

        # SHELXL's diffuse solvent (Babinet), F_c -> F_c (1 - g exp(-8 pi^2 U sin^2(theta) /
        # lambda^2)); g and U start at the SWAT card and are refined between the bounds
        self.has_swat: bool = swat
        self.swat_bounds = swat_bounds
        start = problem.swat_card or SWAT_START
        low, high = (
            ((SWAT_G_RANGE[0], SWAT_U_RANGE[0]), (SWAT_G_RANGE[1], SWAT_U_RANGE[1]))
            if swat_bounds
            else ((-np.inf, min(0.05, start[1])), (np.inf, np.inf))
        )
        self._swat_low = torch.tensor(low, dtype=dt, device=dev)
        self._swat_high = torch.tensor(high, dtype=dt, device=dev)

        # twin components after the first: index laws h' = M h and their refined fractions BASF
        self.twin_laws = list(problem.twin_laws)
        self.has_twin: bool = bool(self.twin_laws)

        # the vector: positions, U, isotropic U, the overall scale log k, torsions, rigid-group
        # rotations and sizes, free variables, extinction, the SWAT pair and the twin fractions
        blocks = self._blocks
        self._assemble(
            {
                **{name: blocks[name] for name in ("x", "u", "iso")},
                "lk": (torch.zeros((), dtype=dt, device=dev), 1.0),
                **{name: blocks[name] for name in ("phi", "rot", "size", "fv")},
                "ext": (torch.tensor([exti] if self.has_exti else [], dtype=dt, device=dev), 1.0),
                "swat": (torch.tensor(start if swat else [], dtype=dt, device=dev), 1.0),
                "basf": (
                    torch.as_tensor(problem.basf[: len(self.twin_laws)], dtype=dt, device=dev),
                    1.0,
                ),
            }
        )

        #: The directions of the parameter values that the site symmetry leaves without effect,
        #: ``(n_parameters, n_constrained)``: those parameters stay parameters of the optimiser,
        #: projected, and are counted neither in GooF, as SHELXL does not count them, nor in the
        #: covariance
        self.site_null = self._site_null()
        self.n_constrained = self.site_null.shape[1]
        self._cell_tensors: tuple | None = None  # (dtype, device, inverse, cell)
        self.project_swat()
        g, u = self.layout.view(self.theta0, "swat").tolist() if swat else start
        if (g, u) != tuple(start):
            log.warning(
                f"SWAT g {start[0]:g} U {start[1]:g} Å^2 of the input is outside "
                f"{low[0]:g} <= g <= {high[0]:g}, {low[1]:g} <= U <= {high[1]:g} Å^2; the "
                f"refinement starts from g {g:g} U {u:g} Å^2"
            )

    def _model(self, theta: Tensor) -> Model:
        """The model of the parameter values ``theta``, with the global parameters."""
        lay = self.layout
        model = super()._model(theta)
        ext = lay.view(theta, "ext")
        exti = torch.where(ext[0] < 0.0, 0.0, ext[0]) if self.has_exti else model.exti
        swat = lay.view(theta, "swat")
        if self.has_swat:
            low, high = self._swat_low, self._swat_high
            swat = torch.where(swat < low, low, torch.where(swat > high, high, swat))
        return model._replace(
            logk=lay.view(theta, "lk"), exti=exti, swat=swat, basf=lay.view(theta, "basf")
        )

    def parameter_label(self, index: int) -> str:
        """Name a parameter of the vector, for a log line.

        Args:
            index: Its place in the vector.

        Returns:
            The atom label, followed by its residue after an underscore when it has one, and the
            Cartesian coordinate or displacement component (``"C1 x"``, ``"O2 U23"``,
            ``"N3 Uiso"``, ``"O_HOH_301 y"``) or, after the first atom of a rigid group, the
            rotation or size (``"C29 rot z"``, ``"O41 size"``), or the block and the place in
            it for a global parameter (``"fv 1"``).
        """
        labels = [f"{a.label}_{a.residue}" if a.residue else a.label for a in self.structure.atoms]
        u = ("U11", "U22", "U33", "U12", "U13", "U23")
        for name, atoms, parts in (
            ("x", self.free, ("x", "y", "z")),
            ("u", self.aniso_idx, u),
            ("iso", self.iso_idx, ("Uiso",)),
            ("rot", self.group_first, ("rot x", "rot y", "rot z")),
            ("size", self.group_first[self.size_groups], ("size",)),
        ):
            block = self.layout[name]
            if block.start <= index < block.stop:
                row, part = divmod(index - block.start, len(parts))
                return f"{labels[atoms[row]]} {parts[part]}"
        name = next(
            n for n in self.layout.shapes if self.layout[n].start <= index < self.layout[n].stop
        )
        return f"{name} {index - self.layout[name].start}"

    def _site_null(self) -> Tensor:
        """The null directions of the maps onto the special positions, in the parameter values."""
        lay = self.layout
        rows = {
            "x": {int(a): r for r, a in enumerate(self.free)},
            "u": {int(a): r for r, a in enumerate(self.aniso_idx)},
        }
        sites = [("x", 3, index, maps) for index, maps, _ in self._special_x]
        sites += [("u", 6, index, maps) for index, maps in self._special_u]
        directions = []
        for name, width, index, maps in sites:
            for atom, m in zip(index.tolist(), maps.cpu().numpy(), strict=True):
                if atom not in rows[name]:
                    continue
                _, sv, vh = np.linalg.svd(m)
                start = lay[name].start + width * rows[name][atom]
                for v in vh[sv < 1e-6]:
                    direction = np.zeros(lay.n)
                    direction[start : start + width] = v
                    directions.append(direction)
        return torch.as_tensor(
            np.array(directions).reshape(-1, lay.n).T, dtype=torch.float64, device=self.device
        )

    @property
    def n_parameters(self) -> int:
        """Refined parameters, less those the site symmetry fixes.

        SHELXL counts the same, and in addition the free variables of ``FVAR`` that no atom uses,
        which are not parameters here.
        """
        return self.layout.n - self.n_constrained

    def enforce_xnpd(self) -> int:
        """Raise every principal mean-square displacement below the ``XNPD`` floor to it.

        Eigenvectors are kept; isotropic atoms are raised likewise. Principal values above the
        ceiling (``max_u``) are lowered to it; the number of atoms lowered is left in
        ``n_u_ceiling``.

        Returns:
            The number of atoms changed by the floor.
        """
        self.n_u_ceiling = 0
        if self.u_min is None and self.max_u is None:
            return 0
        self.fold()
        u60, uiso0 = self.layout.view(self.theta0, "u"), self.layout.view(self.theta0, "iso")
        with torch.no_grad():
            changed = 0
            if len(self.aniso_idx):
                m = u_matrix(u60)
                w, v = torch.linalg.eigh(m)
                none = torch.zeros(len(w), dtype=torch.bool, device=w.device)
                low = (w < self.u_min).any(dim=1) if self.u_min is not None else none
                high = (w > self.max_u).any(dim=1) if self.max_u is not None else none
                if bool((low | high).any()):
                    if self.u_min is not None:
                        w = torch.clamp(w, min=self.u_min)
                    if self.max_u is not None:
                        w = torch.clamp(w, max=self.max_u)
                    fixed = u_vector(v @ torch.diag_embed(w) @ v.transpose(1, 2))
                    u60[low | high] = fixed[low | high]
                    changed += int(low.sum())
                    self.n_u_ceiling += int(high.sum())
            if uiso0.numel():
                if self.u_min is not None:
                    low = uiso0 < self.u_min
                    uiso0[low] = self.u_min
                    changed += int(low.sum())
                if self.max_u is not None:
                    high = uiso0 > self.max_u
                    uiso0[high] = self.max_u
                    self.n_u_ceiling += int(high.sum())
        return changed

    def values(self) -> Tensor:
        """The values of the parameters, ``theta0 + scale * p``, without gradient.

        Returns:
            One value per parameter, in the order of the vector.
        """
        return self.theta0 + self.scale * self.p.detach()

    def set_p(self, p: Tensor) -> None:
        """Set the optimiser's parameters to ``p``; ``theta0`` and ``scale`` stay.

        Args:
            p: The new parameter vector, shaped like ``p``.
        """
        with torch.no_grad():
            self.p.copy_(p)

    def rescale(self, scale: Tensor) -> None:
        """Change the step sizes, keeping the values ``theta0 + scale * p``.

        Args:
            scale: The new step size of every parameter.
        """
        with torch.no_grad():
            self.theta0 += (self.scale - scale) * self.p
        self.scale = scale

    def set_log_scale(self, value: float) -> None:
        """Set the overall scale to ``exp(value)``, with its parameter at zero.

        Args:
            value: ``log k``.
        """
        with torch.no_grad():
            self.layout.view(self.theta0, "lk").fill_(value)
            self.p[self.layout["lk"]] = 0.0

    def project_swat(self) -> None:
        """Move a ``SWAT`` ``g`` or ``U`` beyond its bound in the parameter vector onto the bound.

        The model holds them at their bounds already; with the parameter vector on the bound,
        the next step can move them back inside. Nothing changes without ``swat_bounds``.
        """
        if not (self.has_swat and self.swat_bounds):
            return
        self.fold()
        with torch.no_grad():
            swat = self.layout.view(self.theta0, "swat")
            swat.copy_(torch.clamp(swat, self._swat_low, self._swat_high))

    def held(self) -> Tensor:
        """Which global parameters lie beyond the bound the model holds them at.

        Returns:
            A mask over the parameter vector: ``EXTI`` below 0 and a ``SWAT`` ``g`` or ``U``
            beyond its bounds, on which the model does not depend.
        """
        theta, lay = self.values(), self.layout
        out = torch.zeros(lay.n, dtype=torch.bool, device=self.device)
        if self.has_exti:
            lay.view(out, "ext")[:] = lay.view(theta, "ext") < 0
        if self.has_swat:
            swat = lay.view(theta, "swat")
            lay.view(out, "swat")[:] = (swat < self._swat_low) | (swat > self._swat_high)
        return out

    def swat_at_bound(self) -> list[bool]:
        """Whether the refined ``SWAT`` ``g`` and ``U`` are held at a bound.

        Returns:
            ``[g, U]``: with ``swat_bounds``, whether each sits on its bound; otherwise whether
            ``U`` refined below its floor (``g`` has no bound). Both ``False`` without ``SWAT``.
        """
        if not self.has_swat:
            return [False, False]
        with torch.no_grad():
            swat = self.layout.view(self.values(), "swat")
            if self.swat_bounds:
                return ((swat <= self._swat_low) | (swat >= self._swat_high)).tolist()
            return (swat < self._swat_low).tolist()

    def active_clamps(self) -> list[str]:
        """The bounds the refined global parameters sit on or beyond, which the model holds them at.

        Returns:
            One sentence for an extinction coefficient below 0 (``EXTI``) and for each ``SWAT``
            parameter held at a bound (:meth:`swat_at_bound`); empty when none is active.
        """
        theta = self.values()
        out = []
        with torch.no_grad():
            if self.has_exti and float(self.layout.view(theta, "ext")[0]) < 0.0:
                out.append(
                    f"EXTI refined to {float(self.layout.view(theta, 'ext')[0]):.4g}; held at 0"
                )
            if self.has_swat:
                swat = self.layout.view(theta, "swat")
                held = torch.clamp(swat, self._swat_low, self._swat_high).tolist()
                for k, at in enumerate(self.swat_at_bound()):
                    name, unit = ("g", "") if k == 0 else ("U", " Å^2")
                    if at and self.swat_bounds:
                        side = "lower" if held[k] == float(self._swat_low[k]) else "upper"
                        out.append(f"SWAT {name} held at its {side} bound, {held[k]:g}{unit}")
                    elif at:
                        out.append(
                            f"SWAT U refined to {float(swat[1]):.4g} Å^2; held at its "
                            f"floor, {held[1]:g} Å^2"
                        )
        return out

    @property
    def log_k(self) -> torch.Tensor:
        """Overall scale, in log space."""
        return self.unpack().logk

    @property
    def exti(self) -> torch.Tensor:
        """SHELX extinction coefficient, kept non-negative; zero without an ``EXTI`` card."""
        return self.unpack().exti

    @property
    def basf(self) -> torch.Tensor:
        """Twin fractions of the components after the first."""
        return self.unpack().basf

    @property
    def swat(self) -> torch.Tensor:
        """Diffuse-solvent ``(g, U)``; empty without ``SWAT``.

        Held in the bounds (``swat_bounds``); otherwise ``U`` is kept at or above the smaller of
        0.05 Å^2 and the input's ``U``.
        """
        return self.unpack().swat

    def sump_deviations(self, fv: torch.Tensor) -> torch.Tensor:
        """``(sum_i m_i FVAR(k_i) - c) / sigma`` of every ``SUMP`` card.

        Args:
            fv: The refined free variables, ``Model.fv``.

        Returns:
            One deviation per ``SUMP`` card.
        """

        def free_variable(k: int) -> Tensor:  # the file's value when no atom uses FVAR k
            return fv[self.fv_index.index(k)] if k in self.fv_index else self._fixed_fv[k - 1]

        return (
            torch.stack(
                [
                    torch.as_tensor(
                        (sum(m * free_variable(k) for m, k in card.terms) - card.target)
                        / card.sigma
                    )
                    for card in self.sump
                ]
            )
            if self.sump
            else fv.new_zeros(0)
        )

    def sump_curvature(self) -> torch.Tensor:
        """Gauss-Newton curvature ``sum m_i^2 / sigma^2`` of ``SUMP`` on each refined variable.

        Returns:
            One value per refined free variable.
        """
        out = self.theta0.new_zeros(len(self.fv_index))
        for card in self.sump:
            for m, k in card.terms:
                if k in self.fv_index:
                    out[self.fv_index.index(k)] += (m / card.sigma) ** 2
        return out

    def lattice_shift(self, d: torch.Tensor) -> torch.Tensor:
        """The lattice vector nearest to each Cartesian difference (no gradient).

        Args:
            d: Cartesian differences, ``(..., 3)``.

        Returns:
            The lattice vectors, same shape.
        """
        cached, cell = self._cell_tensors, self.structure.cell
        if cached is None or cached[0] != d.dtype or cached[1] != d.device:
            cached = self._cell_tensors = (
                d.dtype,
                d.device,
                torch.tensor(cell.inverse, dtype=d.dtype, device=d.device),
                torch.tensor(cell.matrix, dtype=d.dtype, device=d.device),
            )
        _, _, inverse, matrix = cached
        return torch.round(d.detach() @ inverse) @ matrix


def missing_dispersion(structure: Structure, radiation: str | None = None) -> list[str]:
    """Elements of an X-ray model with neither a DISP card nor explicit SFAC dispersion.

    SHELXL and Olex2 then use International Tables f', f''; the engine has no such table, so a
    model compared with them must carry the cards.

    Args:
        structure: Parsed SHELX model.
        radiation: ``"xray"`` or ``"electron"``; ``None`` or ``"auto"`` follows the ``CELL``
            wavelength.

    Returns:
        The sorted upper-case symbols; empty for electrons.
    """
    if electron_radiation(structure, radiation):
        return []
    return sorted({a.element.upper() for a in structure.atoms} - set(structure.dispersion))


def check_dispersion(structure: Structure, radiation: str | None = None) -> None:
    """Refuse an X-ray model without dispersion for some element (``missing_dispersion``).

    Args:
        structure: Parsed SHELX model.
        radiation: ``"xray"`` or ``"electron"``; ``None`` or ``"auto"`` follows the ``CELL``
            wavelength.

    Raises:
        UnsupportedModel: SHELXL would silently apply International Tables values instead.
    """
    missing = missing_dispersion(structure, radiation)
    if missing:
        raise UnsupportedModel(
            "X-ray model without DISP for "
            + " ".join(missing)
            + ": SHELXL would apply International Tables values"
        )
