"""``DynamicalModel``: Bloch-wave intensities and refinement of a frame-wise 3D ED data set.

Built on :class:`~formfactory.refine.dynamical.data.EDData` and
:class:`~formfactory.refine.dynamical.solver.BlochSolver`. The parametrisation is
:class:`~formfactory.refine.parameters.StructureParameters`; per-crystal
thickness, tilt and beam spread are this class's own parameters. The structure-factor sum is
the diffraction engine's
:class:`~formfactory.formfactors.structurefactor.kernel.StructureFactors` over the electron
form-factor table of ``scattering``, evaluated per symmetry image so that an aspherical ``.tsc``
follows the symmetry.
"""

from __future__ import annotations

import logging
import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, ClassVar, Literal

import numpy as np
import torch

from formfactory.core.device import Precision, parse_device
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.structurefactor.kernel import StructureFactors
from formfactory.refine.dynamical.bloch import (
    INSTABILITY,
    excitation_errors,
    jana_variance,
    observed_amplitudes,
    r_factors,
    relativistic_gamma,
    rotate_about,
    voltage_from_wavelength,
)
from formfactory.refine.dynamical.data import EDData, index_sphere
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.dynamical.solver import BlochSolver
from formfactory.refine.minimise import lbfgs_minimise
from formfactory.refine.options import D, default
from formfactory.refine.parameters import Constraints, StructureParameters
from formfactory.refine.refined import RefinedModel
from formfactory.structure.cell import adp_cartesian_to_cif

if TYPE_CHECKING:
    from formfactory.core.device import Comm
    from formfactory.formfactors.scattering.provider import FormFactorSource
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)

#: the starting thickness of a crystal, Å
THICKNESS = default("thickness", D)


def with_coordinates(
    structure: Structure,
    frac: np.ndarray | None = None,
    aniso: np.ndarray | None = None,
    uiso: np.ndarray | None = None,
) -> Structure:
    """A copy of ``structure`` with new coordinates and displacement parameters.

    Args:
        structure: The model.
        frac: Fractional coordinates, ``(n, 3)``, one row per atom; unchanged when ``None``.
        aniso: CIF ``U^ij``, ``(n, 3, 3)``, taken by the atoms that have a tensor.
        uiso: ``U_iso``, ``(n,)``, taken by the atoms that have no tensor but a ``U_iso`` of
            their own; a riding atom keeps its negative code.

    Returns:
        The structure with the new values and the other fields as they were.
    """
    atoms = []
    for i, atom in enumerate(structure.atoms):
        changes: dict[str, Any] = {}
        if frac is not None:
            changes["frac"] = np.array(frac[i])
        if atom.aniso is not None and aniso is not None:
            changes["aniso"] = np.array(aniso[i])
        elif atom.aniso is None and atom.uiso is not None and atom.uiso >= 0 and uiso is not None:
            changes["uiso"] = float(uiso[i])
        atoms.append(replace(atom, **changes))
    return replace(structure, atoms=tuple(atoms))


@dataclass(frozen=True)
class DynamicalState:
    """The atoms, thickness parameters and solver of a :class:`DynamicalModel` at one moment.

    Attributes:
        structure: The structure with the refined coordinates and displacement parameters.
        refined: The same as a :class:`~formfactory.refine.refined.RefinedModel`, in the
            cell of the data, for the output writers.
        tensors: The thickness, thickness tilt and mosaic spread.
        solver: The solver of the Bloch matrices, ``eigh`` or ``matrix_exp``.
    """

    TENSORS: ClassVar[tuple[str, ...]] = ("thickness", "thickness_tilt", "mosaic")

    structure: Structure
    refined: RefinedModel
    tensors: dict[str, torch.Tensor]
    solver: Literal["eigh", "matrix_exp"]


class DynamicalModel:
    """Dynamical (Bloch-wave) intensities of a frame-wise 3D ED data set, with autodiff.

    ``model.intensities()`` returns ``I_calc`` for every refined reflection; the coordinates,
    ADPs, occupancies and thickness are ``torch`` leaves, so :meth:`refine` can drive an L-BFGS on
    ``sum w (F_o - sqrt(s_f I_calc))^2`` with gradients from autodiff.

    The per-frame scale factors ``s_f`` are not parameters: for a fixed model they minimise the
    target in closed form (the residual is linear in ``sqrt(s_f)``), so they are profiled out
    inside every function evaluation, as in Jana's "optimise scales" step.

    Args:
        structure: Parsed SHELX model (cell, symmetry operations, atoms).
        data: The frame-wise 3D ED intensities to refine against.
        settings: Cut-offs and integration settings; defaults if omitted.
        device: Torch device; ``"auto"`` is a GPU if there is one.
        scattering: Electron scattering-factor provider; the ``SFAC`` coefficients of
            ``structure`` through :func:`~formfactory.formfactors.scattering.iam.iam_form_factors`
            if omitted.
        thickness: Initial crystal thickness, Å; one value, or one per crystal.
        voltage_kv: Accelerating voltage, kV; derived from ``data.wavelength`` if omitted.
        occupancy_convention: ``"cif"`` (occupancy 1 on a special position, the multiplicity left
            to the program; the models converted from Jana/CIF deposits) or ``"shelx"`` (the
            site-symmetry factor already in the occupancy, e.g. 0.5 on a two-fold, as a native
            SHELX ``.ins`` carries it).

    Raises:
        ValueError: ``occupancy_convention`` is not ``"cif"`` or ``"shelx"``.
    """

    def __init__(
        self,
        structure: Structure,
        data: EDData,
        *,
        settings: DynamicalSettings | None = None,
        device: str = "auto",
        scattering: FormFactorSource | None = None,
        thickness: float | Sequence[float] | np.ndarray = THICKNESS,
        voltage_kv: float | None = None,
        occupancy_convention: str = "cif",
    ) -> None:
        if occupancy_convention not in ("cif", "shelx"):
            raise ValueError(
                f"occupancy_convention must be 'cif' or 'shelx', not {occupancy_convention!r}"
            )
        self.occupancy_convention = occupancy_convention

        self.structure = structure
        self.data = data
        self.settings = settings or DynamicalSettings()
        if scattering is None:
            # iam_form_factors takes its electron branch from the structure's wavelength
            electron_structure = replace(structure, wavelength=float(data.wavelength))
            scattering = iam_form_factors(electron_structure, anomalous=False)
        self.scattering = scattering
        self.sfac_warned = False  # the X-ray-wavelength SFAC warning is given once per model
        self.device = torch.device(parse_device(device))
        self.real_dtype = self.settings.precision.dtype
        self.complex_dtype = (
            torch.complex128 if self.real_dtype == torch.float64 else torch.complex64
        )

        self.A, self.B = data.cell.matrix.T, data.cell.inverse
        self.volume = float(abs(np.linalg.det(self.A)))
        self.wavelength = float(data.wavelength)
        self.voltage_kv = (
            voltage_kv if voltage_kv is not None else voltage_from_wavelength(self.wavelength)
        )
        self.gamma = relativistic_gamma(self.voltage_kv)

        self._build_structure_parameters(thickness)
        self._build_reflection_selection()
        self._build_difference_grid()
        self._build_frames()

    @property
    def blocks(self) -> list[dict]:
        """The integration blocks, with the beam list, owning frame and tensors of their solve.

        Assigning a list (as ``formfactory.refine.dynamical.parallel.shard_model`` does) drops the
        solvers built for the previous one.
        """
        return self._blocks

    @blocks.setter
    def blocks(self, value: list[dict]) -> None:
        self._blocks = value
        self._solvers: dict[str, BlochSolver] = {}

    @property
    def solver(self) -> BlochSolver:
        """The Bloch-wave solver of ``blocks`` for ``settings.solver``, built on its first use."""
        kind = self.settings.solver
        if kind not in self._solvers:
            self._solvers[kind] = BlochSolver(
                self._blocks,
                self.settings,
                wavelength=self.wavelength,
                grid_size=self.grid_size,
                mosaic_direction=self.mosaic_direction,
                frame_alpha=self.frame_alpha,
                frame_crystal=self.frame_crystal,
                real_dtype=self.real_dtype,
                device=self.device,
            )
        return self._solvers[kind]

    @property
    def scattering(self) -> FormFactorSource:
        """The electron scattering-factor provider; assigning one drops the cached table."""
        return self._scattering

    @scattering.setter
    def scattering(self, value: FormFactorSource) -> None:
        self._scattering = value
        self._factors: StructureFactors | None = None

    # ---------------------------------------------------------------- set-up
    def _build_structure_parameters(self, thickness: float | Sequence[float] | np.ndarray) -> None:
        atoms = self.structure.atoms
        self.elements = [a.element for a in atoms]
        # the structure parameters are in the cell of the data, the Cartesian frame of q
        # (self.A, self.B), not in the model's own cell
        self._param_cell = self.data.cell
        self._factors = None
        self._param_structure = replace(
            self.structure, cell=self._param_cell, wavelength=self.wavelength
        )
        self._params = StructureParameters(
            Constraints.of(self._param_structure, riding="translate"),
            device=str(self.device),
            precision=Precision.DOUBLE,
            occupancy_convention=self.occupancy_convention,
        )
        value = np.atleast_1d(np.asarray(thickness, dtype=float))
        n_crystals = int(self.data.crystals.max()) + 1
        if len(value) == 1:
            value = np.repeat(value, n_crystals)
        dt, dev = self.real_dtype, self.device
        self.thickness = torch.tensor(value, requires_grad=True, dtype=dt, device=dev)
        self.thickness_tilt = torch.zeros(n_crystals, requires_grad=True, dtype=dt, device=dev)
        self.mosaic = torch.full(
            (n_crystals,),
            math.radians(self.settings.mosaic),
            requires_grad=True,
            dtype=dt,
            device=dev,
        )
        self.frame_alpha = torch.tensor(
            np.radians([f.alpha for f in self.data.frames]), dtype=dt, device=dev
        )
        self.frame_crystal = torch.tensor(self.data.crystals, dtype=torch.long, device=self.device)

    def _build_reflection_selection(self) -> None:
        """The measured reflections the least squares sees (``R_Sg``/``D_Sg`` criteria).

        Palatinus, Petříček & Corrêa, Acta Cryst. A71, 235 (2015), eqs. 8-9; Klar et al.,
        Nat. Chem. 15, 848 (2023), Methods.
        """
        s = self.settings
        d = self.data
        g = d.hkl @ self.B.T
        gn = np.linalg.norm(g, axis=1)
        n = d.beam_directions()
        self.axes = np.array([d.rotation_axis(k) for k in range(int(d.crystals.max()) + 1)])
        axis_of_frame = self.axes[d.crystals]
        self.beams = n
        self.axis_of_frame = axis_of_frame
        sg = excitation_errors(g, n[d.frame_index], self.wavelength)
        phi = np.radians(np.array([f.precession for f in d.frames]))[d.frame_index]
        axis = axis_of_frame[d.frame_index]
        g_perp = np.linalg.norm(g - np.einsum("ij,ij->i", g, axis)[:, None] * axis, axis=1)
        sg_max = g_perp * phi
        with np.errstate(divide="ignore", invalid="ignore"):
            rsg = np.abs(sg) / np.where(sg_max > 0, sg_max, np.inf)
        self.systematic_absence = self.structure.operations.absent(d.hkl)
        crystal = d.crystals[d.frame_index]
        rsg_max = np.atleast_1d(np.asarray(s.rsg_max, dtype=float))
        dsg_min = np.atleast_1d(np.asarray(s.dsg_min, dtype=float))
        rsg_limit = rsg_max[crystal] if rsg_max.size > 1 else rsg_max[0]
        dsg_limit = dsg_min[crystal] if dsg_min.size > 1 else dsg_min[0]
        g_max_refine = np.atleast_1d(
            np.asarray(s.g_max if s.g_max_refine is None else s.g_max_refine, dtype=float)
        )
        g_max_limit = g_max_refine[crystal] if g_max_refine.size > 1 else g_max_refine[0]
        self.used = (
            ~self.systematic_absence
            & (np.abs(sg) <= s.sg_refine)
            & (rsg <= rsg_limit)
            & (sg_max - np.abs(sg) >= dsg_limit)
            & (gn <= g_max_limit)
        )

    def _build_difference_grid(self) -> None:
        """Dense index map for ``U_(g-h)``: every difference of two beams is within 2 g_max."""
        self.grid_hkl, limit = index_sphere(self.B, 2 * self.settings.g_max)
        self.grid_limit = limit
        shape = 2 * limit + 1
        self.grid_shape = tuple(int(x) for x in shape)
        self.grid_flat = torch.tensor(
            self._flat_index(self.grid_hkl), dtype=torch.long, device=self.device
        )
        self.grid_size = int(np.prod(shape))

    def _flat_index(self, hkl: np.ndarray) -> np.ndarray:
        limit, shape = self.grid_limit, self.grid_shape
        return (
            ((hkl[..., 0] + limit[0]) * shape[1] + hkl[..., 1] + limit[1]) * shape[2]
            + hkl[..., 2]
            + limit[2]
        )

    def _directions_at(self, alpha: np.ndarray, frame: int) -> np.ndarray:
        """Unit beam directions at goniometer angles ``alpha`` (degrees), for one frame."""
        return rotate_about(
            self.beams[frame],
            self.axis_of_frame[frame],
            np.radians(alpha - self.data.frames[frame].alpha),
        )

    def _build_frames(self) -> None:
        s, d = self.settings, self.data
        K = 1.0 / self.wavelength
        cand_hkl, _ = index_sphere(self.B, s.g_max)
        cand_g = cand_hkl @ self.B.T
        cand_key = {tuple(int(x) for x in h): i for i, h in enumerate(cand_hkl)}
        zero = cand_key[(0, 0, 0)]
        cand_q = np.einsum("ij,ij->i", cand_g, cand_g) / (2 * K)
        beams = self.beams

        self.blocks = []
        used_idx = np.flatnonzero(self.used)
        by_frame: dict[int, np.ndarray] = {
            f: used_idx[d.frame_index[used_idx] == f] for f in range(d.n_frames)
        }
        self.n_used = len(used_idx)
        self.used_index = used_idx
        position = {int(r): i for i, r in enumerate(used_idx)}
        in_block = np.zeros(len(used_idx), dtype=bool)
        for f, frame in enumerate(d.frames):
            span = 2 * frame.precession
            n_steps = max(2, int(round(s.steps_per_degree * span)))
            offsets = np.linspace(-frame.precession, frame.precession, n_steps)
            directions = self._directions_at(frame.alpha + offsets, f)
            sg = cand_g @ directions.T - cand_q[:, None]  # (n_cand, n_steps)
            active = np.abs(sg) <= s.sg_matrix
            rows = by_frame[f]
            want = np.array([cand_key[tuple(int(x) for x in h)] for h in d.hkl[rows]])
            for start in range(0, n_steps, s.block):
                stop = min(start + s.block, n_steps)
                sel = np.flatnonzero(active[:, start:stop].any(axis=1))
                sel = np.unique(np.concatenate([[zero], sel]))
                order = np.argsort(sel != zero, kind="stable")  # transmitted beam first
                sel = sel[order]
                lookup = {int(v): i for i, v in enumerate(sel)}
                present = np.array([lookup.get(int(w), -1) for w in want])
                keep = present >= 0
                in_block[[position[int(r)] for r in rows[keep]]] = True
                block_hkl = cand_hkl[sel]
                diff = block_hkl[:, None, :] - block_hkl[None, :, :]
                self.blocks.append(
                    {
                        "frame": f,
                        "hkl": block_hkl,
                        "flat": torch.tensor(
                            self._flat_index(diff), dtype=torch.long, device=self.device
                        ),
                        "g": torch.tensor(cand_g[sel], dtype=self.real_dtype, device=self.device),
                        "q": torch.tensor(cand_q[sel], dtype=self.real_dtype, device=self.device),
                        "directions": torch.tensor(
                            directions[start:stop], dtype=self.real_dtype, device=self.device
                        ),
                        "row": torch.tensor(present[keep], dtype=torch.long, device=self.device),
                        "target": torch.tensor(
                            [position[int(r)] for r in rows[keep]],
                            dtype=torch.long,
                            device=self.device,
                        ),
                        "n_steps": n_steps,
                        "crystal": int(d.crystals[f]),
                    }
                )
        dt, dev = self.real_dtype, self.device
        # the beam spread tilts the beam in the plane of the beam and the frame's rotation axis
        tilt_normal = np.cross(beams, self.axis_of_frame)
        tilt_normal /= np.linalg.norm(tilt_normal, axis=1)[:, None]
        self.mosaic_direction = torch.tensor(np.cross(beams, tilt_normal), dtype=dt, device=dev)
        self.frame_of_used = torch.tensor(d.groups[used_idx], dtype=torch.long, device=self.device)
        self.n_groups = int(d.groups.max()) + 1
        g_used = d.hkl[used_idx] @ self.B.T
        axis_used = self.axis_of_frame[d.frame_index[used_idx]]
        perp = np.linalg.norm(
            g_used - np.einsum("ij,ij->i", g_used, axis_used)[:, None] * axis_used, axis=1
        )
        span_rad = np.radians([2 * d.frames[f].precession for f in d.frame_index[used_idx]])
        corrected = (
            np.zeros(len(used_idx), dtype=bool)
            if d.lorentz is None
            else d.lorentz[d.frame_index[used_idx]]
        )
        self.lorentz_factor = torch.tensor(
            np.where(corrected, perp * span_rad, 1.0),
            dtype=self.real_dtype,
            device=self.device,
        )
        if not in_block.all():
            log.warning(
                "%d refined reflections are in no integration block (|S_g| > sg_matrix at every "
                "integration point of their frame) and are left out of the least squares",
                int((~in_block).sum()),
            )
        self.target_mask = torch.tensor(in_block, dtype=self.real_dtype, device=self.device)
        self.obs = torch.tensor(d.intensity[used_idx], dtype=self.real_dtype, device=self.device)
        self.sig = torch.tensor(d.sigma[used_idx], dtype=self.real_dtype, device=self.device)

    # ---------------------------------------------------------------- physics
    def electron_structure_factors(self, hkl: np.ndarray | None = None) -> torch.Tensor:
        """``F_e(h)`` in Å for the difference grid (or any given indices), all symmetry images.

        Every image's contribution is summed by
        :class:`~formfactory.formfactors.structurefactor.kernel.StructureFactors`, as in the
        diffraction engine, from the Cartesian positions and ``U`` of the structure parameters
        (special-position projection included). The table of the default grid depends on neither
        coordinates nor ``U``, so it is built once and kept until ``scattering`` or the
        structure parameters are replaced.

        ``scattering`` is evaluated once per symmetry image with that image's rotated Miller
        index: an aspherical form factor depends on the direction of ``h``, so the symmetry image
        of atom A scatters as ``f_A(R^T h)``, not ``f_A(h)``.

        Args:
            hkl: Miller indices, shape ``(n, 3)``; the dense difference grid
                (``grid_hkl``) when omitted.

        Returns:
            Complex electron structure factors, shape ``(n,)``.
        """
        h = self.grid_hkl if hkl is None else np.asarray(hkl, dtype=int)
        if hkl is not None:
            return self._tabulate(h).fc().to(self.complex_dtype)
        if self._factors is None:
            self._factors = self._tabulate(h)
        return self._factors.fc().to(self.complex_dtype)

    def _tabulate(self, hkl: np.ndarray) -> StructureFactors:
        """The structure-factor sum over ``hkl`` with ``scattering`` tabulated for it."""
        factors = StructureFactors(self._param_structure, hkl, self._params)
        factors.set_form_factors(self.scattering, dtype="float64")
        return factors

    def potential_grid(self) -> torch.Tensor:
        """``U_g`` on the flattened dense difference grid, Å^-2, zero outside ``2 g_max``.

        Returns:
            The potential, complex, shape ``(grid_size,)``.
        """
        # The crystallographic structure factor is F(h) = int rho exp(+2 pi i h.r), so the
        # inverse transform is rho(r) = (1/V) sum_h F(h) exp(-2 pi i h.r).  The Bloch-wave
        # expansion writes the potential as U(r) = sum_g U_g exp(+2 pi i g.r), hence
        # U_g = gamma F_e(-g) / (pi V) -- the conjugate of F_e(g) for a real potential.
        u = self.gamma / (math.pi * self.volume) * self.electron_structure_factors().conj()
        if self.settings.absorption:
            u = u * (1.0 + 1j * self.settings.absorption)
        out = torch.zeros(self.grid_size, dtype=self.complex_dtype, device=self.device)
        return out.index_put_((self.grid_flat,), u)

    def intensities(self, *, checkpoint: bool | None = None) -> torch.Tensor:
        """``I_calc`` (Bloch, unscaled) for every refined reflection, from :attr:`solver`.

        Args:
            checkpoint: Gradient checkpointing over each integration block (memory for
                compute); ignored when no gradient is tracked. Defaults to
                ``formfactory.refine.dynamical.settings.DynamicalSettings.no_checkpoint``.

        Returns:
            Calculated intensities, shape ``(n_used,)``.
        """
        if checkpoint is None:
            checkpoint = not self.settings.no_checkpoint
        potential = self.potential_grid()
        potential = torch.cat([potential, potential.new_zeros(1)])  # the slot padding reads
        return self.solver.intensities(
            potential,
            self.thickness,
            self.thickness_tilt,
            self.mosaic,
            self.n_used,
            checkpoint,
        )

    # ---------------------------------------------------------------- least squares
    def frame_scales(self, calculated: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        """Closed-form per-frame scale: ``sqrt(s_f) = sum w F_o F_c / sum w F_c^2``.

        Args:
            calculated: Unscaled calculated intensities, shape ``(n_used,)``.
            weight: Least-squares weight of every reflection, shape ``(n_used,)``.

        Returns:
            Scale factor of every group (``formfactory.refine.dynamical.data.EDData.groups``), shape
            ``(n_groups,)``.
        """
        f_obs, _ = observed_amplitudes(self.obs, self.sig)
        f_calc = torch.sqrt(torch.clamp(calculated, min=1e-30))
        num = torch.zeros(self.n_groups, dtype=self.real_dtype, device=self.device)
        den = torch.zeros_like(num)
        num = num.index_add(0, self.frame_of_used, weight * f_obs * f_calc)
        den = den.index_add(0, self.frame_of_used, weight * f_calc**2)
        return (num / torch.clamp(den, min=1e-30)) ** 2

    def weights(self, instability: float = INSTABILITY) -> torch.Tensor:
        """Jana's ``w = (sigma(F_o)^2 + (u F_o)^2)^(-1)`` for a refinement on ``F``.

        ``F_o`` and ``sigma(F_o)`` are those of
        :func:`~formfactory.refine.dynamical.bloch.observed_amplitudes`.

        Args:
            instability: Jana's instability factor ``u``.

        Returns:
            The least-squares weight of every reflection, shape ``(n_used,)``; zero for a
            reflection with no uncertainty and no intensity.
        """
        _, variance = jana_variance(self.obs, self.sig, instability)
        return torch.where(variance > 0, self.target_mask / variance, torch.zeros_like(variance))

    def residuals(self, *, checkpoint: bool | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Weighted ``F`` residuals, per-frame scales profiled out.

        Args:
            checkpoint: Forwarded to :meth:`intensities`.

        Returns:
            ``(sqrt(w) (F_obs - F_calc), I_calc_scaled)``.
        """
        calculated = self.intensities(checkpoint=checkpoint) * self.lorentz_factor
        weight = self.weights()
        scale = self.frame_scales(calculated, weight)
        scaled = scale[self.frame_of_used] * calculated
        f_obs, _ = observed_amplitudes(self.obs, self.sig)
        f_calc = torch.sqrt(torch.clamp(scaled, min=1e-30))
        return torch.sqrt(weight) * (f_obs - f_calc), scaled

    def report(self, scaled: torch.Tensor | None = None) -> dict[str, float]:
        """``formfactory.refine.dynamical.bloch.r_factors`` of the current model.

        Args:
            scaled: Scaled calculated intensities; recomputed (no grad) when omitted.

        Returns:
            ``Robs``/``Rall``, ``wRobs``/``wRall``, ``wRIobs``/``wRIall``, ``n_obs`` and ``n_all``
            over every reflection the model calculates (``used_index``), those that
            ``target_mask`` leaves out of the least squares included: held-out (free)
            reflections, those of excluded frames and those in no integration block. They are
            on the frame scales fitted to the reflections in the least squares, zero for a frame
            with none.
        """
        if scaled is None:
            with torch.no_grad():
                _, scaled = self.residuals(checkpoint=False)
        return r_factors(
            self.data.intensity[self.used_index],
            self.data.sigma[self.used_index],
            scaled.detach().cpu().numpy(),
        )

    # ---------------------------------------------------------------- refinement
    #: parameters the least squares can vary, with the object ("params" or the model itself)
    #: and attribute they live in
    PARAMETER_NAMES: dict[str, tuple[tuple[str, str], ...]] = {
        "positions": (("params", "px"),),
        "adps": (("params", "pu6"), ("params", "piso")),
        "thickness": (
            ("model", "thickness"),
            ("model", "thickness_tilt"),
            ("model", "mosaic"),
        ),
    }

    #: largest shift of a parameter per unit step of :meth:`refine`'s preconditioned variables, in
    #: the parameter's own units (Å, Å^2, rad, or dimensionless); a vanishing gradient near
    #: convergence would otherwise make one unit step astronomically large
    MAX_UNIT_STEP: dict[str, float] = {
        "px": 0.1,
        "pu6": 0.1,
        "piso": 0.1,
        "thickness": 1000.0,
        "thickness_tilt": 0.5,
        "mosaic": 1e-3,
    }

    #: the block of the structure parameters' vector ``p`` that each of their names stands for
    PARAMETER_BLOCKS: dict[str, str] = {"px": "x", "pu6": "u", "piso": "iso"}

    def _read(self, tag: str, name: str) -> torch.Tensor:
        """The value of a :attr:`PARAMETER_NAMES` entry."""
        if tag == "params":
            return self._params.layout.view(self._params.p, self.PARAMETER_BLOCKS[name])
        return getattr(self, name)

    def _grad(self, tag: str, name: str) -> torch.Tensor | None:
        """The gradient of a :attr:`PARAMETER_NAMES` entry, ``None`` before a backward pass."""
        if tag == "params":
            grad = self._params.p.grad
            return (
                None
                if grad is None
                else self._params.layout.view(grad, self.PARAMETER_BLOCKS[name])
            )
        return getattr(self, name).grad

    def _assign(self, values: dict[tuple[str, str], torch.Tensor]) -> None:
        """Set :attr:`PARAMETER_NAMES` entries to tensors, which may carry gradient."""
        p = self._params.p.detach().clone() if any(tag == "params" for tag, _ in values) else None
        for (tag, name), value in values.items():
            if tag == "params":
                assert p is not None  # created above whenever an entry belongs to the structure
                self._params.layout.view(p, self.PARAMETER_BLOCKS[name]).copy_(value)
            else:
                setattr(self, name, value)
        if p is not None:
            self._params.p = p

    def _entries(self, positions: bool, adps: bool, thickness: bool) -> list[tuple[str, str]]:
        """``(owner, attribute)`` pairs of the requested groups, in ``PARAMETER_NAMES`` order."""
        out: list[tuple[str, str]] = []
        for flag, group in zip(
            (positions, adps, thickness), self.PARAMETER_NAMES.values(), strict=True
        ):
            if flag:
                out.extend(group)
        return out

    def refine(
        self,
        *,
        positions: bool = True,
        adps: bool = True,
        thickness: bool = True,
        iterations: int = 20,
        comm: Comm | None = None,
    ) -> None:
        """L-BFGS on the weighted least squares; per-frame scales are profiled out.

        Coordinates, ADPs, a thickness in Å and a tilt in radians differ by orders of magnitude,
        so each group is refined in units of its own initial root-mean-square gradient (at most
        ``MAX_UNIT_STEP``), and the first L-BFGS step moves every group by a comparable
        amount; what is stored afterwards is in the original units. Special-position projection
        is enforced on every evaluation.

        Args:
            positions: Refine fractional coordinates.
            adps: Refine anisotropic and isotropic ``U``.
            thickness: Refine the per-crystal thickness (with its tilt and mosaic spread).
            iterations: Maximum L-BFGS iterations.
            comm: The ranks holding disjoint frames
                (``formfactory.refine.dynamical.parallel.shard_model``): the gradients and the loss
                of each evaluation are summed across them, so that they take the same L-BFGS steps
                as one unsharded model; a rank that holds no frame adds zero. One process
                holding every frame when omitted.

        If the gradient, summed over the ranks, is not finite with ``eigh`` at an evaluation, the
        model switches to the ``matrix_exp`` solver on every rank, warns and evaluates again.

        Raises:
            FloatingPointError: The gradient is not finite with the ``matrix_exp`` solver either.
        """
        entries = self._entries(positions, adps, thickness)
        base = {e: self._read(*e).detach().clone() for e in entries}
        self._params.p = self._params.p.detach().clone().requires_grad_(True)
        for tag, name in entries:
            if tag == "model":
                setattr(self, name, base[tag, name].clone().requires_grad_(True))

        def summed(grads: list[torch.Tensor | None]) -> list[torch.Tensor | None]:
            for grad in grads:
                if comm is not None and grad is not None:
                    comm.sum_(grad)
            return grads

        def backward(loss: torch.Tensor, leaves: Iterable[torch.Tensor]) -> None:
            # the loss of a rank that holds no frame does not depend on the leaves
            if loss.requires_grad:
                loss.backward()
            for leaf in leaves:
                if leaf.grad is None:
                    leaf.grad = torch.zeros_like(leaf)

        def gradients() -> list[torch.Tensor | None]:
            residual, _ = self.residuals()
            backward(
                (residual**2).sum(),
                [self._params.p, *(getattr(self, name) for tag, name in entries if tag == "model")],
            )
            return summed([self._grad(tag, name) for tag, name in entries])

        def finite(grads: list[torch.Tensor | None]) -> bool:
            return all(g is None or bool(torch.isfinite(g).all()) for g in grads)

        def switch_solver() -> None:
            log.warning(
                "eigh gave a non-finite gradient (degenerate beams); "
                "switching to the matrix exponential"
            )
            self.settings = replace(self.settings, solver="matrix_exp")

        grads = gradients()
        if not finite(grads):
            if not self.solver.hermitian:
                raise FloatingPointError("the gradient of the least squares is not finite")
            switch_solver()
            self._params.p.grad = None
            for tag, name in entries:
                if tag == "model":
                    getattr(self, name).grad = None
            grads = gradients()
        scales = {}
        for (tag, name), grad in zip(entries, grads, strict=True):
            rms = float((grad**2).mean().sqrt()) if grad is not None else 0.0
            scales[tag, name] = min(1.0 / rms, self.MAX_UNIT_STEP[name]) if rms > 0 else 0.0

        theta = {e: torch.zeros_like(base[e], requires_grad=True) for e in entries if scales[e] > 0}
        if not theta:
            return

        def apply() -> None:
            self._assign({e: base[e] + scales[e] * value for e, value in theta.items()})

        def evaluate() -> torch.Tensor:
            apply()
            value, _ = self.residuals()
            loss = (value**2).sum()
            backward(loss, theta.values())
            if comm is not None:
                loss = loss.detach().clone()
                comm.sum_(loss)
            if not finite(summed([leaf.grad for leaf in theta.values()])):
                if not self.solver.hermitian:
                    raise FloatingPointError("the gradient of the least squares is not finite")
                switch_solver()
                for leaf in theta.values():
                    leaf.grad = None
                return evaluate()
            return loss

        lbfgs_minimise(list(theta.values()), evaluate, iterations=iterations)
        with torch.no_grad():
            apply()
        # back to plain leaves, so the next call can start over
        self._params.p = self._params.p.detach().clone().requires_grad_(True)
        for tag, name in entries:
            if tag == "model":
                setattr(self, name, getattr(self, name).detach().clone().requires_grad_(True))

    def snapshot(self) -> DynamicalState:
        """The atoms, the thickness parameters and the solver as they are now.

        Returns:
            The state, which ``restore`` puts back and whose ``refined`` the output writers
            read.
        """
        frac, u_cart = self._params.refined()
        uiso = self._params.u6()[:, 0].detach().cpu().numpy()  # isotropic atoms: U11 = U_iso
        structure = with_coordinates(
            self.structure, frac, adp_cartesian_to_cif(u_cart, self._param_cell), uiso
        )
        with torch.no_grad():
            occupancy = self._params.occupancies().cpu().numpy()
        refined = RefinedModel(
            replace(structure, cell=self._param_cell),
            frac,
            u_cart,
            occupancy,
            tuple(int(i) for i in self._params.ride),
        )
        return DynamicalState(
            structure,
            refined,
            {key: getattr(self, key).detach().clone() for key in DynamicalState.TENSORS},
            self.settings.solver,
        )

    def restore(self, state: DynamicalState) -> None:
        """Put the atoms, the thickness parameters and the solver of a :meth:`snapshot` back.

        Args:
            state: The state of this model.
        """
        self.structure = state.structure
        self._build_structure_parameters(state.tensors["thickness"].cpu().numpy())
        for key, value in state.tensors.items():
            setattr(self, key, value.clone().requires_grad_(True))
        self.settings = replace(self.settings, solver=state.solver)
