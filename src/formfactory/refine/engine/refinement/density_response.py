"""The density-response term of the least squares, an opt-in ``Engine`` option.

Hirshfeld atom refinement holds the form factors fixed while the atoms move, so its converged
model is a fixed point of the HAR loop, not a stationary point of the objective ``S(x, f(x))``.
The term adds the missing part of the gradient, ``v = Re sum_h (dS/dF_h) dV_h/dx``, evaluated at
the start of every macrocycle from one backward pass of the density model; the macrocycle then
minimises ``S(x; f frozen) + v . (x - x0)``. The derivative follows the form factors of
:func:`formfactory.formfactors.scattering.ml.expansion_form_factors` and the engine's structure
factor: every asymmetric-unit atom takes its form factor from its own copy in the system its
form factor was predicted from, rotated to the other symmetry images through the rotated
scattering vectors. With ``partition="ri"`` (:class:`RIDensityResponse`) that form factor depends
on the geometry through the copy's own coefficients; with ``partition="hirshfeld"``
(:class:`HirshfeldDensityResponse`) through every coefficient and position of the system, by the
derivative of its tabulated Hirshfeld quadrature
(:class:`~formfactory.refine.engine.refinement.hirshfeld_response.HirshfeldResponse`), which is
evaluated once per call at the current geometry. Bare waters have no term; for electrons the
Mott-Bethe factor ``-4π/q²`` multiplies every reflection's term. The part of the density model's
graph beyond half of the device's free memory is kept in host memory (``offload``).
"""

from __future__ import annotations

import contextlib
from abc import ABC, abstractmethod
from collections.abc import Iterator
from contextlib import AbstractContextManager
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
from torch.nn.attention import SDPBackend, sdpa_kernel

from formfactory.core.settings import Settings
from formfactory.formfactors.partition.hirshfeld import HirshfeldExpansion, HirshfeldQuadrature
from formfactory.formfactors.scattering.iam import mott_bethe
from formfactory.formfactors.structurefactor.images import SymmetryImages
from formfactory.model.basis import AuxBasis
from formfactory.model.density import RIDensity
from formfactory.model.fourier import origin_fourier
from formfactory.refine.engine.refinement.hirshfeld_response import HirshfeldResponse
from formfactory.structure.geometry import cell_system, molecule_components
from formfactory.structure.symmetry import configurations
from formfactory.structure.values import model_values

if TYPE_CHECKING:
    from formfactory.model.model import DensityModel
    from formfactory.structure.structure import Structure


def _sdpa_math_backend() -> AbstractContextManager:
    """Force the math scaled-dot-product-attention kernel (the only one with a double backward)."""
    return sdpa_kernel([SDPBackend.MATH])


@dataclass
class _System:
    """One system the density model predicts, as the form-factor path builds it.

    Atom ``k`` sits at ``frac = rotations[k] @ frac_asu[owner[k]] + translations[k]``, wrapped
    into the cell when ``periodic``; when ``tabulated[k]``, its coefficients are those of
    asymmetric-unit atom ``owner[k]``.
    """

    owner: np.ndarray
    rotations: np.ndarray
    translations: np.ndarray
    tabulated: np.ndarray
    periodic: bool
    charge: int = 0
    spin: int | None = None
    #: per element: (element, rows in :attr:`RIDensityResponse.element_atoms`, aux-function
    #: indices of those atoms in this system's basis, shape (n_rows, n_aux of the element))
    index: list = field(default_factory=list)


class DensityResponse(ABC):
    """``v(x) = Re sum_h cot_h dV_h/dx`` for one structure and reflection list.

    What both partitions share: the systems the density model predicts, the phases of the
    reflections and the passes through the density model. :class:`RIDensityResponse` and
    :class:`HirshfeldDensityResponse` follow the form factors of ``partition="ri"`` and
    ``partition="hirshfeld"``.

    Args:
        structure: The model (its atoms define the asymmetric unit the engine refines).
        hkl: The engine's reflection indices (``Engine.kernel.data.hkl``), shape ``(n, 3)``.
        density_model: A :class:`~formfactory.model.model.DensityModel`.
        settings: The settings of the run, whose ``radiation`` (``"xray"`` or ``"electron"``,
            the Mott-Bethe potential form factors, Å; ``"auto"`` follows the ``CELL``
            wavelength), ``unit`` (``"cell"`` or ``"molecule"``), ``charge`` and
            ``multiplicity`` the form factors were predicted with; ``None`` takes the defaults.
        chunk: Reflections per block of the reflection sums.
        offload: Keep the density model's graph beyond half of the device's free memory in host
            memory: ``True``, ``False``, or ``None`` (on a CUDA device, from the first system
            that runs out of device memory on).
    """

    def __init__(
        self,
        structure: Structure,
        hkl: np.ndarray,
        density_model: DensityModel,
        *,
        settings: Settings | None = None,
        chunk: int = 1024,
        offload: bool | None = None,
    ) -> None:
        settings = (Settings.resolve() if settings is None else settings).at(structure.wavelength)
        self.structure = structure
        self.cell = structure.cell.matrix
        self.inv_cell = structure.cell.inverse
        self.hkl = np.asarray(hkl)
        self.density_model = density_model
        self.device = torch.device(getattr(density_model, "device", "cpu"))
        self.chunk = chunk
        self.offload = offload
        self.n_asu = len(structure.atoms)
        self.numbers = structure.numbers
        self.occupancy = model_values(structure).occupancy

        # the kernel's images: F = sum_s sum_i occ f_i(q_s) DW_i(q_s) e^{i(q_s.x_i + 2pi h.t_s)}
        images = SymmetryImages.of(structure, self.hkl)
        self.q, self.shift = images.q, images.shift

        #: the Mott-Bethe factor of every reflection for electrons, ``None`` for X-rays
        self.mott_bethe = (
            mott_bethe(0.0, 1.0, np.linalg.norm(self.q[0], axis=1))
            if settings.radiation == "electron"
            else None
        )
        self.systems = (
            self._cell_systems()
            if settings.unit == "cell"
            else self._molecule_systems(settings.charge, settings.multiplicity)
        )

    def _cell_systems(self) -> list[_System]:
        """One periodic cell per disorder configuration, as the cell form factors use."""
        systems = []
        done = np.zeros(self.n_asu, dtype=bool)
        for indices in configurations(self.structure).values():
            cell = cell_system(self.structure, indices)
            identity = np.zeros(len(cell.owner), dtype=bool)
            identity[cell.first] = True
            kept = np.flatnonzero(~cell.bare)
            tabulated = identity[kept] & ~done[cell.owner[kept]]
            done[cell.owner] = True
            if tabulated.any():
                systems.append(
                    _System(
                        cell.owner[kept],
                        cell.rotation[kept],
                        cell.translation[kept],
                        tabulated,
                        periodic=True,
                    )
                )
        return systems

    def _molecule_systems(self, charge: int, multiplicity: int) -> list[_System]:
        """Each molecule of the asymmetric unit in isolation, as ``unit="molecule"`` uses."""
        components = molecule_components(self.structure)
        systems = []
        for indices, cart in components:
            n = len(indices)
            frac = self.structure.frac[indices]
            systems.append(
                _System(
                    np.asarray(indices),
                    np.repeat(np.eye(3)[None], n, axis=0),
                    cart @ self.inv_cell - frac,
                    np.ones(n, dtype=bool),
                    periodic=False,
                    charge=charge,
                    spin=multiplicity - 1,
                )
            )
        return systems

    def _phases(
        self,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Iterator[tuple[slice, int, Any]]:
        """``(rows, s, occupancy x Debye-Waller x phase)`` per reflection chunk and operation.

        The last is ``(chunk, n_asu)``, at the rotated scattering vectors ``q_s``.
        """
        device = self.device
        occ = torch.tensor(
            self.occupancy if occupancy is None else occupancy, dtype=torch.float64, device=device
        )
        u_t = torch.as_tensor(np.asarray(u_cart), dtype=torch.float64, device=device)
        x_t = torch.as_tensor(np.asarray(x_cart), dtype=torch.float64, device=device)
        for start in range(0, self.hkl.shape[0], self.chunk):
            rows = slice(start, min(start + self.chunk, self.hkl.shape[0]))
            for s in range(len(self.q)):
                q = torch.as_tensor(self.q[s, rows], dtype=torch.float64, device=device)
                shift = torch.as_tensor(self.shift[s, rows], dtype=torch.float64, device=device)
                dw = torch.exp(-0.5 * torch.einsum("hi,nij,hj->hn", q, u_t, q))
                yield rows, s, occ * dw * torch.exp(1j * (q @ x_t.T + shift[:, None]))

    def _saved_graph(self) -> AbstractContextManager:
        """Where the density model's graph is kept.

        On the device; with ``offload``, on the device up to half of its free memory and in host
        memory beyond.
        """
        if not (self.offload and self.device.type == "cuda"):
            return contextlib.nullcontext()
        free, _ = torch.cuda.mem_get_info(self.device)
        limit = torch.cuda.memory_allocated(self.device) + free / 2

        def pack(t: Any) -> Any:
            if t.device.type != "cuda" or torch.cuda.memory_allocated(t.device) < limit:
                return t
            # pageable: the pinned allocator rounds every block up to a power of two
            return t.device, t.to("cpu")

        def unpack(packed: Any) -> Any:
            if isinstance(packed, tuple):
                return packed[1].to(packed[0])
            return packed

        return torch.autograd.graph.saved_tensors_hooks(pack, unpack)

    def _run(self, fn: Any, *args: Any) -> Any:
        """``fn(*args)``, again with ``offload`` if the device runs out of memory."""
        if self.offload is None and self.device.type == "cuda":
            try:
                return fn(*args)
            except RuntimeError as err:  # TorchScript re-raises OutOfMemoryError as this
                if "out of memory" not in str(err):
                    raise
                self.offload = True
            torch.cuda.empty_cache()
        return fn(*args)

    def _positions(self, system: _System, frac_t: Any) -> Any:
        """The system's Cartesian positions as a function of the asymmetric unit's coordinates."""
        device = self.device
        rot = torch.as_tensor(system.rotations, dtype=torch.float64, device=device)
        trans = torch.as_tensor(system.translations, dtype=torch.float64, device=device)
        owner = torch.as_tensor(system.owner, dtype=torch.long, device=device)
        cell = torch.tensor(self.cell, dtype=torch.float64, device=device)
        frac = torch.einsum("nij,nj->ni", rot, frac_t[owner]) + trans
        if system.periodic:
            frac = frac - torch.floor(frac.detach())
        return frac @ cell

    def _coefficients(self, system: _System, frac_t: Any) -> Any:
        """The system's RI coefficients as a function of the asymmetric unit's coordinates."""
        return self.density_model.predict_coefficients_torch(
            self.numbers[system.owner],
            self._positions(system, frac_t),
            self.cell if system.periodic else None,
            charge=system.charge,
            spin=system.spin,
        )

    def _system_jacobian(self, system: _System, frac_asu: np.ndarray, tangents: Any) -> Any:
        """The system's coefficient change along each tangent, shape ``(n_tangents, n_coef)``.

        One forward and one reverse pass of the density model; every tangent then costs one
        backward of that reverse pass (``tangents``: fractional, ``(n_tangents, n_asu, 3)``).
        """
        frac_t = torch.as_tensor(frac_asu, dtype=torch.float64, device=self.device)
        frac_t.requires_grad_(True)
        with torch.enable_grad(), _sdpa_math_backend(), self._saved_graph():
            coeffs = self._coefficients(system, frac_t)
            probe = torch.zeros_like(coeffs, requires_grad=True)
            (vjp,) = torch.autograd.grad(coeffs, frac_t, probe, create_graph=True)
            dc = [
                torch.autograd.grad(vjp, probe, t, retain_graph=True)[0].detach() for t in tangents
            ]
        return torch.stack(dc)

    def gradient(
        self,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None = None,
    ) -> np.ndarray:
        """The term ``v`` for the asymmetric-unit atoms, Cartesian.

        Args:
            x_cart: Cartesian positions of the model's atoms.
            u_cart: Their Cartesian ``U`` tensors, ``(n_atoms, 3, 3)``.
            cotangent: ``dS/dRe F - i dS/dIm F`` per reflection.
            occupancy: Their site occupancies; ``None`` for those of the structure.

        Returns:
            The term, ``(n_atoms, 3)``.
        """
        if not self.systems:
            return np.zeros((self.n_asu, 3))
        frac_asu = np.asarray(x_cart) @ self.inv_cell
        grad = self._gradient(frac_asu, x_cart, u_cart, cotangent, occupancy)
        return grad.cpu().numpy() @ self.inv_cell.T

    def jvp(
        self,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        dx_cart: np.ndarray,
        occupancy: np.ndarray | None = None,
    ) -> np.ndarray:
        """The density columns of the Jacobian applied to a Cartesian displacement.

        ``dV_h = sum_j dV_h/dx_j . dx_j`` (forward-over-reverse through the density model, one
        pass per system).

        Args:
            x_cart: Cartesian positions of the model's atoms.
            u_cart: Their Cartesian ``U`` tensors, ``(n_atoms, 3, 3)``.
            dx_cart: Cartesian displacement, ``(n_atoms, 3)``.
            occupancy: Their site occupancies; ``None`` for those of the structure.

        Returns:
            ``dV_h``, complex ``(n_hkl,)``.
        """
        frac_asu = np.asarray(x_cart) @ self.inv_cell
        tangent = torch.as_tensor(
            np.asarray(dx_cart) @ self.inv_cell, dtype=torch.float64, device=self.device
        )
        return self._jvp(frac_asu, x_cart, u_cart, tangent, occupancy)

    def jacobian(
        self,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        occupancy: np.ndarray | None = None,
    ) -> np.ndarray:
        """``dV_h/dx`` for every Cartesian coordinate, the ``jvp`` of each unit displacement.

        Args:
            x_cart: Cartesian positions of the model's atoms.
            u_cart: Their Cartesian ``U`` tensors, ``(n_atoms, 3, 3)``.
            occupancy: Their site occupancies; ``None`` for those of the structure.

        Returns:
            Complex ``(n_hkl, 3 n_atoms)``, columns in ``x_cart.reshape(-1)`` order.
        """
        n = 3 * self.n_asu
        frac_asu = np.asarray(x_cart) @ self.inv_cell
        tangents = torch.as_tensor(
            np.eye(n).reshape(n, self.n_asu, 3) @ self.inv_cell,
            dtype=torch.float64,
            device=self.device,
        )
        return self._jacobian(frac_asu, x_cart, u_cart, tangents, occupancy)

    @abstractmethod
    def _gradient(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Any:
        """``d Re sum_h cot_h V_h / d frac_asu`` summed over the systems."""

    @abstractmethod
    def _jvp(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangent: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        """``dV_h`` along a fractional tangent ``(n_asu, 3)``, complex ``(n_hkl,)``."""

    @abstractmethod
    def _jacobian(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangents: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        """``dV_h`` along each fractional tangent ``(k, n_asu, 3)``, complex ``(n_hkl, k)``."""


class RIDensityResponse(DensityResponse):
    """The density response of the form factors of ``partition="ri"``.

    An atom's form factor is the transform of its own auxiliary functions, so it depends on the
    geometry through the coefficients of its copy alone; the transforms of each element's
    functions are tabulated once (:class:`ElementFourier`).

    Args:
        structure: As for :class:`DensityResponse`.
        hkl: As for :class:`DensityResponse`.
        density_model: As for :class:`DensityResponse`.
        settings: As for :class:`DensityResponse`.
        chunk: As for :class:`DensityResponse`.
        offload: As for :class:`DensityResponse`.
    """

    def __init__(
        self,
        structure: Structure,
        hkl: np.ndarray,
        density_model: DensityModel,
        *,
        settings: Settings | None = None,
        chunk: int = 1024,
        offload: bool | None = None,
    ) -> None:
        super().__init__(
            structure, hkl, density_model, settings=settings, chunk=chunk, offload=offload
        )
        self.fourier = [
            ElementFourier(self.numbers, q, self.device, factor=self.mott_bethe) for q in self.q
        ]
        element = self.fourier[0].element
        self.element_atoms = [
            np.flatnonzero(element == e) for e in range(len(self.fourier[0].tables))
        ]
        self.element_row = np.empty(self.n_asu, dtype=int)
        for atoms in self.element_atoms:
            self.element_row[atoms] = np.arange(len(atoms))
        for system in self.systems:
            self._index(system)

    def _index(self, system: _System) -> None:
        """Fill the per-element map of the system's tabulated aux functions."""
        starts = AuxBasis.build(self.numbers[system.owner]).atom_slices
        atoms = np.flatnonzero(system.tabulated)
        element = self.fourier[0].element[system.owner[atoms]]
        for e in np.unique(element):
            sel = atoms[element == e]
            width = self.fourier[0].tables[e].shape[1]
            system.index.append(
                (
                    int(e),
                    torch.as_tensor(self.element_row[system.owner[sel]], device=self.device),
                    torch.as_tensor(starts[sel][:, None] + np.arange(width), device=self.device),
                )
            )

    def coefficient_cotangent(
        self,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None = None,
    ) -> list:
        """``g_P = sum_h cot_h dV_h/dc_P`` of every asymmetric-unit atom's aux functions (RI).

        Args:
            x_cart: Cartesian positions of the model's atoms (``Engine.parameters.positions()``).
            u_cart: Their Cartesian ``U`` tensors, shape ``(n_atoms, 3, 3)``.
            cotangent: ``dS/dRe F - i dS/dIm F`` per reflection (``Kernel.fc_cotangent``).
            occupancy: Their site occupancies; ``None`` for those of the structure.

        Returns:
            One complex tensor per element, shape ``(n_atoms of the element, n_aux of the
            element)``, rows in ``element_atoms`` order.
        """
        cot = torch.as_tensor(np.asarray(cotangent), dtype=torch.complex128, device=self.device)
        g = [
            torch.zeros((len(a), t.shape[1]), dtype=torch.complex128, device=self.device)
            for a, t in zip(self.element_atoms, self.fourier[0].tables, strict=True)
        ]
        with torch.no_grad():
            for rows, s, phase in self._phases(x_cart, u_cart, occupancy):
                weighted = cot[rows, None] * phase
                for e, atoms in enumerate(self.element_atoms):
                    g[e] += weighted[:, atoms].T @ self.fourier[s].tables[e][rows]
        return g

    def _system_gradient(self, system: _System, frac_asu: np.ndarray, g: list) -> Any:
        """``d (g . c) / d frac_asu`` over the system's tabulated aux functions."""
        frac_t = torch.as_tensor(frac_asu, dtype=torch.float64, device=self.device)
        frac_t.requires_grad_(True)
        with _sdpa_math_backend(), self._saved_graph():
            coeffs = self._coefficients(system, frac_t)
            weight = torch.zeros_like(coeffs)
            for e, rows, index in system.index:
                weight[index] = g[e][rows].real
            (grad,) = torch.autograd.grad(coeffs @ weight, frac_t)
        return grad.detach()

    def _system_jvp(self, system: _System, frac_asu: np.ndarray, tangent: Any) -> Any:
        """The system's coefficient change along ``tangent`` (fractional, asymmetric unit)."""
        frac_t = torch.as_tensor(frac_asu, dtype=torch.float64, device=self.device)
        with _sdpa_math_backend(), self._saved_graph():
            _, dc = torch.autograd.functional.jvp(
                lambda f: self._coefficients(system, f), frac_t, tangent
            )
        return dc.detach()

    def _gradient(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Any:
        g = self.coefficient_cotangent(x_cart, u_cart, cotangent, occupancy)
        return sum(self._run(self._system_gradient, s, frac_asu, g) for s in self.systems)

    def _jvp(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangent: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        device = self.device
        dc = [
            torch.zeros((len(a), t.shape[1]), dtype=torch.complex128, device=device)
            for a, t in zip(self.element_atoms, self.fourier[0].tables, strict=True)
        ]
        for system in self.systems:
            d = self._run(self._system_jvp, system, frac_asu, tangent)
            for e, rows, index in system.index:
                dc[e][rows] = d[index].to(torch.complex128)
        out = torch.zeros(self.hkl.shape[0], dtype=torch.complex128, device=device)
        with torch.no_grad():
            for rows, s, phase in self._phases(x_cart, u_cart, occupancy):
                for e, atoms in enumerate(self.element_atoms):
                    out[rows] += (
                        (self.fourier[s].tables[e][rows] @ dc[e].T) * phase[:, atoms]
                    ).sum(1)
        return out.cpu().numpy()

    def _jacobian(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangents: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        device = self.device
        n = len(tangents)
        dc = [
            torch.zeros((n, len(a), t.shape[1]), dtype=torch.complex128, device=device)
            for a, t in zip(self.element_atoms, self.fourier[0].tables, strict=True)
        ]
        for system in self.systems:
            d = self._run(self._system_jacobian, system, frac_asu, tangents)
            for e, rows, index in system.index:
                dc[e][:, rows] = d[:, index].to(torch.complex128)
        out = torch.zeros((self.hkl.shape[0], n), dtype=torch.complex128, device=device)
        with torch.no_grad():
            for rows, s, phase in self._phases(x_cart, u_cart, occupancy):
                for e, atoms in enumerate(self.element_atoms):
                    width = dc[e].shape[2]
                    t = self.fourier[s].tables[e][rows] @ dc[e].reshape(-1, width).T
                    out[rows] += (t.reshape(-1, n, len(atoms)) * phase[:, None, atoms]).sum(2)
        return out.cpu().numpy()


class HirshfeldDensityResponse(DensityResponse):
    """The density response of the form factors of ``partition="hirshfeld"``.

    An atom's form factor depends on every coefficient and position of its system through the
    Hirshfeld quadrature, whose derivative
    (:class:`~formfactory.refine.engine.refinement.hirshfeld_response.HirshfeldResponse`) is
    tabulated once per call at the current geometry.

    Args:
        structure: As for :class:`DensityResponse`.
        hkl: As for :class:`DensityResponse`.
        density_model: As for :class:`DensityResponse`.
        settings: As for :class:`DensityResponse`.
        lmax: Spherical-harmonic truncation order of the Hirshfeld expansion.
        chunk: As for :class:`DensityResponse`.
        offload: As for :class:`DensityResponse`.
    """

    def __init__(
        self,
        structure: Structure,
        hkl: np.ndarray,
        density_model: DensityModel,
        *,
        settings: Settings | None = None,
        lmax: int = 12,
        chunk: int = 1024,
        offload: bool | None = None,
    ) -> None:
        super().__init__(
            structure, hkl, density_model, settings=settings, chunk=chunk, offload=offload
        )
        self.lmax = lmax
        self.factor = (
            torch.ones(len(self.hkl), dtype=torch.float64, device=self.device)
            if self.mott_bethe is None
            else torch.as_tensor(self.mott_bethe, device=self.device)
        )

    def _hirshfeld(self, system: _System, frac_asu: np.ndarray) -> HirshfeldResponse:
        """The Hirshfeld tables of the system's tabulated atoms at the current geometry."""
        frac_t = torch.as_tensor(frac_asu, dtype=torch.float64, device=self.device)
        with torch.no_grad():
            positions = self._positions(system, frac_t)
            coeffs = self._coefficients(system, frac_t)
        density = RIDensity(
            AuxBasis.build(self.numbers[system.owner]),
            positions.cpu().numpy(),
            coeffs.double().cpu().numpy(),
        )
        return HirshfeldResponse(
            HirshfeldQuadrature(
                density,
                float(np.linalg.norm(self.q, axis=-1).max()),
                atoms=np.flatnonzero(system.tabulated),
                cell=self.cell if system.periodic else None,
                device=str(self.device),
                lmax=self.lmax,
            )
        )

    def _form_factor_cotangents(
        self,
        system: _System,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Iterator[tuple[np.ndarray, Any]]:
        """``(q_s, cot x factor x phase)`` of the system's tabulated atoms, block by block."""
        cot = torch.as_tensor(np.asarray(cotangent), dtype=torch.complex128, device=self.device)
        columns = torch.as_tensor(system.owner[system.tabulated], device=self.device)
        for rows, s, phase in self._phases(x_cart, u_cart, occupancy):
            weight = cot[rows] * self.factor[rows]
            yield self.q[s, rows], weight[:, None] * phase[:, columns]

    def _hirshfeld_gradient(
        self,
        system: _System,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Any:
        """``d Re sum_h cot_h V_h / d frac_asu`` of the system's tabulated atoms."""
        coeffs_bar, positions_bar = self._hirshfeld(system, frac_asu).vjp(
            self._form_factor_cotangents(system, x_cart, u_cart, cotangent, occupancy)
        )
        frac_t = torch.as_tensor(frac_asu, dtype=torch.float64, device=self.device)
        frac_t.requires_grad_(True)
        with _sdpa_math_backend(), self._saved_graph():
            coeffs = self._coefficients(system, frac_t)
            total = (
                coeffs @ coeffs_bar.to(coeffs.dtype)
                + (self._positions(system, frac_t) * positions_bar).sum()
            )
            (grad,) = torch.autograd.grad(total, frac_t)
        return grad.detach()

    def _hirshfeld_change(
        self,
        system: _System,
        frac_asu: np.ndarray,
        d_coeffs: Any,
        tangents: Any,
    ) -> HirshfeldExpansion:
        """The change of the system's tables along fractional tangents ``(k, n_asu, 3)``."""
        rot = torch.as_tensor(system.rotations, dtype=torch.float64, device=self.device)
        owner = torch.as_tensor(system.owner, dtype=torch.long, device=self.device)
        cell = torch.tensor(self.cell, dtype=torch.float64, device=self.device)
        d_positions = torch.einsum("nij,knj->kni", rot, tangents[:, owner]) @ cell
        return self._hirshfeld(system, frac_asu).jvp(d_coeffs, d_positions)

    def _jacobian(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangents: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        k = len(tangents)
        out = torch.zeros((self.hkl.shape[0], k), dtype=torch.complex128, device=self.device)
        for system in self.systems:
            d_coeffs = self._run(self._system_jacobian, system, frac_asu, tangents)
            change = self._hirshfeld_change(system, frac_asu, d_coeffs, tangents)
            evaluate = change.evaluator(str(self.device), torch.complex128)
            columns = torch.as_tensor(system.owner[system.tabulated], device=self.device)
            with torch.no_grad():
                for rows, s, phase in self._phases(x_cart, u_cart, occupancy):
                    df = evaluate(self.q[s, rows]).reshape(-1, k, len(columns))
                    out[rows] += self.factor[rows, None] * (df * phase[:, None, columns]).sum(2)
        return out.cpu().numpy()

    def _gradient(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        cotangent: np.ndarray,
        occupancy: np.ndarray | None,
    ) -> Any:
        return sum(
            self._run(self._hirshfeld_gradient, s, frac_asu, x_cart, u_cart, cotangent, occupancy)
            for s in self.systems
        )

    def _jvp(
        self,
        frac_asu: np.ndarray,
        x_cart: np.ndarray,
        u_cart: np.ndarray,
        tangent: Any,
        occupancy: np.ndarray | None,
    ) -> np.ndarray:
        return self._jacobian(frac_asu, x_cart, u_cart, tangent[None], occupancy)[:, 0]


class ElementFourier:
    """``chi_P(q)`` of each element's auxiliary functions about the origin, at fixed ``q``.

    An atom's functions transform the same way wherever it sits once the centre phase is
    removed, so ``formfactory.model.fourier.origin_fourier`` is evaluated for one atom per
    element and every reflection once, and kept on ``device``.

    Args:
        numbers: Atomic numbers of the system's atoms, shape ``(n_atoms,)``.
        q: Scattering vectors in Å⁻¹, shape ``(n, 3)``.
        device: Torch device of the tables.
        factor: Real factor per reflection multiplying every transform, shape ``(n,)``.
        block: Reflections per evaluation of the transform.
    """

    def __init__(
        self,
        numbers: np.ndarray,
        q: np.ndarray,
        device: Any = "cpu",
        *,
        factor: np.ndarray | None = None,
        block: int = 4096,
    ) -> None:
        elements, self.element = np.unique(np.asarray(numbers), return_inverse=True)
        basis = AuxBasis.build(elements)
        starts = np.append(basis.atom_slices, basis.nao)
        q = np.atleast_2d(np.asarray(q, dtype=float))
        self.tables = [
            torch.empty(
                (len(q), int(starts[e + 1] - starts[e])), dtype=torch.complex128, device=device
            )
            for e in range(len(elements))
        ]
        for start in range(0, len(q), block):
            rows = slice(start, start + block)
            for e, table in enumerate(self.tables):
                chi = origin_fourier(basis, e, q[rows])
                if factor is not None:
                    chi = chi * factor[rows, None]
                table[rows] = torch.as_tensor(chi, device=device)
