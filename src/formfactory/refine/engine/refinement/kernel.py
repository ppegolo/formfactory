"""The refinement kernel: ``F_c`` against the data, solvent and twins.

:class:`Kernel` builds on the structure-factor sum of
:mod:`formfactory.formfactors.structurefactor.kernel` the scaled, extinction-corrected ``k
|F_c*|^2`` the least squares compares with the data, bulk solvent, twin components and
Friedel-averaged anomalous scattering. Every twin component is one image set (``Component``) over
the one form-factor table.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from formfactory.core.device import Comm, Precision
from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.provider import FormFactorSource
from formfactory.formfactors.structurefactor.images import ImageTensors, SymmetryImages
from formfactory.formfactors.structurefactor.kernel import (
    StructureFactors,
    atom_terms,
    structure_factors,
)
from formfactory.formfactors.structurefactor.table import FormFactorTable
from formfactory.refine.engine.refinement.parameters import SWAT_D_MAX, swat_factor
from formfactory.refine.engine.refinement.specs import SolventSpec, TableSpec
from formfactory.structure.constants import MO_KA
from formfactory.structure.reflections import Reflections
from formfactory.tables.fab import fab_lookup
from formfactory.tables.lookup import IndexedTable

log = logging.getLogger(__name__)

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.refine.engine.refinement.parameters import RefinementParameters
    from formfactory.refine.parameters import Model
    from formfactory.structure.structure import Structure


@dataclass
class Component:
    """One twin component: the structure-factor sum over its reflection indices.

    Attributes:
        sums: The sum over the component's images, reading the one form-factor table of the kernel.
        inv_d2: ``1 / d^2 = (2 sin(theta) / lambda)^2`` of the component's own indices, over the
            reflections.
        fab: Real and imaginary parts of the ``.fab`` term at the component's indices, if any.
    """

    sums: StructureFactors
    inv_d2: Tensor
    fab: tuple[Tensor, Tensor] | None


class Kernel:
    """Refinement kernel: ``F_c`` against measured data, solvent, twins, maps.

    The evaluation methods take the
    :class:`~formfactory.refine.parameters.Model` they use; the ``..._all``
    methods evaluate the current model of ``params``. Construction raises ``UnsupportedModel`` when
    the cell's wavelength is too long for the data, or when ``MERG 3`` meets a table that holds
    its own dispersion (``set_form_factors``).

    With several ranks, each builds the kernel over its own contiguous share of the reflections
    (``rows``); ``unshard`` gives one rank all of them again.

    Args:
        structure: The SHELX model (its cell, wavelength and symmetry operations are used here).
        data: The reflections to refine against.
        form_factors: Form-factor provider, tabulated once with ``set_form_factors``.
        params: The structure's parametrisation.
        chunk: Reflections per evaluation chunk; sized to a memory budget when omitted.
        table: Where the form-factor table is kept and in what precision.
        solvent: The bounds of the diffuse solvent, refined when ``params.has_swat``, and the
            ``.fab`` contribution, added before the diffuse-solvent factor.
        comm: The ranks that split the reflections; one rank when omitted.
    """

    params: RefinementParameters

    def __init__(
        self,
        structure: Structure,
        data: Reflections,
        form_factors: FormFactorSource,
        params: RefinementParameters,
        *,
        chunk: int | None = None,
        table: TableSpec | None = None,
        solvent: SolventSpec | None = None,
        comm: Comm | None = None,
    ) -> None:
        self.params = params
        dev = params.device
        dt = torch.float64
        self.comm = comm or Comm()
        #: The reflections the evaluation and the objective run over, one rank's share
        self.rows = self.comm.share(len(data.hkl))
        #: Every measured reflection, whatever the rank
        self.data = data
        self._structure, self._chunk = structure, chunk
        self._table_spec, self._solvent_spec = table or TableSpec(), solvent or SolventSpec()
        #: The dtype of the form-factor table, from the table spec or else the precision
        self.table_dtype = self._table_spec.dtype or (
            "float64" if params.precision is Precision.DOUBLE else "float32"
        )
        self._fc_delta: tuple[Tensor, Tensor] | None = None  # a probe for dS/dF (fc_cotangent)
        self._compiled: Any | None = None  # torch.compile'd structure_factors, built lazily
        self._eager = False  # set while a double backward runs (normal_matvec)
        #: Whether the structure-factor sum runs as a ``torch.compile`` kernel (GPU only); it
        #: falls back to eager when there is no compiler toolchain.
        self.compile = dev.type == "cuda"

        # f'' of every atom (DISP): with Friedel opposites merged (MERG 3) F_c^2 is the mean
        # over the Friedel pair; otherwise every reflection has its own hand
        disp = structure.dispersion
        fpp = np.array([disp.get(a.element.upper(), 0j).imag for a in structure.atoms])
        #: Whether F_c^2 is the mean over the Friedel pair (merged data with anomalous scattering)
        self.friedel_mean = params.problem.friedel_merged and bool(np.any(fpp != 0))
        self._fpp: Tensor | None = (
            torch.as_tensor(fpp, dtype=dt, device=dev) if np.any(fpp != 0) else None
        )

        self.swat = params.has_swat
        self._load(form_factors)

    def _load(self, form_factors: FormFactorSource) -> None:
        """The components, per-reflection tensors and table of the reflections ``rows``."""
        structure, solvent, table, params = (
            self._structure,
            self._solvent_spec,
            self._table_spec,
            self.params,
        )
        dev, dt = params.device, torch.float64
        data, rows = self.data, self.rows
        hkl = np.asarray(data.hkl[rows], dtype=int)
        first = StructureFactors(structure, hkl, params, chunk=self._chunk, table_dir=table.dir)
        q_norm = np.linalg.norm(first.images.q[0], axis=1)
        self.fo2 = torch.tensor(data.fo2[rows], dtype=dt, device=dev)
        self.sig = torch.tensor(data.sigma[rows], dtype=dt, device=dev)
        #: ``1 / d^2`` of the measured reflections, which every twin component takes its form
        #: factors and diffuse solvent at
        self.inv_d2 = torch.as_tensor((q_norm / (2 * np.pi)) ** 2, dtype=dt, device=dev)
        fab = None
        if solvent.fab is not None:
            values = fab_lookup(structure, hkl, solvent.fab, 0)
            fab = (
                torch.as_tensor(values.real, dtype=dt, device=dev),
                torch.as_tensor(values.imag, dtype=dt, device=dev),
            )
        #: The twin components, the first one at the measured indices
        self.components = [Component(first, self.inv_d2, fab)]

        #: ``0.001 lambda^3 / sin 2 theta`` per reflection; empty without ``EXTI``
        self.ext_c = torch.empty(0, dtype=dt, device=dev)
        if params.has_exti:
            lam = structure.wavelength or MO_KA
            sin_t = lam * q_norm / (4 * np.pi)
            sin_2t = 2 * sin_t * np.sqrt(np.clip(1 - sin_t**2, 0.0, None))
            self.ext_c = torch.as_tensor(1e-3 * lam**3 / sin_2t, dtype=dt, device=dev)

        self.set_form_factors(form_factors)

        # twin components after the first: the same reflections at their transformed indices
        if params.has_twin:
            # SHELXL evaluates the form factors and the diffuse solvent of every twin component
            # at the observed reflection's own s; only the anisotropic displacement factor and the
            # phases follow the component's transformed index
            self._iso = torch.ones(params.n_atoms, dtype=torch.bool, device=dev)
            self._iso[torch.as_tensor(params.aniso_atoms, dtype=torch.long, device=dev)] = False
            for k, law in enumerate(params.twin_laws, 1):
                hkl2 = np.rint(hkl @ law.T).astype(int)
                sums = StructureFactors(
                    structure, hkl2, params, chunk=first.chunk, table=first.table
                )
                fab = None
                if solvent.fab is not None:
                    values = fab_lookup(structure, hkl2, solvent.fab, k)
                    fab = (
                        torch.as_tensor(values.real, dtype=dt, device=dev),
                        torch.as_tensor(values.imag, dtype=dt, device=dev),
                    )
                inv_d2 = (np.linalg.norm(sums.images.q[0], axis=1) / (2 * np.pi)) ** 2
                self.components.append(
                    Component(sums, torch.as_tensor(inv_d2, dtype=dt, device=dev), fab)
                )

    def unshard(self, form_factors: FormFactorSource) -> None:
        """Give rank 0 every reflection, for what needs the whole data set (maps, tables, esds).

        Rank 0 tabulates ``form_factors`` over all the reflections and leaves its communicator;
        the other ranks have nothing more to compute. Nothing happens for one rank.

        Args:
            form_factors: The form-factor provider that was tabulated.
        """
        if self.comm.world == 1:
            return
        if not self.comm.is_root:
            return
        self.comm = Comm()
        self.rows = slice(0, len(self.data.hkl))
        self.components = []
        self._load(form_factors)

    @property
    def structure_factors(self) -> StructureFactors:
        """The structure-factor sum over the measured reflections (the first twin component)."""
        return self.components[0].sums

    @property
    def table(self) -> FormFactorTable:
        """The form-factor table, shared by the twin components."""
        return self.components[0].sums.table

    @property
    def images(self) -> SymmetryImages:
        """The symmetry images of the measured reflections."""
        return self.components[0].sums.images

    @property
    def tensors(self) -> ImageTensors:
        """The symmetry images of the measured reflections on the device."""
        return self.components[0].sums.tensors

    @property
    def n_refl(self) -> int:
        """Number of reflections."""
        return self.images.n_refl

    @property
    def n_ops(self) -> int:
        """Number of symmetry operations."""
        return self.images.n_ops

    @property
    def chunk(self) -> int:
        """Reflections per evaluation chunk, the one of every twin component."""
        return self.components[0].sums.chunk

    @chunk.setter
    def chunk(self, value: int) -> None:
        for component in self.components:
            component.sums.chunk = value

    # ------------------------------------------------------------------ model
    def swat_terms(
        self,
        swat: torch.Tensor,
        rows: slice | torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The diffuse-solvent factor and ``e`` of a chunk (``swat_factor``).

        Args:
            swat: The diffuse-solvent ``(g, U)``.
            rows: The chunk of reflections.

        Returns:
            The factor and ``e``, each over ``rows``.
        """
        return swat_factor(swat, self.inv_d2[rows])

    def swat_jacobian(
        self,
        swat: torch.Tensor,
        fc2: torch.Tensor,
        rows: slice | torch.Tensor = slice(None),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """``(d |F_c|^2 / d g, d |F_c|^2 / d U)`` of a chunk, from its ``fc2`` with the factor.

        Args:
            swat: The diffuse-solvent ``(g, U)``.
            fc2: ``|F_c|^2`` of the reflections ``rows``, diffuse solvent included.
            rows: The reflections ``fc2`` belongs to.

        Returns:
            The two derivatives, each shaped like ``fc2``.
        """
        g = swat[0]
        factor, e = self.swat_terms(swat, rows)
        factor = factor.clamp(min=1e-6)
        inv_d2 = self.inv_d2[rows].clamp(min=SWAT_D_MAX**-2)
        return -2 * fc2 * e / factor, 2 * fc2 * g * e * 2 * np.pi**2 * inv_d2 / factor

    def set_form_factors(self, form_factors: FormFactorSource, block: int = 20000) -> None:
        """Tabulate ``f_a(q_s)`` in ``table_dtype``, one table shared by every twin component.

        Args:
            form_factors: The provider to tabulate.
            block: Reflections tabulated per inner pass.

        Raises:
            UnsupportedModel: The model merges Friedel opposites (``MERG 3``) and the provider is
                a table that holds its own dispersion (``AD: TRUE``), whose ``f''`` the Friedel
                mean cannot take apart from the rest of the form factors.
        """
        if (
            self.params.problem.friedel_merged
            and isinstance(form_factors, IndexedTable)
            and not form_factors.friedel
        ):
            raise UnsupportedModel(
                f"{form_factors.source} holds its own dispersion (AD: TRUE), which the Friedel "
                "mean of MERG 3 cannot use; use a table without dispersion (AD: FALSE), whose "
                "f' and f'' then come from the DISP cards, or leave out MERG 3"
            )
        self.table.fill(form_factors, block, self.table_dtype)

    def padded_rows(self, start: int, step: int) -> torch.Tensor:
        """A reflection index of length ``step`` from ``start``, its tail clamped into range.

        A ``torch.compile``d chunk then always has the shape ``(step,)``, also the last, short
        one. The duplicated tail rows are valid reflections; the caller slices their result away
        before anything is summed over reflections.

        Args:
            start: First reflection of the chunk.
            step: The fixed chunk size.

        Returns:
            ``LongTensor`` of shape ``(step,)`` on the kernel's device.
        """
        idx = torch.arange(start, start + step, device=self.table.device)
        if start + step > self.n_refl:
            idx = idx.clamp(max=self.n_refl - 1)
        return idx

    @property
    def step(self) -> int:
        """Reflections per chunk of the data term, ``chunk`` doubled when compiled."""
        return min(2 * self.chunk if self.compile else self.chunk, max(self.n_refl, 1))

    def chunks(
        self,
        step: int | None = None,
        pad: bool = False,
    ) -> Iterator[tuple[slice, slice | torch.Tensor]]:
        """The reflections in chunks of ``step`` rows.

        With ``pad``, a short last chunk is indexed by ``padded_rows``, so that every chunk of
        a compiled kernel has the same shape; the result beyond the window is padding.

        Args:
            step: Rows per chunk; ``chunk`` when omitted.
            pad: Whether to pad the last chunk to ``step`` rows.

        Yields:
            ``(window, rows)``: the reflections of the chunk and what indexes them, a slice equal
            to ``window`` or, for a padded chunk, a ``(step,)`` index.
        """
        step = step or self.chunk
        for start in range(0, self.n_refl, step):
            window = slice(start, min(start + step, self.n_refl))
            short = window.stop - window.start < step
            yield window, self.padded_rows(start, step) if pad and short else window

    def map(self, fn: Callable[[slice | torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """``fn(rows)`` over every chunk of reflections, concatenated.

        Args:
            fn: Maps the rows of a chunk to one value per row.

        Returns:
            One value per reflection, ``(n_refl,)``.
        """
        return torch.cat(
            [
                fn(rows)[: window.stop - window.start]
                for window, rows in self.chunks(self.step, pad=self.compile)
            ]
        )

    def kfc2_chunks(self, model: Model) -> Iterator[tuple[slice, torch.Tensor]]:
        """``kfc2`` chunk by chunk, in the order of the reflections, padding removed.

        The caller backpropagates each chunk before asking for the next, so memory stays at one
        chunk.

        Args:
            model: The parameters of the structure.

        Yields:
            ``(window, kfc2)``: the reflections of the chunk and their ``k |F_c*|^2``.
        """
        for window, rows in self.chunks(self.step, pad=self.compile):
            yield window, self.kfc2(model, rows)[: window.stop - window.start]

    def residuals(self, model: Model) -> Iterator[tuple[slice, torch.Tensor]]:
        """``F_o^2 - k F_c*^2`` chunk by chunk, as ``kfc2_chunks``.

        Args:
            model: The parameters of the structure.

        Yields:
            ``(window, residual)``: the reflections of the chunk and their residuals.
        """
        for window, kfc2 in self.kfc2_chunks(model):
            yield window, self.fo2[window] - kfc2

    def _chunk_kernel(self) -> Callable[..., tuple[torch.Tensor, ...]]:
        """``structure_factors``, ``torch.compile``d when :attr:`compile` is set."""
        if not self.compile or self._eager:
            return structure_factors
        if self._compiled is None:
            self._compiled = torch.compile(structure_factors, dynamic=False)
        return self._run_compiled

    def _run_compiled(self, *args: Any, **kwargs: Any) -> tuple[torch.Tensor, ...]:
        """The compiled sum; the eager one from then on if there is no compiler toolchain."""
        assert self._compiled is not None  # built by _chunk_kernel()
        try:
            return self._compiled(*args, **kwargs)
        except Exception as err:
            if not type(err).__module__.startswith(("torch._dynamo", "torch._inductor")):
                raise
            log.warning(f"torch.compile failed ({err}); eager kernel")
            self.compile = False
            return structure_factors(*args, **kwargs)

    def _fc(
        self,
        model: Model,
        rows: slice | torch.Tensor,
        anomalous: bool = False,
        component: int = 0,
    ) -> tuple[torch.Tensor, ...]:
        """Real and imaginary ``F_c`` of a twin component's chunk, and ``D''`` if ``anomalous``."""
        comp = self.components[component]
        dw_fix = self._twin_dw_fix(comp, model.u, rows) if component else None
        out = comp.sums.fc_chunk(
            rows,
            model.x,
            model.u,
            model.occ,
            fpp=self._fpp if anomalous else None,
            dw_fix=dw_fix,
            kernel=self._chunk_kernel(),
        )
        re, im = out[0], out[1]
        if comp.fab is not None:
            re, im = re + comp.fab[0][rows], im + comp.fab[1][rows]
        if self._fc_delta is not None and not component:  # a probe for dS/dF (fc_cotangent)
            re = re + self._fc_delta[0][rows]
            im = im + self._fc_delta[1][rows]
        if self.swat:
            factor = self.swat_terms(model.swat, rows)[0]
            re, im = re * factor, im * factor
            if anomalous:
                out = (re, im, out[2] * factor, out[3] * factor)
        if anomalous:
            return re, im, out[2], out[3]
        return re, im

    def _twin_dw_fix(
        self,
        component: Component,
        u: torch.Tensor,
        rows: slice | torch.Tensor,
    ) -> torch.Tensor:
        """``exp(-0.5 U_iso (q^2 - q'^2))`` for isotropic atoms, 1 for the others, ``(m, n)``."""
        d2 = (4 * np.pi**2) * (self.inv_d2[rows] - component.inv_d2[rows])
        return torch.where(self._iso[None, :], torch.exp(-0.5 * u[None, :, 0] * d2[:, None]), 1.0)

    def fc2(self, model: Model, rows: slice | torch.Tensor) -> torch.Tensor:
        """``|F_c|^2`` of a chunk; for a twin, the fraction-weighted sum over the components.

        Args:
            model: The parameters of the structure.
            rows: The chunk of reflections.

        Returns:
            ``|F_c|^2`` over ``rows``.
        """
        fc2 = self._fc2_component(0, model, rows)
        if len(self.components) == 1:
            return fc2
        fc2 = (1 - model.basf.sum()) * fc2
        for k in range(1, len(self.components)):
            fc2 = fc2 + model.basf[k - 1] * self._fc2_component(k, model, rows)
        return fc2

    def _fc2_component(
        self,
        component: int,
        model: Model,
        rows: slice | torch.Tensor,
    ) -> torch.Tensor:
        """``|F_c|^2`` of a twin component's chunk; with ``MERG 3``, ``|F - i D''|^2 + |D''|^2``."""
        if not self.friedel_mean:
            re, im = self._fc(model, rows, component=component)
            return re * re + im * im
        re, im, dr, di = self._fc(model, rows, anomalous=True, component=component)
        xr, xi = re + di, im - dr  # F - i D''
        return xr * xr + xi * xi + dr * dr + di * di

    def kfc2(self, model: Model, rows: slice | torch.Tensor) -> torch.Tensor:
        """Scaled, extinction-corrected ``k |F_c*|^2``: what is compared with ``F_o^2``.

        Args:
            model: The parameters of the structure.
            rows: The chunk of reflections.

        Returns:
            ``k |F_c*|^2`` over ``rows``.
        """
        return torch.exp(model.logk) * self.attenuate(model, self.fc2(model, rows), rows)

    def extinction(
        self,
        model: Model,
        fc2: torch.Tensor,
        rows: slice | torch.Tensor = slice(None),
    ) -> torch.Tensor:
        """The extinction factor ``(1 + exti c |F_c|^2)^(-1/2)``; ones without ``EXTI``.

        Args:
            model: The parameters of the structure.
            fc2: ``|F_c|^2`` of the reflections ``rows``; the result has its dtype.
            rows: The reflections ``fc2`` belongs to.

        Returns:
            The factor, shaped like ``fc2``.
        """
        if not self.params.has_exti:
            return torch.ones_like(fc2)
        c = self.ext_c[rows].to(fc2.dtype)
        return 1 / torch.sqrt(1 + model.exti.to(fc2.dtype) * c * fc2)

    def attenuate(
        self,
        model: Model,
        fc2: torch.Tensor,
        rows: slice | torch.Tensor = slice(None),
    ) -> torch.Tensor:
        """``|F_c*|^2``, ``|F_c|^2`` times its ``extinction`` factor; ``fc2`` without ``EXTI``.

        Args:
            model: The parameters of the structure.
            fc2: ``|F_c|^2`` of the reflections ``rows``; the result has its dtype.
            rows: The reflections ``fc2`` belongs to.

        Returns:
            The extinction-corrected ``|F_c*|^2``, shaped like ``fc2``.
        """
        if not self.params.has_exti:
            return fc2
        return fc2 * self.extinction(model, fc2, rows)

    def extinction_slopes(
        self,
        model: Model,
        fc2: torch.Tensor,
        rows: slice | torch.Tensor = slice(None),
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """The derivatives of ``kfc2`` with respect to ``|F_c|^2`` and to ``exti``.

        With ``e`` the ``extinction`` factor and ``a = exti c``, they are
        ``k e^3 (1 + a |F_c|^2 / 2)`` and ``-k c |F_c|^4 e^3 / 2``.

        Args:
            model: The parameters of the structure.
            fc2: ``|F_c|^2`` of the reflections ``rows``, whose dtype the results have; the
                model has an ``EXTI`` card.
            rows: The reflections ``fc2`` belongs to.

        Returns:
            The two derivatives, each shaped like ``fc2``.
        """
        dt = fc2.dtype
        k = torch.exp(model.logk).to(dt)
        c = self.ext_c[rows].to(dt)
        eps = self.extinction(model, fc2, rows)
        return (
            k * eps**3 * (1 + 0.5 * model.exti.to(dt) * c * fc2),
            k * (-0.5 * c * fc2**2 * eps**3),
        )

    def observable_jacobian(
        self,
        model: Model,
        fc2: torch.Tensor,
        rows: slice | torch.Tensor,
    ) -> tuple[torch.Tensor, list[torch.Tensor]]:
        """The derivatives of the observable ``kfc2`` of a chunk, from its ``|F_c|^2``.

        The slope ``d k |F_c*|^2 / d |F_c|^2`` (``extinction_slopes``) takes the derivative of
        ``|F_c|^2`` with respect to a parameter of the atoms to that of the observable. The global
        parameters have their own columns: ``log k`` (``k |F_c*|^2`` itself), ``EXTI``, the
        ``SWAT`` ``g`` and ``U`` and the twin fractions, ``(|F_k|^2 - |F_1|^2)`` times the slope.
        They are the derivatives with respect to the values of the model, which hold ``EXTI``
        and ``SWAT`` at their bounds.

        Args:
            model: The parameters of the structure.
            fc2: ``|F_c|^2`` of the reflections ``rows``, as ``fc2`` gives it; the results have
                its dtype.
            rows: The reflections ``fc2`` belongs to.

        Returns:
            The slope, shaped like ``fc2``, and the columns of the global parameters the model
            refines, in the order of the parameter vector.
        """
        p, dt = self.params, fc2.dtype
        k = torch.exp(model.logk).to(dt)
        eps = self.extinction(model, fc2, rows)
        columns = [k * fc2 * eps]
        if p.has_exti:
            slope, exti = self.extinction_slopes(model, fc2, rows)
            columns.append(exti)
        else:
            slope = k.expand_as(fc2)
        if p.has_swat:
            columns += [slope * j.to(dt) for j in self.swat_jacobian(model.swat, fc2, rows)]
        if len(self.components) > 1:
            main, *others = (
                self._fc2_component(c, model, rows).to(dt) for c in range(len(self.components))
            )
            columns += [slope * (other - main) for other in others]
        return slope, columns

    def kfc2_all(self) -> torch.Tensor:
        """``kfc2`` over every reflection at the current parameters.

        Returns:
            ``k |F_c*|^2`` per reflection, ``(n_refl,)``.
        """
        model = self.params.unpack()
        return self.map(lambda rows: self.kfc2(model, rows))

    def fc2_all(self) -> torch.Tensor:
        """``fc2`` over every reflection at the current parameters.

        Returns:
            ``|F_c|^2`` per reflection, ``(n_refl,)``.
        """
        model = self.params.unpack()
        return self.map(lambda rows: self.fc2(model, rows))

    def intensities_all(self) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """``fc2``, its ``extinction`` factor and ``kfc2`` of every reflection, from one pass.

        Returns:
            ``|F_c|^2``, the extinction factor and ``k |F_c*|^2`` per reflection, each
            ``(n_refl,)``, at the current parameters.
        """
        model = self.params.unpack()
        fc2 = self.map(lambda rows: self.fc2(model, rows))
        return (
            fc2,
            self.extinction(model, fc2),
            torch.exp(model.logk) * self.attenuate(model, fc2),
        )

    def fc_all(self, fpp: bool = True) -> torch.Tensor:
        """Complex ``F_c`` of every reflection at the current model, without gradient.

        No twin components, extinction or overall scale.

        Args:
            fpp: Whether ``F_c`` holds the ``f''`` of the ``DISP`` cards; without it, ``F_c`` is
                ``F - i D''``, that of ``f0 + f'``.

        Returns:
            Complex structure factors, ``(n_refl,)``.
        """
        with torch.no_grad():
            model = self.params.unpack()

            def chunk_fc(rows: slice | torch.Tensor) -> torch.Tensor:
                if fpp or self._fpp is None:
                    re, im = self._fc(model, rows)
                    return torch.complex(re, im)
                re, im, dr, di = self._fc(model, rows, anomalous=True)
                return torch.complex(re + di, im - dr)

            return self.map(chunk_fc)

    @contextmanager
    def eager(self) -> Iterator[None]:
        """Evaluate with the plain kernel, not the compiled one, which has no double backward."""
        previous, self._eager = self._eager, True
        try:
            yield
        finally:
            self._eager = previous

    @contextmanager
    def probe(self, d_re: torch.Tensor, d_im: torch.Tensor) -> Iterator[None]:
        """Add ``d_re + i d_im`` to the ``F_c`` of every reflection, before the solvent factor.

        A tensor that requires grad gives ``dS/dF`` of whatever is evaluated inside.

        Args:
            d_re: Real parts, ``(n_refl,)``.
            d_im: Imaginary parts, ``(n_refl,)``.
        """
        self._fc_delta = (d_re, d_im)
        try:
            yield
        finally:
            self._fc_delta = None

    def atom_terms(
        self,
        model: Model,
        rows: slice,
        atoms: torch.Tensor | None,
        dtype: torch.dtype,
        table: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Per-atom contributions ``c_a`` to ``F_c`` of a chunk: the analytic-Jacobian pieces.

        Phases are reduced modulo 2 pi in double precision before any cast, so float32 keeps them
        to 1e-7 rad.

        Args:
            model: The parameters of the structure.
            rows: The reflection chunk.
            atoms: Indices of the atoms to include, or ``None`` for all.
            dtype: Dtype of the returned tensors.
            table: The columns of ``atoms`` of an aspherical table
                (``formfactory.formfactors.structurefactor.table.FormFactorTable.subset``), instead
                of gathering them per chunk.

        Returns:
            ``(q, qq, Re c_a, Im c_a)``: the chunk's scattering vectors ``(S, m, 3)`` and their
            products ``(S, m, 6)`` in ``dtype``, and the real and imaginary terms, ``(S, m, k)``.
        """
        img = self.tensors[rows]
        if atoms is None:  # every atom: no gathers (an aspherical table is used in place)
            xa, ua, oa = model.x, model.u, model.occ
            tr, ti = self.table.atoms(rows)
        else:
            xa, ua, oa = model.x[atoms], model.u[atoms], model.occ[atoms]
            if table is not None:
                tr, ti = table[0][rows], table[1][rows]
            else:
                tr, ti = self.table.atoms(rows, atoms)
        # (m, S, k) tables as (S, m, k) views, the order of the Jacobian contractions
        tr, ti = tr.transpose(0, 1).to(dtype), ti.transpose(0, 1).to(dtype)
        if self.params.precision is Precision.SINGLE:
            assert img.shift_cycles is not None  # the images carry them in single precision
            qq, amp, c, sn = atom_terms(
                img.q, img.shift_cycles, xa, ua, oa, dtype, img.h, self.structure_factors.frac32(xa)
            )
        else:
            qq, amp, c, sn = atom_terms(img.q, img.shift, xa, ua, oa, dtype, wrap=True)
        qq = qq.to(dtype)
        if self.swat:
            amp = amp * self.swat_terms(model.swat, rows)[0].detach().to(dtype)[None, :, None]
        return img.q.to(dtype), qq, amp * (tr * c - ti * sn), amp * (tr * sn + ti * c)

    def jacobian_chunk(
        self,
        model: Model,
        rows: slice,
        atoms: torch.Tensor | None,
        dtype: torch.dtype,
        table: tuple[torch.Tensor, torch.Tensor] | None = None,
    ) -> tuple[torch.Tensor, ...]:
        """Per-atom Jacobian blocks of ``|F_c|^2`` for a chunk, and its ``|F_c|^2``.

        The blocks are those of the first twin component's ``|F_c|^2`` without the Friedel mean;
        ``|F_c|^2`` is the chunk's own, as ``fc2`` gives it.

        Args:
            model: The parameters of the structure.
            rows: The reflection chunk.
            atoms: Indices of the atoms to include, or ``None`` for all.
            dtype: Dtype of the Jacobian blocks; ``|F_c|^2`` is in the kernel's own precision.
            table: As for ``atom_terms``.

        Returns:
            ``(d|F|^2/dx, d|F|^2/dU, d|F|^2/d ln o, |F_c|^2)``, the blocks shaped
            ``(m, n_atoms, 3)``, ``(m, n_atoms, 6)`` and ``(m, n_atoms)``; the third block times
            ``1 / o_a`` is the occupancy derivative.
        """
        q, qq, re_c, im_c = self.atom_terms(model, rows, atoms, dtype, table)
        with self.eager():  # the chunk is not one of the compiled shape
            f_re, f_im = self._fc(model, rows)
            if len(self.components) > 1 or self.friedel_mean:
                fc2 = self.fc2(model, rows)
            else:
                fc2 = f_re * f_re + f_im * f_im
        fr, fi = f_re.to(dtype), f_im.to(dtype)
        g = fr[None, :, None] * im_c - fi[None, :, None] * re_c  # Im(F* c)
        r = fr[None, :, None] * re_c + fi[None, :, None] * im_c  # Re(F* c)
        jx = -2 * torch.einsum("smk,sma->mak", q, g)
        ju = -torch.einsum("smc,sma->mac", qq, r)
        return jx, ju, 2 * r.sum(0), fc2

    def fc_cotangent(self, weights: torch.Tensor) -> np.ndarray:
        """``dS/dRe F_c - i dS/dIm F_c`` per reflection, the density-response term's cotangent.

        ``S = sum w (F_o^2 - k F_c^2)^2`` (scale, extinction, solvent and Friedel averaging
        included), so that ``dS = Re sum_h cot_h dF_h`` for any change ``dF`` of the atomic and
        ``.fab`` ``F_c``, the sum the ``SWAT`` factor multiplies.

        Args:
            weights: Current reflection weights.

        Returns:
            The complex cotangent, ``(n_refl,)``.
        """
        p = self.params
        dre = torch.zeros(self.n_refl, dtype=torch.float64, device=p.device, requires_grad=True)
        dim = torch.zeros_like(dre, requires_grad=True)
        with self.probe(dre, dim):
            with torch.no_grad():
                model = p.unpack()
            for window, resid in self.residuals(model):
                (weights[window] * resid * resid).sum().backward()
        assert dre.grad is not None and dim.grad is not None  # the backward reached both probes
        return (dre.grad - 1j * dim.grad).detach().cpu().numpy()
