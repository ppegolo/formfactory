"""Structure factors at the current model: symmetry images, form-factor table and their sum.

One reflection chunk's ``F_c`` is a fused sum over symmetry images and atoms
(``structure_factors``); :class:`StructureFactors` puts the images
(``formfactory.formfactors.structurefactor.images.SymmetryImages``) and the form-factor table
(``formfactory.formfactors.structurefactor.table.FormFactorTable``) of a reflection list together
and sums them at the positions, ``U`` and occupancies it is given, those of the
:class:`~formfactory.refine.parameters.StructureParameters` it holds, or
the model's own (:func:`~formfactory.structure.values.model_values`).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, NamedTuple, Protocol

import numpy as np
import torch

from formfactory.core.device import Precision, parse_device
from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.provider import FormFactorSource
from formfactory.formfactors.structurefactor.images import SymmetryImages
from formfactory.formfactors.structurefactor.table import FormFactorTable, TableBlock
from formfactory.structure.reflections import given_hkl
from formfactory.structure.structure import given_structure
from formfactory.structure.values import model_values

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.structure.structure import Structure


class Atoms(NamedTuple):
    """What the structure-factor sum reads of a model.

    Attributes:
        x: Cartesian positions, ``(n_atoms, 3)``.
        u: Cartesian ``U``, ``(n_atoms, 6)``.
        occ: Site occupancies, ``(n_atoms,)``.
    """

    x: Tensor
    u: Tensor
    occ: Tensor


class Parametrisation(Protocol):
    """What :class:`StructureFactors` reads of a parametrisation of the structure.

    :class:`~formfactory.refine.parameters.StructureParameters` is one.

    Attributes:
        device: Torch device of the parameters.
        precision: The precision of the sum.
    """

    device: torch.device
    precision: Precision

    def atoms(self) -> Atoms:
        """The positions, ``U`` and occupancies of the current parameters.

        Returns:
            The atoms the sum reads.
        """


def atom_terms(
    q: torch.Tensor,
    shift: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor,
    occ: torch.Tensor,
    dtype: torch.dtype,
    h: torch.Tensor | None = None,
    frac: torch.Tensor | None = None,
    wrap: bool = False,
) -> tuple[torch.Tensor, ...]:
    """The Debye-Waller amplitude and the cosine and sine of the phase of every atom.

    ``q`` and ``shift`` come with the images first or with the reflections first, the results in
    the same layout.

    Args:
        q: Scattering vectors, ``(A, B, 3)``.
        shift: Phase shift, ``(A, B)``.
        x: Cartesian atom positions, ``(n, 3)``.
        u: Cartesian U of every atom, ``(n, 6)``.
        occ: Site occupancy of every atom, ``(n,)``.
        dtype: Dtype of the amplitude and the phase.
        h: Miller indices of every image, ``(A, B, 3)``, float32, for phases in float32 cycles
            ``h.frac + shift`` (``shift`` then in cycles, in [0, 1)).
        frac: Fractional coordinates reduced modulo 1, ``(n, 3)``, float32, with ``h``.
        wrap: Whether the phase ``q.x + shift`` is reduced modulo 2 pi before it is cast to
            ``dtype``.

    Returns:
        ``(qq, amp, cos, sin)``: the products ``q_i q_j`` of ``q``, ``(A, B, 6)``, the amplitude
        ``o exp(-q U q / 2)`` and the cosine and sine of the phase, each ``(A, B, n)``.
    """
    qq = torch.stack(
        [
            q[..., 0] ** 2,
            q[..., 1] ** 2,
            q[..., 2] ** 2,
            2 * q[..., 0] * q[..., 1],
            2 * q[..., 0] * q[..., 2],
            2 * q[..., 1] * q[..., 2],
        ],
        dim=-1,
    )
    if h is not None:
        assert frac is not None
        t = h @ frac.T + shift[..., None]  # cycles, float32
        phase = 2 * np.pi * (t - torch.round(t))
    else:
        phase = q @ x.T + shift[..., None]
        if wrap:
            phase = torch.remainder(phase, 2 * np.pi)
    amp = occ.to(dtype) * torch.exp(-0.5 * qq.to(dtype) @ u.to(dtype).T)
    phase = phase.to(dtype)
    return qq, amp, torch.cos(phase), torch.sin(phase)


def structure_factors(
    q: torch.Tensor,
    shift: torch.Tensor,
    x: torch.Tensor,
    u: torch.Tensor,
    occ: torch.Tensor,
    tr: torch.Tensor,
    ti: torch.Tensor,
    precision: Precision,
    fpp: torch.Tensor | None = None,
    ff_type: torch.Tensor | None = None,
    h: torch.Tensor | None = None,
    frac: torch.Tensor | None = None,
    dw_fix: torch.Tensor | None = None,
) -> tuple[torch.Tensor, ...]:
    """Real and imaginary ``F_c`` of one reflection chunk.

    The form factors ``tr``/``ti`` are reflection-major, the layout of the engine's tables, so a
    chunk is one contiguous block.

    Args:
        q: Scattering vectors of every image, ``(S, m, 3)``.
        shift: Phase shift of every image, ``(S, m)``.
        x: Cartesian atom positions, ``(n, 3)``.
        u: Cartesian U of every atom, ``(n, 6)``.
        occ: Site occupancy of every atom, ``(n,)``.
        tr: Real part of the tabulated form factors, ``(m, S, n)`` (or ``(m, S, k)`` with
            ``ff_type``).
        ti: Imaginary part of the tabulated form factors, likewise.
        precision: The precision of the sum; ``SINGLE`` takes the phases from ``h`` and
            ``frac``.
        fpp: Dispersive ``f''`` of every atom, when the anomalous term ``D''`` is also wanted.
        ff_type: Atom kind of every atom, ``(n,)``, when ``tr``/``ti`` are a compact per-kind
            table (one column per element) rather than one column per atom; the gather then
            happens inside the traced kernel, which a compiled kernel fuses with its product.
        h: Miller indices of every image, ``(S, m, 3)``, float32, for phases in float32 cycles
            ``h.frac + shift`` (``shift`` then in cycles, in [0, 1)); in ``SINGLE`` only.
        frac: Fractional coordinates reduced modulo 1, ``(n, 3)``, float32, with ``h``.
        dw_fix: Per-reflection, per-atom factor on the amplitudes, ``(m, n)``, or ``None``.

    Returns:
        ``(re, im)``, each ``(m,)``; with ``fpp`` given, ``(re, im, d_re, d_im)`` where
        ``d_re``/``d_im`` are the real and imaginary parts of ``D'' = sum f'' amp e^{i phase}``.
    """
    if ff_type is not None:
        tr, ti = tr[..., ff_type], ti[..., ff_type]

    # (m, S, n): small q and shift first, the products below follow their order
    double = precision is Precision.DOUBLE
    _, amp, c, s = atom_terms(
        q.transpose(0, 1),
        shift.transpose(0, 1),
        x,
        u,
        occ,
        x.dtype if double else torch.float32,
        None if h is None else h.transpose(0, 1),
        frac,
        wrap=not double,
    )
    if double:
        tr, ti = tr.to(amp.dtype), ti.to(amp.dtype)
    if dw_fix is not None:
        amp = amp * dw_fix.to(amp.dtype)[:, None, :]
    re = (amp * (tr * c - ti * s)).sum(dim=(1, 2)).to(x.dtype)
    im = (amp * (tr * s + ti * c)).sum(dim=(1, 2)).to(x.dtype)
    if fpp is None:
        return re, im
    # D'' = sum f'' amp e^{i phase}: the anomalous part, for Friedel-averaged intensities
    afpp = amp * fpp.to(amp.dtype)
    return re, im, (afpp * c).sum(dim=(1, 2)).to(x.dtype), (afpp * s).sum(dim=(1, 2)).to(x.dtype)


class StructureFactors:
    """Calculate structure factors by summing over atoms and symmetry images.

    Use :meth:`complex_fc` for all reflections or :meth:`fc_chunk` for a subset
    with explicit coordinates, displacement parameters and occupancies.

    Args:
        structure: Crystal structure, including cell, wavelength and symmetry.
        hkl: Miller indices, ``(n, 3)``.
        params: Alternative parametrisation. By default, use the structure's
            values in double precision, including riding atoms.
        device: Torch device when ``params`` is omitted. ``"auto"`` selects a GPU
            if available.
        chunk: Reflections per block. The default CPU memory budget is one
            hundredth of the GPU budget.
        table_dir: Scratch directory for large tables. Defaults to the system
            temporary directory.
        table: Existing form-factor table to reuse, for example across twin
            components. Otherwise create a new table.

    Raises:
        InputError: Invalid structure or Miller indices, or a wavelength too long
            for the reflections.
    """

    def __init__(
        self,
        structure: Structure,
        hkl: np.ndarray,
        params: Parametrisation | None = None,
        *,
        device: str = "auto",
        chunk: int | None = None,
        table_dir: str | Path | None = None,
        table: FormFactorTable | None = None,
    ) -> None:
        structure, hkl = given_structure(structure), given_hkl(hkl)
        self.params = params
        if params is None:
            dev = torch.device(parse_device(device))
            self.precision = Precision.DOUBLE
            values = model_values(structure)
            x, u, occ = (
                torch.as_tensor(v, dtype=torch.float64, device=dev)
                for v in (values.x, values.u, values.occupancy)
            )
            self._values = Atoms(x, u, occ)
        else:
            dev, self.precision = params.device, params.precision
        #: The images of the reflections
        self.images = SymmetryImages.of(structure, hkl)
        if structure.wavelength:
            q_max = np.linalg.norm(self.images.q[0], axis=1).max()
            sin_max = structure.wavelength * q_max / (4 * np.pi)
            if sin_max >= 1.0:
                raise InputError(
                    f"wavelength {structure.wavelength} A on CELL is too long for these data "
                    f"(sin theta {sin_max:.3f} > 1 at d = {2 * np.pi / q_max:.3f} A): check CELL"
                )
        #: The images on the device
        self.tensors = self.images.to(dev, self.precision is Precision.SINGLE)
        #: The form-factor table, shared when ``table`` was given
        self.table = table or FormFactorTable(
            self.images, len(structure.atoms), dev, directory=table_dir
        )
        # q = 2 pi h M with M the reciprocal cell: q.x = 2 pi h.(x M^T)
        if self.precision is Precision.SINGLE:
            self._to_frac = torch.tensor(structure.cell.inverse, dtype=torch.float64, device=dev)
        per_row = self.images.n_ops * len(structure.atoms)
        # elements per temporary: a GPU takes large chunks, a CPU the ones that stay in cache
        budget = 4e7 if torch.device(dev).type == "cuda" else 4e5
        self.chunk = chunk or max(64, int(budget // per_row))

    @property
    def n_ops(self) -> int:
        """Number of symmetry operations."""
        return self.images.n_ops

    @property
    def n_refl(self) -> int:
        """Number of reflections."""
        return self.images.n_refl

    def set_form_factors(
        self,
        form_factors: FormFactorSource,
        block: int = 20000,
        dtype: str = "float32",
    ) -> None:
        """Tabulate ``f_a(q_s)`` for every image, reflection and atom (``FormFactorTable.fill``).

        Args:
            form_factors: The provider to tabulate.
            block: Reflections tabulated per inner pass.
            dtype: ``"float32"`` (default) or ``"float64"``, the dtype of the tabulated values.
        """
        self.table.fill(form_factors, block, dtype)

    def complex_fc(
        self,
        form_factors: FormFactorSource | None = None,
        table_dtype: str = "float32",
        stream_bytes: int | None = None,
    ) -> np.ndarray:
        """Calculate complex ``F_c`` for every reflection at the current geometry.

        The sum includes occupancies, riding atoms and symmetry images. It excludes
        solvent, ``.fab`` corrections, twin components, extinction and overall scale.
        Dispersion depends on the supplied form factors. By default,
        :func:`formfactory.iam_form_factors` includes ``DISP``.

        For the ML correction without dispersion, use :func:`formfactory.aspherical_term`.

        Args:
            form_factors: Atomic form factors to tabulate. Omit to reuse the current table.
            table_dtype: Precision for ``set_form_factors``.
            stream_bytes: Approximate byte limit per real or imaginary block. Streaming
                requires ``form_factors`` and preserves any previously loaded table.

        Returns:
            Complex structure factors, shape ``(n_refl,)``, a NumPy array on the host.

        Raises:
            ValueError: ``stream_bytes`` without ``form_factors``.
        """
        if stream_bytes is not None:
            if form_factors is None:
                raise ValueError("stream_bytes needs the form factors to tabulate")
            blocks = self.table.stream(form_factors, table_dtype, stream_bytes, self.chunk)
        else:
            if form_factors is not None:
                self.set_form_factors(form_factors, dtype=table_dtype)
            blocks = self.table.blocks()
        with torch.no_grad():
            parts = self._block_sums(blocks, self._atoms())
        re = torch.cat([p[0] for p in parts]).cpu().numpy()
        im = torch.cat([p[1] for p in parts]).cpu().numpy()
        return re + 1j * im

    def _atoms(self) -> Atoms:
        """The positions, ``U`` and occupancies summed: those of ``params`` now, or the values."""
        return self._values if self.params is None else self.params.atoms()

    def fc(self) -> torch.Tensor:
        """:meth:`complex_fc` from the loaded table, differentiable, on the parameters' device.

        Returns:
            Complex tensor, ``(n_refl,)``.
        """
        parts = self._block_sums(self.table.blocks(), self._atoms())
        return torch.complex(torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts]))

    def _block_sums(
        self,
        blocks: Iterator[TableBlock],
        atoms: Atoms,
    ) -> list[tuple[Tensor, ...]]:
        """The atoms' ``F_c`` of every chunk of every table block."""
        parts = []
        for block in blocks:
            start, stop = block.window.start, block.window.stop
            for i in range(start, stop, self.chunk):
                j = min(i + self.chunk, stop)
                own = slice(i - start, j - start)
                parts.append(
                    self.fc_chunk(
                        slice(i, j),
                        atoms.x,
                        atoms.u,
                        atoms.occ,
                        table=(
                            block.re[own].to(atoms.x.device),
                            block.im[own].to(atoms.x.device),
                            block.ff_type,
                        ),
                    )
                )
        return parts

    def frac32(self, x: torch.Tensor) -> torch.Tensor:
        """Fractional coordinates of ``x``, reduced modulo 1 in float64, as float32.

        Args:
            x: Cartesian positions, ``(n, 3)``.

        Returns:
            The fractional coordinates, ``(n, 3)``, float32.
        """
        f = x @ self._to_frac
        return (f - torch.floor(f)).float()

    def fc_chunk(
        self,
        rows: slice | torch.Tensor,
        x: torch.Tensor,
        u: torch.Tensor,
        occ: torch.Tensor,
        table: tuple[torch.Tensor, torch.Tensor, torch.Tensor | None] | None = None,
        fpp: torch.Tensor | None = None,
        dw_fix: torch.Tensor | None = None,
        kernel: Callable[..., tuple[torch.Tensor, ...]] = structure_factors,
    ) -> tuple[torch.Tensor, ...]:
        """The atoms' real and imaginary ``F_c`` of a chunk of reflections.

        Args:
            rows: The chunk of reflections, a slice or an index.
            x: Cartesian positions, ``(n_atoms, 3)``.
            u: Cartesian ``U``, ``(n_atoms, 6)``.
            occ: Site occupancies, ``(n_atoms,)``.
            table: The chunk's own real and imaginary tables and atom kinds, in place of the rows
                of the loaded one.
            fpp: Dispersive ``f''`` of every atom, for the anomalous term.
            dw_fix: Per-reflection, per-atom factor on the amplitudes.
            kernel: The function that sums the chunk, ``structure_factors`` or a compiled
                version of it.

        Returns:
            ``(re, im)``, or with ``fpp`` ``(re, im, d_re, d_im)`` as ``structure_factors``.
        """
        if table is None:
            tr, ti = self.table.rows(rows)
            ff_type = self.table.ff_type
        else:
            tr, ti, ff_type = table
        img = self.tensors[rows]
        if self.precision is Precision.SINGLE:
            return kernel(
                img.q,
                img.shift_cycles,
                x,
                u,
                occ,
                tr,
                ti,
                self.precision,
                fpp,
                ff_type,
                img.h,
                self.frac32(x),
                dw_fix,
            )
        return kernel(
            img.q, img.shift, x, u, occ, tr, ti, self.precision, fpp, ff_type, dw_fix=dw_fix
        )
