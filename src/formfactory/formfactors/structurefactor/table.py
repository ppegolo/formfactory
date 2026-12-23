"""The tabulated form factors of every image, reflection and atom, and where they are kept.

``FormFactorTable`` holds the real and imaginary halves of ``f_a(q_s)`` reflection-major (a
chunk of reflections is one contiguous block), on the device, in host memory or in a scratch file
(a table too large for one place is split by reflections over several), and gives the
structure-factor sum its rows. Form factors shared by the atoms of one kind
(spherical atoms: the element) are tabulated once per kind and gathered by ``ff_type``.
"""

from __future__ import annotations

import logging
import tempfile
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.provider import (
    FormFactorSource,
    KindProvider,
    TabulatedFormFactorProvider,
)

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.formfactors.structurefactor.images import SymmetryImages

log = logging.getLogger(__name__)


class TableBlock(NamedTuple):
    """A run of reflections of a table.

    Attributes:
        window: The reflections of the block.
        re: Real parts, ``(window, S, columns)``.
        im: Imaginary parts, likewise.
        ff_type: Atom kind of every atom when the columns are per kind, else ``None``.
    """

    window: slice
    re: Tensor
    im: Tensor
    ff_type: Tensor | None


class _Tier(NamedTuple):
    """The reflections ``window`` of a table, kept in one place.

    Attributes:
        window: The reflections the tier holds.
        re: Real parts, ``(window, S, columns)``.
        im: Imaginary parts, likewise.
        location: ``"gpu"``, ``"host"`` or ``"disk"``.
    """

    window: slice
    re: Tensor
    im: Tensor
    location: str


def _scratch_array(shape: tuple[int, ...], dtype: type, directory: str | Path | None) -> np.ndarray:
    """A zero-filled array backed by an already unlinked file in ``directory``.

    The operating system pages it (page cache, not process memory) and nothing is left behind.
    ``directory=None`` is the system temporary directory.
    """
    with tempfile.TemporaryFile(dir=directory) as f:
        f.truncate(int(np.prod(shape)) * np.dtype(dtype).itemsize)
        return np.memmap(f, dtype=dtype, mode="r+", shape=shape)


def _host_available() -> int:
    """Bytes of host memory this process can still take (0 where ``/proc`` does not exist).

    The kernel's ``MemAvailable``, capped by what is left under the ``memory.max`` of the
    process's cgroup (v2) and of every cgroup above it, e.g. a Slurm job's memory request. A
    cgroup's ``memory.current`` counts the page cache of the files read, which the kernel
    reclaims before it runs out; its ``inactive_file`` (``memory.stat``) is left out of it.
    """
    try:
        meminfo = Path("/proc/meminfo").read_text().split()
        free = int(meminfo[meminfo.index("MemAvailable:") + 1]) * 1024
        own = Path("/proc/self/cgroup").read_text().split("::")[-1].strip()
    except (OSError, ValueError):
        return 0
    root = Path("/sys/fs/cgroup")
    group = root / own.lstrip("/")
    for d in (group, *group.parents):
        try:
            limit = (d / "memory.max").read_text().strip()
            if limit != "max":
                stat = (d / "memory.stat").read_text().split()
                used = int((d / "memory.current").read_text())
                used -= int(stat[stat.index("inactive_file") + 1])
                free = min(free, int(limit) - used)
        except (OSError, ValueError):
            pass
        if d == root:
            break
    return free


class FormFactorTable:
    """The form factors of every image, reflection and atom of a set of reflections.

    Args:
        images: The images of the reflections the table covers.
        n_atoms: Number of atoms.
        device: Torch device of the structure-factor sum.
        directory: Directory for the scratch file of a table too large for the device; ``None``:
            the system temporary directory.
    """

    def __init__(
        self,
        images: SymmetryImages,
        n_atoms: int,
        device: str | torch.device,
        *,
        directory: str | Path | None = None,
    ) -> None:
        self.images = images
        self.n_atoms = n_atoms
        self.device = torch.empty((), device=device).device
        self.directory = directory
        #: Real and imaginary parts, ``(n_refl, S, columns)``, of the first tier (the whole table
        #: unless it is split); ``None`` before ``fill``
        self.re: Tensor | None = None
        self.im: Tensor | None = None
        #: The places the table is kept in, by reflection; one unless the table is split
        self.tiers: list[_Tier] = []
        #: Atom kind of every atom, when the columns are per kind (spherical atoms)
        self.ff_type: Tensor | None = None
        #: Where the table is, ``"gpu"``, ``"host"``, ``"disk"``, or the tiers of a split table
        #: in order of reflection, e.g. ``"gpu+host"``
        self.location: str | None = None
        self._subset: tuple[Tensor, Tensor, Tensor, Tensor] | None = None
        self._ahead: dict[tuple[int, int, int], tuple[Tensor, Tensor, torch.cuda.Event]] = {}
        self._stream: torch.cuda.Stream | None = None

    def fill(
        self,
        form_factors: FormFactorSource,
        block: int = 20000,
        dtype: str = "float32",
    ) -> None:
        """Tabulate ``f_a(q_s)`` for every image, reflection and atom (re/im).

        Filled block by block straight into the two halves, so the device never holds more
        than the table itself. The leading reflections stay on the device up to three quarters of
        its free memory, the next ones in pinned host memory up to half of what is available
        there, and the rest in a scratch file (memory-mapped: page cache, not process memory);
        ``location`` names the places used (``"host"`` on a CPU device). Off the device, each
        chunk is copied there when it is used.

        Args:
            form_factors: The provider to tabulate.
            block: Reflections tabulated per inner pass.
            dtype: ``"float32"`` (default: half the table's memory; only the tabulated value is
                rounded) or ``"float64"`` for a caller that needs the table free of that
                rounding, e.g. :func:`formfactory.aspherical_term`.
        """
        table_dtype = torch.float32 if dtype == "float32" else torch.float64
        fill, n_cols, self.ff_type = self.tabulator(form_factors, table_dtype)
        n_refl, n_ops = self.images.n_refl, self.images.n_ops
        self._subset = None
        self.re = self.im = None
        self.tiers = []
        self._ahead = {}
        if torch.cuda.is_available():
            torch.cuda.empty_cache()  # a released table must count as free memory below
        row_bytes = 2 * n_ops * n_cols * table_dtype.itemsize
        start = 0
        for where, n_rows in self._plan(n_refl, row_bytes):
            shape = (n_rows, n_ops, n_cols)  # reflection-major: a chunk is contiguous
            if where == "disk":
                np_dtype = np.float32 if dtype == "float32" else np.float64
                re = torch.from_numpy(_scratch_array(shape, np_dtype, self.directory))
                im = torch.from_numpy(_scratch_array(shape, np_dtype, self.directory))
            else:
                re, im = self._empty(shape, table_dtype, where)
            for lo in range(0, n_rows, block):
                hi = min(lo + block, n_rows)
                fill(start + lo, start + hi, re[lo:hi], im[lo:hi])
            self.tiers.append(_Tier(slice(start, start + n_rows), re, im, where))
            start += n_rows
        self.re, self.im = self.tiers[0].re, self.tiers[0].im
        self.location = "+".join(tier.location for tier in self.tiers)

    def _plan(self, n_refl: int, row_bytes: int) -> list[tuple[str, int]]:
        """The places the table goes to, with the number of reflections each takes, in order.

        Args:
            n_refl: Number of reflections.
            row_bytes: Bytes of one reflection (real and imaginary halves).

        Returns:
            ``(location, reflections)`` pairs adding up to ``n_refl``.
        """
        if self.device.type != "cuda":
            return [("host", n_refl)]
        free, _ = torch.cuda.mem_get_info(self.device)
        plan = []
        for where, room in (("gpu", 0.75 * free), ("host", 0.5 * _host_available())):
            n_rows = min(n_refl, int(room // row_bytes))
            if n_rows > 0:
                plan.append((where, n_rows))
                n_refl -= n_rows
        if n_refl > 0:
            plan.append(("disk", n_refl))
        return plan

    def _empty(
        self,
        shape: tuple[int, ...],
        dtype: torch.dtype,
        where: str,
    ) -> tuple[Tensor, Tensor]:
        """Two uninitialised tensors on the device or in host memory, pinned for a CUDA device."""
        if where == "gpu":
            return (
                torch.empty(shape, dtype=dtype, device=self.device),
                torch.empty(shape, dtype=dtype, device=self.device),
            )
        pin = self.device.type == "cuda"
        try:
            return (
                torch.empty(shape, dtype=dtype, pin_memory=pin),
                torch.empty(shape, dtype=dtype, pin_memory=pin),
            )
        except RuntimeError:  # the pinned allocation was refused
            size = 2 * int(np.prod(shape)) * dtype.itemsize
            log.warning(
                "pinned host memory refused for %.1f GB of the form-factor table; "
                "keeping it in pageable memory, which slows the transfers to the GPU",
                size / 1e9,
            )
            return torch.empty(shape, dtype=dtype), torch.empty(shape, dtype=dtype)

    def tabulator(
        self,
        form_factors: FormFactorSource,
        table_dtype: torch.dtype,
    ) -> tuple[Callable[[int, int, Tensor, Tensor], None], int, Tensor | None]:
        """Prepare to tabulate ``form_factors`` for any block of reflections.

        Args:
            form_factors: The provider to tabulate.
            table_dtype: Dtype of the tabulated values.

        Returns:
            ``(fill, n_cols, ff_type)``: ``fill(start, stop, re, im)`` writes the real and
            imaginary tables of reflections ``start:stop`` into ``re`` and ``im``, each ``(stop -
            start, S, n_cols)``; ``n_cols`` is the number of atom columns (or kinds) of one table
            row; ``ff_type`` is the atom kind of every atom when the columns are per kind.
        """
        images = self.images
        call: Any = form_factors
        by_hkl = (
            form_factors.by_hkl if isinstance(form_factors, TabulatedFormFactorProvider) else None
        )
        ff_type = None
        n_cols = self.n_atoms
        # form factors shared by atoms of one kind (spherical atoms: the element) are tabulated
        # once per kind and gathered per chunk; an aspherical table has one column per atom
        if isinstance(form_factors, KindProvider):
            types = form_factors.atom_types
            ff_type = torch.as_tensor(np.asarray(types), device=self.device)
            call = form_factors.by_type
            n_cols = int(np.max(types)) + 1

        def fill(start: int, stop: int, re: Tensor, im: Tensor) -> None:
            for s in range(images.n_ops):
                if by_hkl is not None:
                    f = by_hkl(images.h[s, start:stop])
                else:
                    f = call(images.q[s, start:stop])
                if not torch.is_tensor(f):  # a device tensor goes straight in
                    f = np.asarray(f)
                re[:, s] = torch.as_tensor(f.real, dtype=table_dtype)
                im[:, s] = torch.as_tensor(f.imag, dtype=table_dtype)

        return fill, n_cols, ff_type

    def rows(self, rows: slice | Tensor) -> tuple[Tensor, Tensor]:
        """Rows of the loaded table, as stored, on the device (copied there if it is elsewhere).

        A slice of reflections held in pinned host memory also starts the copy of the slice of the
        same size that follows, on a side stream, so that a loop over consecutive chunks overlaps
        the transfer of one with the sum over the previous.

        Args:
            rows: The reflections, a slice or an index.

        Returns:
            The real and imaginary parts, ``(len(rows), S, columns)``.
        """
        assert self.re is not None and self.im is not None  # fill() ran
        if isinstance(rows, slice):
            lo, hi, _ = rows.indices(self.images.n_refl)
            parts = [self._tier_rows(t, w) for t, w in self._pieces(lo, hi)]
            self._prefetch(hi, 2 * hi - lo)
            if len(parts) == 1:
                return parts[0]
            return torch.cat([p[0] for p in parts]), torch.cat([p[1] for p in parts])
        if len(self.tiers) == 1:
            return self._tier_rows(self.tiers[0], rows)
        parts, order = [], []
        for t in self.tiers:
            sel = ((rows >= t.window.start) & (rows < t.window.stop)).nonzero().flatten()
            if len(sel):
                parts.append(self._tier_rows(t, rows[sel] - t.window.start))
                order.append(sel)
        inverse = torch.argsort(torch.cat(order))
        return (
            torch.cat([p[0] for p in parts])[inverse],
            torch.cat([p[1] for p in parts])[inverse],
        )

    def _pieces(self, lo: int, hi: int) -> list[tuple[_Tier, slice]]:
        """The tiers the reflections ``lo:hi`` lie in, each with its slice from its own first."""
        return [
            (
                t,
                slice(
                    max(lo, t.window.start) - t.window.start,
                    min(hi, t.window.stop) - t.window.start,
                ),
            )
            for t in self.tiers
            if lo < t.window.stop and hi > t.window.start
        ]

    def _tier_rows(self, tier: _Tier, rows: slice | Tensor) -> tuple[Tensor, Tensor]:
        """Rows of one tier, indexed from its own first reflection, on the device."""
        if tier.re.device == self.device:
            return tier.re[rows], tier.im[rows]
        key = (tier.window.start, rows.start, rows.stop) if isinstance(rows, slice) else None
        if key in self._ahead:
            re, im, done = self._ahead.pop(key)
            stream = torch.cuda.current_stream(self.device)
            stream.wait_event(done)
            re.record_stream(stream)
            im.record_stream(stream)
            return re, im
        if isinstance(rows, torch.Tensor):
            rows = rows.cpu()
        return (
            tier.re[rows].to(self.device, non_blocking=True),
            tier.im[rows].to(self.device, non_blocking=True),
        )

    def _prefetch(self, lo: int, hi: int) -> None:
        """Start copying the reflections ``lo:hi`` held in pinned host memory to the device."""
        self._ahead = {}
        if self.device.type != "cuda":
            return
        for tier, w in self._pieces(lo, min(hi, self.images.n_refl)):
            if tier.location == "host":
                with torch.cuda.stream(self._side_stream()):
                    re = tier.re[w].to(self.device, non_blocking=True)
                    im = tier.im[w].to(self.device, non_blocking=True)
                    done = torch.cuda.Event()
                    done.record()
                self._ahead[(tier.window.start, w.start, w.stop)] = (re, im, done)

    def _side_stream(self) -> torch.cuda.Stream:
        """The stream the prefetch copies run on."""
        if self._stream is None:
            self._stream = torch.cuda.Stream(self.device)
        return self._stream

    def atoms(
        self,
        rows: slice | Tensor,
        atoms: Tensor | None = None,
    ) -> tuple[Tensor, Tensor]:
        """Rows of the loaded table with one column per atom.

        Args:
            rows: The reflections, a slice or an index.
            atoms: Indices of the atoms whose columns are wanted; every atom when omitted.

        Returns:
            The real and imaginary parts, ``(len(rows), S, len(atoms))``.
        """
        re, im = self.rows(rows)
        if self.ff_type is None:
            return (re, im) if atoms is None else (re[..., atoms], im[..., atoms])
        cols = self.ff_type if atoms is None else self.ff_type[atoms]
        return re[..., cols], im[..., cols]

    def subset(self, atoms: Tensor) -> tuple[Tensor, Tensor] | None:
        """The columns of ``atoms`` of an aspherical table, copied once (the table is fixed).

        Args:
            atoms: Indices of the atoms whose columns are wanted.

        Returns:
            The real and imaginary columns, ``None`` for a per-kind table, a table that is not
            wholly on the device or one whose copy does not fit in a quarter of the free memory.
        """
        assert self.re is not None and self.im is not None  # fill() ran
        if (
            self.ff_type is not None
            or len(self.tiers) > 1
            or self.re.device != self.device
            or not self.fits(
                2 * self.re[..., :1].numel() * len(atoms) * self.re.element_size(), fraction=0.25
            )
        ):
            return None
        if (
            self._subset is None
            or self._subset[0] is not self.re
            or not torch.equal(self._subset[1], atoms)
        ):
            self._subset = (
                self.re,
                atoms.clone(),
                self.re[..., atoms].contiguous(),
                self.im[..., atoms].contiguous(),
            )
        return self._subset[2:]

    def blocks(self) -> Iterator[TableBlock]:
        """The loaded table, one block per tier.

        Yields:
            The tiers in order of reflection: the whole table unless it is split.

        Raises:
            InputError: No form factors are tabulated yet.
        """
        if not self.tiers:
            raise InputError(
                "no form factors are tabulated yet: pass them to complex_fc, or to "
                "set_form_factors first"
            )
        for tier in self.tiers:
            yield TableBlock(tier.window, tier.re, tier.im, self.ff_type)

    def stream(
        self,
        form_factors: FormFactorSource,
        dtype: str,
        nbytes: int,
        align: int,
    ) -> Iterator[TableBlock]:
        """Tabulate ``form_factors`` one block of reflections at a time, leaving the table as it is.

        Each block is filled into one pair of buffers on the device, so the device never holds
        more than a block of the table. The provider is called on one image of a block at a time,
        and its output (real and imaginary) is no larger than ``nbytes`` either.

        Args:
            form_factors: The provider to tabulate.
            dtype: ``"float32"`` or ``"float64"``, the dtype of the tabulated values.
            nbytes: Size of each half of a block, about, and of the provider's output for one
                image of it, in bytes.
            align: Reflections per chunk of the sum; a block holds a whole number of them.

        Yields:
            The blocks in order, valid until the next one is asked for.
        """
        table_dtype = torch.float32 if dtype == "float32" else torch.float64
        fill, n_cols, ff_type = self.tabulator(form_factors, table_dtype)
        n_refl, n_ops = self.images.n_refl, self.images.n_ops
        # the provider returns two table dtypes (real and imaginary) per atom for one image
        row_bytes = max(n_ops, 2) * n_cols * torch.empty((), dtype=table_dtype).element_size()
        size = min(n_refl, max(1, nbytes // row_bytes // align) * align)
        re, im = (
            torch.empty((size, n_ops, n_cols), dtype=table_dtype, device=self.device)
            for _ in range(2)
        )
        for start in range(0, n_refl, size):
            stop = min(start + size, n_refl)
            fill(start, stop, re[: stop - start], im[: stop - start])
            yield TableBlock(slice(start, stop), re[: stop - start], im[: stop - start], ff_type)

    def fits(self, nbytes: int, fraction: float) -> bool:
        """Whether ``nbytes`` more on the device stay below ``fraction`` of its free memory.

        A CPU always has room: the tables that matter live on GPUs.

        Args:
            nbytes: Size of the allocation.
            fraction: Share of the free memory it may take.

        Returns:
            Whether it fits.
        """
        if self.device.type != "cuda":
            return True
        free, _ = torch.cuda.mem_get_info(self.device)
        return nbytes < fraction * free
