"""Lookup by Miller index: the rows of an index list, and the form-factor table on them."""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.provider import FormFactorProvider
from formfactory.structure.cell import Cell
from formfactory.structure.symmetry import hkl_code

log = logging.getLogger(__name__)

#: The windows of a file of records read in one call at most, and the gap between two records
#: looked up that is read through rather than skipped, in bytes.
_SPAN = 1 << 26
_GAP = 1 << 16


class IndexRows:
    """The row of each Miller index in a list of indices.

    Args:
        hkl: The list, ``(n, 3)``; the last row of a repeated index is the one found.
    """

    def __init__(self, hkl: np.ndarray) -> None:
        codes = hkl_code(np.asarray(hkl, dtype=int))
        self._perm = np.argsort(codes, kind="stable")
        self._sorted = codes[self._perm]

    def __call__(self, hkl: np.ndarray) -> np.ndarray:
        """The rows of ``hkl``.

        Args:
            hkl: Miller indices, ``(m, 3)``.

        Returns:
            The row of each index in the list, ``-1`` where it is absent, ``(m,)``.
        """
        code = hkl_code(hkl)
        pos = np.searchsorted(self._sorted, code, side="right") - 1
        hit = (pos >= 0) & (self._sorted[np.maximum(pos, 0)] == code)
        return np.where(hit, self._perm[np.maximum(pos, 0)], -1)


class RecordRows:
    """One field of a file of fixed-size records, read by row as it is looked up.

    A lookup reads the records it needs and nothing is kept, so the memory taken is that of the
    rows returned, whatever the size of the file. Records less than 64 KB apart are read in one
    call, within aligned 64 MB windows of the file.

    Args:
        path: The file.
        offset: Byte offset of the first record.
        record: The record type.
        field: The field looked up.
        n_rows: Number of records.
    """

    def __init__(
        self, path: str | Path, offset: int, record: np.dtype, field: str, n_rows: int
    ) -> None:
        self.path = Path(path)
        self.offset = offset
        self.record = record
        self.field = field
        self.shape = (n_rows, *record[field].shape)

    def __getitem__(self, rows: np.ndarray) -> np.ndarray:
        """The field of the records ``rows``.

        Args:
            rows: Row numbers, ascending and distinct, ``(m,)``.

        Returns:
            The field of every row, ``(m, *shape[1:])``.
        """
        found = np.empty((len(rows), *self.shape[1:]), dtype=self.record[self.field].base)
        if not len(rows):
            return found
        size = self.record.itemsize
        # records read in one call: no gap over _GAP between them, all in one _SPAN of the file
        cut = (np.diff(rows) * size > _GAP + size) | (np.diff(rows * size // _SPAN) > 0)
        bounds = np.r_[0, np.flatnonzero(cut) + 1, len(rows)]
        with self.path.open("rb") as handle:
            for lo, hi in zip(bounds[:-1], bounds[1:], strict=True):
                head, tail = int(rows[lo]), int(rows[hi - 1]) + 1
                handle.seek(self.offset + head * size)
                raw = handle.read((tail - head) * size)
                span = np.frombuffer(raw, dtype=self.record)[self.field]
                found[lo:hi] = span[rows[lo:hi] - head]
        return found


class IndexedTable:
    """A ``formfactory.formfactors.scattering.provider.TabulatedFormFactorProvider`` over an array.

    An index absent from the table is read from its Friedel mate, conjugated: the form factors
    of a real density (X-ray or electron) obey ``f(-h) = f(h)*``, and the dispersion is added
    after the conjugation. F(000) is taken from ``zero``; any other index missing with its mate
    is refused, with the range of ``|g|`` the table lacks and the one it must cover.

    Args:
        hkl: Miller index of every row, shape ``(n_rows, 3)``.
        values: Form factors, complex ``(n_rows, n_cols)`` or real ``(n_rows, n_cols, 2)``
            ``(re, im)`` pairs (the records of a ``.tscb``, read as they are looked up).
        cell: The cell, for the ``|g|`` of the indices in a refusal.
        columns: Table column of every atom, in atom order; all columns in file order if omitted.
        disp: Dispersion added to every row, one entry per atom.
        zero: Plain :class:`~formfactory.formfactors.scattering.provider.FormFactorProvider` of
            F(000), evaluated at ``q = 0`` when the table lacks it; ``None`` refuses it.
        friedel: Read a missing index from its Friedel mate; not for a table whose values hold
            the dispersion, which is not conjugated.
        source: Name for the error message.
    """

    def __init__(
        self,
        hkl: np.ndarray,
        values: np.ndarray | RecordRows,
        *,
        cell: Cell,
        columns: np.ndarray | None = None,
        disp: np.ndarray | None = None,
        zero: FormFactorProvider | None = None,
        friedel: bool = True,
        source: str = "table",
    ) -> None:
        self._rows = IndexRows(hkl)
        self.values = values
        self.columns = columns
        self.disp = disp if disp is not None else 0.0
        self.cell = cell
        self.zero = zero
        self.friedel = friedel
        self.source = source
        self._cache: dict[bytes, tuple[np.ndarray, np.ndarray]] = {}

    def _resolve(self, hkl: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row of every index (-1 if absent) and whether it needs conjugating.

        The last 16 index lists are memoised.
        """
        key = hkl.tobytes()
        hit = self._cache.get(key)
        if hit is not None:
            return hit
        rows = self._rows(hkl)
        conj = np.zeros(len(hkl), dtype=bool)
        if self.friedel:
            gap = rows < 0
            mate = self._rows(-hkl[gap])
            rows[gap] = mate
            conj[gap] = mate >= 0
        self._cache[key] = (rows, conj)
        if len(self._cache) > 16:
            del self._cache[next(iter(self._cache))]
        return rows, conj

    def by_hkl(self, h: np.ndarray) -> np.ndarray:
        """Form factors of the asymmetric unit for given reflection images.

        Args:
            h: Miller indices of the images, ``(n, 3)``.

        Returns:
            Complex form factors, ``(n, n_asym)``.

        Raises:
            InputError: An index other than F(000) is missing from the table, and so is its
                Friedel mate if read; or F(000) is, without ``zero``.
        """
        h = np.ascontiguousarray(h, dtype=np.int64)
        rows, conj = self._resolve(h)
        found = rows >= 0
        origin = ~found & ~h.any(axis=1) if self.zero is not None else np.zeros(len(h), bool)
        gap = ~found & ~origin
        if gap.any():
            g = np.linalg.norm(self.cell.q(h), axis=1) / (2 * np.pi)
            lo, hi, need = g[gap].min(), g[gap].max(), g.max()
            mates = " and from their Friedel mates" if self.friedel else ""
            raise InputError(
                f"{self.source}: {int(gap.sum())} reflection images missing from the table"
                f"{mates}, at |g| {lo:.3f} to {hi:.3f} 1/Å (sin(theta)/lambda {lo / 2:.3f} to "
                f"{hi / 2:.3f}); this run needs every index up to |g| {need:.3f} 1/Å "
                f"(sin(theta)/lambda {need / 2:.3f})"
            )
        width = len(self.columns) if self.columns is not None else self.values.shape[1]
        out = np.zeros((len(h), width), dtype=complex)
        unique, back = np.unique(rows[found], return_inverse=True)
        block = self.values[unique]
        if self.columns is not None:
            block = block[:, self.columns]
        block = block[..., 0] + 1j * block[..., 1] if block.ndim == 3 else block
        out[found] = block[back]
        out[conj] = out[conj].conj()
        if origin.any():
            assert self.zero is not None
            out[origin] = np.asarray(self.zero(np.zeros((1, 3))))
        return out + self.disp
