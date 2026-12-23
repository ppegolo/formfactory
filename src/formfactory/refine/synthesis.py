"""Fourier synthesis of a map on the unit-cell grid, and the kinds of map the engine makes."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np

MAP_KINDS = ("difference", "fo", "fc", "2fo-fc")


def fourier_synthesis(
    k: np.ndarray, values: np.ndarray, cell: np.ndarray, spacing: float = 0.25
) -> np.ndarray:
    """Fourier-synthesise a map on the unit-cell grid by FFT.

    ``rho(x) = (1/V) sum_k F(k) e^{-2 pi i k.x}``, the grid at most ``spacing`` Å along each
    axis and fine enough to hold every index (``n > 2 |h|_max``).

    Args:
        k: Distinct integer Miller indices, shape ``(m, 3)`` (a Friedel-complete set gives a
            real map).
        values: Structure-factor value at each index of ``k``.
        cell: Unit cell, rows the lattice vectors (Cartesian = fractional @ cell).
        spacing: Maximum grid spacing along each axis, Å.

    Returns:
        The map, e/Å^3.
    """
    from scipy.fft import fftn, next_fast_len

    k = np.asarray(k, dtype=int)
    cell = np.asarray(cell, dtype=float)
    lengths = np.linalg.norm(cell, axis=1)  # rows are the lattice vectors
    n = [
        next_fast_len(max(int(np.ceil(lengths[i] / spacing)), 2 * int(np.abs(k[:, i]).max()) + 1))
        for i in range(3)
    ]
    grid = np.zeros(n, dtype=complex)
    np.add.at(grid, (k[:, 0] % n[0], k[:, 1] % n[1], k[:, 2] % n[2]), values)
    # the forward transform's sign convention is the synthesis's
    return fftn(grid).real / abs(np.linalg.det(cell))


@dataclass(frozen=True)
class MapCoefficients:
    """``|F_o|`` and ``F_c`` on the distinct reciprocal points a refinement's reflections reach.

    Every map kind of ``MAP_KINDS`` follows from them (:meth:`values`).

    Attributes:
        k: Distinct integer Miller indices, ``(m, 3)``: every symmetry image of every measured
            reflection and its Friedel mate (unmeasured points are absent, i.e. zero; of several
            measured equivalents the first is used).
        fo: ``|F_o|`` on the model's scale with the extinction taken out, ``(m,)``.
        fc: Complex ``F_c`` at each index, without the ``f''`` of ``DISP``, ``(m,)``.
        cell: Unit cell, rows the lattice vectors, Å.
    """

    k: np.ndarray
    fo: np.ndarray
    fc: np.ndarray
    cell: np.ndarray

    def values(self, kind: str) -> np.ndarray:
        """The Fourier coefficients of a map, with the phases of ``F_c``.

        Args:
            kind: ``"difference"`` ``(|F_o| - |F_c|) e^{i phi_c}``, ``"fo"`` ``|F_o| e^{i phi_c}``,
                ``"fc"`` ``F_c``, ``"2fo-fc"`` ``(2|F_o| - |F_c|) e^{i phi_c}``.

        Returns:
            Complex coefficients, ``(m,)``.

        Raises:
            ValueError: ``kind`` is not one of ``MAP_KINDS``.
        """
        if kind not in MAP_KINDS:
            raise ValueError(f"kind must be one of {MAP_KINDS}, not {kind!r}")
        phase = np.exp(1j * np.angle(self.fc))
        amplitude = {
            "difference": self.fo - np.abs(self.fc),
            "fo": self.fo,
            "2fo-fc": 2 * self.fo - np.abs(self.fc),
        }
        return self.fc if kind == "fc" else amplitude[kind] * phase

    def map(self, kind: str = "2fo-fc", spacing: float = 0.25) -> np.ndarray:
        """The map on a grid over the whole unit cell, by FFT.

        ``rho[i, j, l]`` at fractional ``(i / n_a, j / n_b, l / n_c)``, the grid at most
        ``spacing`` Å along each axis and fine enough to hold every index.

        Args:
            kind: One of ``MAP_KINDS``.
            spacing: Maximum grid spacing, Å, along each cell axis.

        Returns:
            The map, ``(n_a, n_b, n_c)``, e/Å^3.
        """
        return fourier_synthesis(self.k, self.values(kind), self.cell, spacing)

    def save(self, path: str | Path) -> None:
        """Save the coefficients, for maps without the engine (:meth:`load`).

        Args:
            path: Output ``.npz`` file.
        """
        np.savez_compressed(path, k=self.k, fo=self.fo, fc=self.fc, cell=self.cell)

    @classmethod
    def load(cls, path: str | Path) -> MapCoefficients:
        """The coefficients saved by :meth:`save`.

        Args:
            path: The ``.npz`` file.

        Returns:
            The coefficients.
        """
        d = np.load(path)
        return cls(d["k"], d["fo"], d["fc"], d["cell"])
