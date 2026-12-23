"""Symmetry images of a set of reflections.

``F(h R_s) = F(h) e^{-2 pi i h . t_s}`` for every operation ``(R_s, t_s)`` of the space group, so
the structure-factor sum of a reflection list runs over the images ``SymmetryImages`` holds,
and ``ImageTensors`` is their copy on the device the sum runs on.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
import torch

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.structure.structure import Structure


@dataclass(frozen=True)
class SymmetryImages:
    """The images ``h R_s`` of reflections under the operations of a structure.

    Attributes:
        h: Miller indices of every image, ``(S, m, 3)`` integers.
        q: Scattering vectors of every image, ``(S, m, 3)``, Å⁻¹.
        shift: Phase shifts ``2 pi h . t_s``, ``(S, m)``.
    """

    h: np.ndarray
    q: np.ndarray
    shift: np.ndarray

    @classmethod
    def of(cls, structure: Structure, hkl: np.ndarray) -> SymmetryImages:
        """The images of ``hkl`` under every operation of ``structure``.

        Args:
            structure: The model, which gives the cell and the symmetry operations.
            hkl: Miller indices, ``(m, 3)``.

        Returns:
            The images.
        """
        operations = structure.operations
        hkl = np.asarray(hkl, dtype=int)
        h = np.einsum("ni,sij->snj", hkl, operations.rot)  # h R_s
        q = structure.cell.q(h.reshape(-1, 3)).reshape(h.shape)
        return cls(h, q, 2 * np.pi * np.einsum("ni,si->sn", hkl, operations.trans))

    @property
    def n_ops(self) -> int:
        """Number of symmetry operations."""
        return self.h.shape[0]

    @property
    def n_refl(self) -> int:
        """Number of reflections."""
        return self.h.shape[1]

    def __getitem__(self, rows: slice) -> SymmetryImages:
        """The images of some of the reflections.

        Args:
            rows: The reflections.

        Returns:
            Their images.
        """
        return SymmetryImages(self.h[:, rows], self.q[:, rows], self.shift[:, rows])

    def to(self, device: str | torch.device, single: bool) -> ImageTensors:
        """The images as tensors on ``device``.

        Args:
            device: Torch device.
            single: Whether the phases are evaluated in float32 cycles, which adds the indices and
                the shifts in cycles.

        Returns:
            The tensors.
        """
        dt = torch.float64
        q = torch.as_tensor(self.q, dtype=dt, device=device)
        shift = torch.as_tensor(self.shift, dtype=dt, device=device)
        if not single:
            return ImageTensors(q, shift)
        return ImageTensors(
            q,
            shift,
            torch.as_tensor(self.h, dtype=torch.float32, device=device),
            torch.as_tensor(
                np.remainder(self.shift / (2 * np.pi), 1.0), dtype=torch.float32, device=device
            ),
        )


@dataclass(frozen=True)
class ImageTensors:
    """``SymmetryImages`` on a device.

    Attributes:
        q: Scattering vectors, ``(S, m, 3)``, float64.
        shift: Phase shifts, ``(S, m)``, float64.
        h: Miller indices of every image, ``(S, m, 3)``, float32; with ``shift_cycles``, in
            single precision only.
        shift_cycles: Phase shifts in cycles reduced to [0, 1), ``(S, m)``, float32.
    """

    q: Tensor
    shift: Tensor
    h: Tensor | None = None
    shift_cycles: Tensor | None = None

    def __getitem__(self, rows: slice | Tensor) -> ImageTensors:
        """The images of some of the reflections.

        Args:
            rows: The reflections, a slice or an index.

        Returns:
            Their images.
        """
        return ImageTensors(
            self.q[:, rows],
            self.shift[:, rows],
            None if self.h is None else self.h[:, rows],
            None if self.shift_cycles is None else self.shift_cycles[:, rows],
        )
