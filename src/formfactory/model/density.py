"""A predicted density: auxiliary-basis coefficients on a set of atoms."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from formfactory.model.basis import AuxBasis


@dataclass(frozen=True)
class RIDensity:
    """Electron density as an expansion in the auxiliary basis of its atoms.

    Attributes:
        basis: Auxiliary basis of the atoms, functions in its order.
        positions: Atom positions, shape ``(n_atoms, 3)``, Å.
        coeffs: Expansion coefficients, shape ``(basis.nao,)``.
        charge_shift: Electrons added by charge normalisation when this density was predicted
            (0.0 for a density built directly, or derived from one with
            ``with_periodic_images``).
    """

    basis: AuxBasis
    positions: np.ndarray
    coeffs: np.ndarray
    charge_shift: float = 0.0

    @property
    def numbers(self) -> np.ndarray:
        """Atomic numbers, shape ``(n_atoms,)``."""
        return self.basis.atomic_numbers

    def with_periodic_images(self, cell: np.ndarray, images: int | np.ndarray = 1) -> RIDensity:
        """Extend the density of one cell with the images of its atoms.

        Images are ordered by translation (``i``, ``j``, ``k`` from ``-images`` to ``images``,
        ``k`` fastest), the cell's atoms in their order within each.

        Args:
            cell: Lattice vectors as rows, shape ``(3, 3)``, Å.
            images: Lattice translations on either side, one count for every axis or one per
                axis (1: the 27 cells around).

        Returns:
            The density of every atom of every image.
        """
        shifts = [np.arange(-n, n + 1) for n in np.broadcast_to(images, 3)]
        grid = np.stack(np.meshgrid(*shifts, indexing="ij"), axis=-1)
        translations = grid.reshape(-1, 3).astype(float) @ np.asarray(cell, dtype=float)
        positions = (translations[:, None, :] + self.positions[None, :, :]).reshape(-1, 3)
        numbers = np.tile(self.numbers, len(translations))
        coeffs = np.tile(self.coeffs, len(translations))
        return RIDensity(AuxBasis.build(numbers), positions, coeffs)
