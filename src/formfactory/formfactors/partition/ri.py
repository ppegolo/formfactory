"""The RI partition: each auxiliary function belongs to the atom it is centred on.

The partition is that of Seifert, Brüx, Piel & Kleemiss, *Z. Kristallogr. Cryst. Mater.*
**241**, 283 (2026), doi:10.1515/zkri-2026-0013.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import torch

from formfactory.model.basis import element_basis
from formfactory.model.density import RIDensity
from formfactory.model.fourier import origin_fourier


class RIExpansion:
    """The RI partition's analytic form factors, with the interface of a Hirshfeld expansion.

    Every auxiliary function is assigned to the atom it is centred on, so the form factors are
    exact, not a quadrature: ``sum_A f_A(q) e^{i q.R_A}`` is the structure factor. They need no
    tabulation: the transform of an element's functions
    (``formfactory.model.fourier.origin_fourier``) is evaluated once per element and block
    of ``q`` and contracted with the coefficients of all atoms of that element in one product.

    Args:
        density: Predicted RI density.
        atoms: Atom indices whose columns are returned; ``None`` for every atom.
    """

    q_batch = 8192  # scattering vectors per block of the transform

    def __init__(self, density: RIDensity, atoms: np.ndarray | None) -> None:
        basis = density.basis
        columns = np.arange(len(basis.atomic_numbers)) if atoms is None else np.asarray(atoms, int)
        self.basis = basis
        self.n_atoms = len(columns)
        coeffs = np.asarray(density.coeffs, dtype=float)
        starts = basis.atom_slices
        numbers = basis.atomic_numbers[columns]
        # per element: output columns, a representative atom, coefficients (nao of the atom, n)
        self._groups = []
        for z in np.unique(numbers):
            cols = np.flatnonzero(numbers == z)
            members = columns[cols]
            width = element_basis(int(z)).n_fn
            coef = np.stack([coeffs[starts[a] : starts[a] + width] for a in members], axis=1)
            self._groups.append((cols, int(members[0]), coef))

    def evaluator(self, device: str, dtype: torch.dtype) -> Callable[[np.ndarray], torch.Tensor]:
        """The evaluation of the form factors at ``q``, as a complex tensor on ``device``.

        The products are formed in double precision and rounded once to ``dtype``.

        Args:
            device: Torch device the contraction and the result are on.
            dtype: ``torch.complex128`` or ``torch.complex64``.

        Returns:
            A callable of scattering vectors, Å⁻¹, shape ``(N, 3)``, returning the X-ray form
            factors in electrons, shape ``(N, n_atoms)``.
        """

        def evaluate(q: np.ndarray) -> torch.Tensor:
            q = np.atleast_2d(np.asarray(q, dtype=float))
            out = torch.empty((len(q), self.n_atoms), dtype=dtype, device=device)
            for start in range(0, len(q), self.q_batch):
                rows = slice(start, start + self.q_batch)
                for cols, atom, coef in self._groups:
                    transform = origin_fourier(self.basis, atom, q[rows])
                    product = torch.as_tensor(transform, device=device) @ torch.as_tensor(
                        coef, dtype=torch.complex128, device=device
                    )
                    out[rows, torch.as_tensor(cols, device=device)] = product.to(dtype)
            return out

        return evaluate

    def form_factors(self, q: np.ndarray) -> np.ndarray:
        """X-ray form factors (electrons) at ``q``.

        Args:
            q: Scattering vectors, Å⁻¹, shape ``(N, 3)``.

        Returns:
            Form factors, shape ``(N, n_atoms)``.
        """
        return self.evaluator("cpu", torch.complex128)(q).numpy()
