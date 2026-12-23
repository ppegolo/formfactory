"""The interface the structure-factor kernel consumes form factors through.

A plain callable ``q -> form factors`` (:class:`FormFactorProvider`), a callable that also knows
its atom kinds (``KindProvider``), or an object with a ``by_hkl`` method looked up by
reflection image (``TabulatedFormFactorProvider``). A provider built on a torch device
returns a ``torch.Tensor`` instead of a NumPy array. :class:`FormFactors` is the provider the
public functions return.
"""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, Protocol, runtime_checkable

import numpy as np

from formfactory.core.errors import InputError

if TYPE_CHECKING:
    import torch


class FormFactorProvider(Protocol):
    """A form-factor table evaluated at scattering vectors."""

    def __call__(self, q: np.ndarray, /) -> np.ndarray | torch.Tensor:
        """Form factors of the asymmetric unit at scattering vectors.

        Args:
            q: Scattering vectors, ``(n, 3)``, Å⁻¹ (with the ``2π``).

        Returns:
            Complex form factors, ``(n, n_asym)``.
        """
        ...


@runtime_checkable
class KindProvider(FormFactorProvider, Protocol):
    """A :class:`FormFactorProvider` whose atoms share form factors by kind.

    Spherical atoms depend on the element alone, so the kernel tabulates one column per kind
    through ``by_type`` and gathers the atoms' columns with ``atom_types``.

    Attributes:
        atom_types: Index of the kind of every atom, shape ``(n_asym,)``.
    """

    atom_types: np.ndarray

    def by_type(self, q: np.ndarray) -> np.ndarray:
        """Form factors of every kind at ``q``.

        Args:
            q: Scattering vectors as in ``__call__``, ``(n, 3)``.

        Returns:
            Complex form factors, ``(n, n_kinds)``.
        """
        ...


@runtime_checkable
class TabulatedFormFactorProvider(Protocol):
    """A form-factor table looked up by reflection image rather than evaluated at ``q``."""

    def by_hkl(self, h: np.ndarray) -> np.ndarray:
        """Form factors for reflection images.

        Args:
            h: Miller indices of the images, ``(n, 3)``.

        Returns:
            Complex form factors, ``(n, n_asym)``.
        """
        ...


#: What ``formfactory.formfactors.structurefactor.kernel.StructureFactors.set_form_factors``
#: accepts.
FormFactorSource = FormFactorProvider | TabulatedFormFactorProvider


class FormFactors:
    """Evaluate atomic form factors at scattering vectors ``q``.

    Convert Miller indices with :meth:`formfactory.Cell.q`. Pass one vector or an
    array of vectors. The result has one row per vector and one column per atom,
    in ``structure.atoms`` order. Units are electrons for X-rays and Å for electron
    diffraction.

    To include symmetry mates, use :class:`formfactory.StructureFactors`.

    Args:
        evaluate: The form factors at scattering vectors of shape ``(n, 3)``.
    """

    def __init__(self, evaluate: Callable[[np.ndarray], np.ndarray]) -> None:
        self._evaluate = evaluate

    def __call__(self, q: np.ndarray, /) -> np.ndarray:
        """The form factors at ``q``.

        Args:
            q: Scattering vectors, ``(n, 3)`` or ``(3,)``, Å⁻¹.

        Returns:
            Complex form factors, ``(n, n_asym)``.

        Raises:
            InputError: ``q`` has an invalid shape.
        """
        vectors = np.asarray(q, dtype=float)
        if vectors.shape == (3,):
            vectors = vectors[None]
        if vectors.ndim != 2 or vectors.shape[1] != 3:
            raise InputError(f"q: expected scattering vectors of shape (n, 3), got {vectors.shape}")
        return self._evaluate(vectors)
