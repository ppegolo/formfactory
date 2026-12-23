"""Unit-cell geometry: lattice vectors, reciprocal space, and the CIF ADP convention."""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property

import numpy as np


@dataclass(frozen=True, eq=False)
class Cell:
    """Unit cell with lattice vectors stored as rows.

    Use ``frac @ cell.matrix`` to convert fractional positions to Cartesian coordinates.
    ``numpy.asarray(cell)`` returns a writable copy of the lattice vectors.

    Attributes:
        matrix: Lattice vectors as rows, ``(3, 3)``, Å; a read-only copy of the given array.
    """

    matrix: np.ndarray

    def __post_init__(self) -> None:
        """Keep a read-only copy of the lattice vectors."""
        matrix = np.array(self.matrix, dtype=float)
        matrix.flags.writeable = False
        object.__setattr__(self, "matrix", matrix)

    @classmethod
    def from_parameters(
        cls,
        a: float,
        b: float,
        c: float,
        alpha: float,
        beta: float,
        gamma: float,
    ) -> Cell:
        """The cell of the given parameters, angles in degrees.

        Standard crystallographic orientation: ``a`` along x, ``b`` in the xy plane.

        Args:
            a: Cell length, Å.
            b: Cell length, Å.
            c: Cell length, Å.
            alpha: Angle between ``b`` and ``c``, degrees.
            beta: Angle between ``a`` and ``c``, degrees.
            gamma: Angle between ``a`` and ``b``, degrees.

        Returns:
            The cell.
        """
        al, be, ga = np.radians([alpha, beta, gamma])
        cx = c * np.cos(be)
        cy = c * (np.cos(al) - np.cos(be) * np.cos(ga)) / np.sin(ga)
        cz = np.sqrt(max(c**2 - cx**2 - cy**2, 0.0))
        return cls(np.array([[a, 0.0, 0.0], [b * np.cos(ga), b * np.sin(ga), 0.0], [cx, cy, cz]]))

    def __array__(self, dtype: np.dtype | None = None, copy: bool | None = None) -> np.ndarray:
        """The lattice vectors as a writable array.

        Args:
            dtype: Type of the array.
            copy: Ignored; the array is always a copy.

        Returns:
            The ``(3, 3)`` array.
        """
        return np.array(self.matrix, dtype=dtype)

    @cached_property
    def inverse(self) -> np.ndarray:
        """The inverse of :attr:`matrix`.

        Returns:
            The read-only inverse, ``(3, 3)``; ``cart @ inverse`` is fractional.
        """
        inverse = np.linalg.inv(self.matrix)
        inverse.flags.writeable = False
        return inverse

    @cached_property
    def reciprocal(self) -> np.ndarray:
        """The reciprocal lattice vectors without the factor ``2π``.

        Returns:
            The vectors as rows, ``(3, 3)``, Å⁻¹; ``hkl @ reciprocal`` is ``q / 2π``.
        """
        return self.inverse.T

    def q(self, hkl: np.ndarray) -> np.ndarray:
        """Convert Miller indices to Cartesian scattering vectors in Å⁻¹.

        Throughout formfactory, ``q = 2π hkl @ reciprocal``. This gives
        ``q·r = 2π hkl·frac``, ``|q| = 2π / d`` and ``sin θ / λ = |q| / 4π``.

        Args:
            hkl: Miller indices, ``(n, 3)``.

        Returns:
            Scattering vectors, ``(n, 3)``, Å⁻¹.
        """
        return 2.0 * np.pi * np.asarray(hkl, dtype=float) @ self.reciprocal

    @cached_property
    def lengths(self) -> np.ndarray:
        """The cell lengths.

        Returns:
            ``(a, b, c)``, Å.
        """
        return np.linalg.norm(self.matrix, axis=1)

    @cached_property
    def angles(self) -> np.ndarray:
        """The cell angles.

        Returns:
            ``(alpha, beta, gamma)``, degrees.
        """
        a, b, c = self.matrix
        la, lb, lc = self.lengths

        def angle(u: np.ndarray, v: np.ndarray, lu: float, lv: float) -> float:
            return float(np.degrees(np.arccos(np.dot(u, v) / lu / lv)))

        return np.array([angle(b, c, lb, lc), angle(a, c, la, lc), angle(a, b, la, lb)])

    @cached_property
    def volume(self) -> float:
        """The cell volume.

        Returns:
            The volume, Å³.
        """
        return float(abs(np.linalg.det(self.matrix)))

    @cached_property
    def adp(self) -> np.ndarray:
        """The matrix ``M`` of the CIF ADP convention, ``U_cart = M U_cif Mᵀ``.

        Returns:
            ``matrixᵀ diag(a*, b*, c*)``, ``(3, 3)``, Å.
        """
        return self.matrix.T @ np.diag(np.linalg.norm(self.reciprocal, axis=1))

    @cached_property
    def adp_inverse(self) -> np.ndarray:
        """The inverse of ``adp``.

        Returns:
            The matrix, ``(3, 3)``, Å⁻¹.
        """
        return np.linalg.inv(self.adp)


def _cell(cell: Cell | np.ndarray) -> Cell:
    """``cell`` as a :class:`Cell`, whose derived quantities are cached."""
    return cell if isinstance(cell, Cell) else Cell(cell)


def adp_cif_to_cartesian(u_cif: np.ndarray, cell: Cell | np.ndarray) -> np.ndarray:
    """Cartesian displacement tensor from the CIF ``U^{ij}`` convention.

    CIF/SHELX ``U^{ij}`` are defined against the reciprocal axes so that the Debye-Waller
    exponent is ``-2π² Σ_ij h_i h_j a*_i a*_j U^{ij}``. With ``N = diag(a*, b*, c*)`` (reciprocal
    lengths without ``2π``) and ``cell`` the lattice vectors as rows, ``U_cart = cellᵀ N U N
    cell``, which makes a Debye-Waller factor built from :meth:`Cell.q` agree with the CIF
    exponent for every reflection. For an orthorhombic cell with axes along x, y, z this is the
    identity.

    Args:
        u_cif: CIF ``U^{ij}``, ``(3, 3)`` or ``(n, 3, 3)``, Å².
        cell: The cell, or its lattice vectors as rows, ``(3, 3)``, Å.

    Returns:
        The Cartesian tensor, in ``u_cif``'s shape.
    """
    m = _cell(cell).adp
    return np.einsum("ij,...jk,lk->...il", m, np.asarray(u_cif, dtype=float), m)


def adp_cartesian_to_cif(u_cart: np.ndarray, cell: Cell | np.ndarray) -> np.ndarray:
    """Inverse of ``adp_cif_to_cartesian``: CIF ``U^{ij}`` from Cartesian ``U``.

    Args:
        u_cart: Cartesian ``U``, ``(3, 3)`` or ``(n, 3, 3)``, Å².
        cell: The cell, or its lattice vectors as rows, ``(3, 3)``, Å.

    Returns:
        The CIF ``U^{ij}``, in ``u_cart``'s shape.
    """
    m_inv = _cell(cell).adp_inverse
    return np.einsum("ij,...jk,lk->...il", m_inv, np.asarray(u_cart, dtype=float), m_inv)
