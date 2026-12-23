"""Free-atom spherically averaged densities, the promolecule of the Hirshfeld partition.

Each element is shipped as a handful of contracted-Gaussian shells (exponents and raw contraction
coefficients) plus a small density matrix restricted to the shells' "m=0" AOs: the radial density
is the quadratic form of these on the z-axis, exactly what a restricted Hartree-Fock atom in
``def2-svp`` (with its ECP from rubidium on) gives along any direction by spherical symmetry. The
same file holds, for each element from rubidium on, the core electrons its ECP replaces, taken from
the all-electron scalar-relativistic atom (``core_density``). See ``tools/export_free_atoms.py``
for how the data is produced from pyscf.
"""

from __future__ import annotations

from collections.abc import Iterable
from functools import cache
from pathlib import Path

import numpy as np

_DATA_PATH = Path(__file__).resolve().parent / "data" / "free_atoms.npz"
_FIRST_ECP_ELEMENT = 37

#: Radial grid of ``free_atom_radial_table``, Bohr: dense near the nucleus, linear beyond.
RADII = np.concatenate([np.linspace(0.0, 1.0, 2001)[:-1], np.linspace(1.0, 20.0, 7601)])


def _variant(z: int) -> str:
    """``"ecp"`` (``def2-svp``'s) from rubidium on, ``"ae"`` below."""
    return "ecp" if z >= _FIRST_ECP_ELEMENT else "ae"


@cache
def _shells(z: int, tag: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """``(l, nprim, exp, coeff, dm)`` of every shell of this element's ``tag`` table."""
    with np.load(_DATA_PATH) as data:
        prefix = f"{z}_{tag}_"
        if f"{prefix}l" not in data:
            raise ValueError(f"no free-atom data for Z={z} ({tag})")
        return (
            data[f"{prefix}l"],
            data[f"{prefix}nprim"],
            data[f"{prefix}exp"],
            data[f"{prefix}coeff"],
            data[f"{prefix}dm"],
        )


def _radial_density(z: int, tag: str, r: np.ndarray) -> np.ndarray:
    """The quadratic form of the ``tag`` table of element ``z`` at radii ``r`` (Bohr)."""
    ell, nprim, exp, coeff, dm = _shells(z, tag)
    bounds = np.concatenate([[0], np.cumsum(nprim)])
    g = np.empty((len(ell), len(r)))
    for s, ang in enumerate(ell):
        lo, hi = bounds[s], bounds[s + 1]
        g[s] = (coeff[lo:hi, None] * np.exp(-np.outer(exp[lo:hi], r**2))).sum(axis=0) * r**ang
    return np.einsum("ir,ij,jr->r", g, dm, g)


@cache
def free_atom_radial_table(z: int) -> tuple[np.ndarray, np.ndarray]:
    """The tabulated free-atom radial density behind ``free_atom_density``.

    Args:
        z: Atomic number.

    Returns:
        ``(radii, rho)`` in Bohr and electrons / Bohr^3, on the same radial grid for every
        element.
    """
    return RADII, _radial_density(z, _variant(z), RADII)


def core_density(z: int, distances_bohr: np.ndarray) -> np.ndarray:
    """Density of the core electrons the ECP of element ``z`` replaces, at radial distances.

    The core orbitals of the restricted, spherically averaged all-electron atom with the
    scalar-relativistic X2C Hamiltonian, evaluated exactly rather than interpolated, since the
    innermost shells of the heaviest elements are a hundredth of a Bohr wide. It integrates to
    ``n_core(z)`` electrons.

    Raises a ``ValueError`` for an element without an ECP core (below rubidium).

    Args:
        z: Atomic number.
        distances_bohr: Distances from the nucleus in Bohr, any shape.

    Returns:
        Density in electrons / Bohr^3, same shape as ``distances_bohr``.
    """
    r = np.asarray(distances_bohr, dtype=float)
    return np.reshape(_radial_density(int(z), "core", r.reshape(-1)), r.shape)


def free_atom_density(z: int, distances_bohr: np.ndarray) -> np.ndarray:
    """Spherically averaged free-atom density of element ``z`` at radial distances.

    Args:
        z: Atomic number.
        distances_bohr: Distances from the nucleus in Bohr, any shape.

    Returns:
        Density in electrons / Bohr^3, same shape as ``distances_bohr``.
    """
    radii, rho = free_atom_radial_table(int(z))
    return np.interp(np.asarray(distances_bohr, dtype=float), radii, rho, right=0.0)


def free_atom_table_stack(elements: Iterable[int]) -> tuple[np.ndarray, np.ndarray]:
    """The free-atom radial densities of ``elements`` stacked on their shared radial grid.

    Args:
        elements: Atomic numbers, one row each.

    Returns:
        ``(radii, table)``: the grid, Bohr, ``(n_r,)``, and the densities, electrons / Bohr^3,
        ``(len(elements), n_r)``.
    """
    return RADII, np.stack([free_atom_radial_table(int(z))[1] for z in elements])
