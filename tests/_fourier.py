"""Reference Fourier transform of the auxiliary basis, with the atom positions, for the tests."""

import numpy as np

from formfactory.model.basis import AuxBasis, cartesian_powers
from formfactory.model.fourier import _gaussian_moment
from formfactory.structure.constants import BOHR


def _shell_fourier(ell: int, exps: np.ndarray, coeffs: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Cartesian-order Fourier transform of one shell's primitives, shape (nq, ncart)."""
    powers = cartesian_powers(ell)
    cart = np.zeros((len(q), len(powers)), dtype=complex)
    for a, c in zip(exps, coeffs, strict=True):
        gx = np.stack([_gaussian_moment(i, a, q[:, 0]) for i, _, _ in powers], axis=1)
        gy = np.stack([_gaussian_moment(j, a, q[:, 1]) for _, j, _ in powers], axis=1)
        gz = np.stack([_gaussian_moment(k, a, q[:, 2]) for _, _, k in powers], axis=1)
        cart += c * gx * gy * gz
    return cart


def fourier(basis: AuxBasis, positions_ang: np.ndarray, q_ang: np.ndarray) -> np.ndarray:
    """Analytic Fourier transform ``χ̃_P(q) = ∫ χ_P(r) e^{+iq·r} dr`` of every function.

    Args:
        basis: Auxiliary basis.
        positions_ang: Atomic positions in Angstrom, shape ``(n_atoms, 3)``.
        q_ang: Scattering vectors in Å⁻¹, shape ``(n_q, 3)``.

    Returns:
        Complex array of shape ``(n_q, basis.nao)``.
    """
    positions_bohr = np.asarray(positions_ang, dtype=float) / BOHR
    q = np.atleast_2d(np.asarray(q_ang, dtype=float))
    q_bohr = q * BOHR
    out = np.zeros((len(q), basis.nao), dtype=complex)
    for ishell in range(basis.n_shells):
        ell = int(basis.shell_l[ishell])
        start = int(basis.shell_offset[ishell])
        R = positions_bohr[basis.shell_atom[ishell]]
        phase = np.exp(1j * (q_bohr @ R))
        cart = _shell_fourier(ell, basis.shell_exps[ishell], basis.shell_coeffs[ishell], q_bohr)
        out[:, start : start + 2 * ell + 1] = (cart @ basis.cart2sph(ell)) * phase[:, None]
    return out


def reference_ri_form_factors(density, q):
    """Per-atom form factors of an ``RIDensity`` from the analytic transform of every function."""
    weighted = fourier(density.basis, density.positions, q) * density.coeffs[None, :]
    per_atom = np.add.reduceat(weighted, density.basis.atom_slices, axis=1)
    return per_atom * np.exp(-1j * (q @ density.positions.T))
