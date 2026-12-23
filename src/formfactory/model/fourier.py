"""Analytic Fourier transform of the auxiliary basis.

The 1D factors of a primitive ``x^i y^j z^k exp(-a r^2)`` are Gaussians times physicists' Hermite
polynomials, ``∫ x^n exp(-a x^2) e^{+iqx} dx = i^n sqrt(pi/a) exp(-q^2/4a) (2 sqrt(a))^{-n}
H_n(q / (2 sqrt(a)))``; the cartesian components are combined into real spherical harmonics.
"""

from __future__ import annotations

import numpy as np
from scipy.special import eval_hermite

from formfactory.model.basis import AuxBasis, cartesian_powers
from formfactory.structure.constants import BOHR


def _gaussian_moment(n: int, a: float, q: np.ndarray) -> np.ndarray:
    prefactor = (1j**n) * np.sqrt(np.pi / a) * np.exp(-(q**2) / (4 * a))
    return prefactor * (2 * np.sqrt(a)) ** (-n) * eval_hermite(n, q / (2 * np.sqrt(a)))


def _axis_radial(
    ell: int, exps: np.ndarray, coeffs: np.ndarray, m0: np.ndarray, q: np.ndarray
) -> np.ndarray:
    """Complex transform of a shell's ``m = 0`` function along ``z``, one value per ``|q|``."""
    powers = cartesian_powers(ell)
    out = np.zeros(len(q), dtype=complex)
    origin = np.zeros(1)
    for a, c in zip(exps, coeffs, strict=True):
        gz = [_gaussian_moment(k, a, q) for k in range(ell + 1)]
        for (i, j, k), weight in zip(powers, m0, strict=True):
            if weight != 0.0:
                out += (
                    c
                    * weight
                    * _gaussian_moment(i, a, origin)[0]
                    * _gaussian_moment(j, a, origin)[0]
                    * gz[k]
                )
    return out


def origin_fourier(basis: AuxBasis, atom: int, q_ang: np.ndarray) -> np.ndarray:
    """Fourier transform of one atom's auxiliary functions centred at the origin.

    Every function of angular momentum ``l`` transforms to ``R(|q|) Y(q̂)``: the solid harmonic
    ``Y`` is the shell's own cartesian-to-spherical combination of ``q̂^i q̂^j q̂^k``, and the
    radial part ``R`` is read off along ``z``, where only the ``m = 0`` function has its
    ``z^l`` term. The cost per shell is one axis evaluation instead of the full angular
    transform, and the result depends on the atom only through its element.

    Args:
        basis: Auxiliary basis.
        atom: Index of the atom whose functions are transformed.
        q_ang: Scattering vectors in Å⁻¹, shape ``(n_q, 3)``.

    Returns:
        Complex array of shape ``(n_q, nao of the atom)``, in the atom's function order.
    """
    q = np.atleast_2d(np.asarray(q_ang, dtype=float)) * BOHR
    norm = np.linalg.norm(q, axis=1)
    unit = np.divide(q, norm[:, None], out=np.zeros_like(q), where=norm[:, None] > 0)
    element = basis.elements[basis.element_index[atom]]
    out = np.empty((len(q), element.n_fn), dtype=complex)
    angular: dict[int, np.ndarray] = {}
    for ishell in range(element.n_shells):
        ell = int(element.shell_l[ishell])
        c2s = basis.cart2sph(ell)
        if ell not in angular:
            monomials = np.stack(
                [
                    unit[:, 0] ** i * unit[:, 1] ** j * unit[:, 2] ** k
                    for i, j, k in cartesian_powers(ell)
                ],
                axis=1,
            )
            angular[ell] = monomials @ c2s
        m0 = int(np.argmax(np.abs(c2s[-1])))  # the z^l monomial is last in cartesian order
        radial = (
            _axis_radial(
                ell, element.shell_exps[ishell], element.shell_coeffs[ishell], c2s[:, m0], norm
            )
            / c2s[-1, m0]
        )
        start = int(element.shell_offset[ishell])
        out[:, start : start + 2 * ell + 1] = radial[:, None] * angular[ell]
    return out
