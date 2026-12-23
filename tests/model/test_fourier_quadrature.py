"""The analytic Fourier transform of the auxiliary basis against a direct quadrature in real
space."""

import numpy as np
import pytest
from numpy.polynomial.legendre import leggauss

from formfactory.model.basis import AuxBasis, cartesian_powers
from formfactory.model.fourier import origin_fourier
from formfactory.structure.constants import BOHR

Q_LENGTHS = [0.0, 0.5, 2.0, 5.0, 10.0, 20.0]  # Å⁻¹


def _quadrature(basis, q_bohr):
    """``∫ χ(r) e^{+iq·r} d^3r`` of the first atom's functions, by Gauss quadrature.

    ``χ = Σ_k c_k e^{-a_k r^2} Σ_c C_cm x^i y^j z^k`` with ``C`` the shell's cartesian-to-
    spherical matrix. Each primitive is integrated in spherical coordinates about ``q``:
    Gauss-Legendre in ``r`` up to ``sqrt(60 / a)`` and in ``cos θ``, enough points to resolve
    ``e^{i|q|r cos θ}``, and the trapezoidal rule in ``φ``, exact for the degree-``l`` polynomial.
    """
    element = basis.elements[0]
    out = np.zeros((len(q_bohr), element.n_fn), dtype=complex)
    for ishell in range(element.n_shells):
        ell = int(element.shell_l[ishell])
        powers = np.array(cartesian_powers(ell))
        c2s = basis.cart2sph(ell)
        start = int(element.shell_offset[ishell])
        n_phi = ell + 2
        phi = 2 * np.pi * np.arange(n_phi) / n_phi
        for iq, q in enumerate(q_bohr):
            q_norm = np.linalg.norm(q)
            z = q / q_norm if q_norm > 0 else np.array([0.0, 0.0, 1.0])
            x = np.cross(z, [0.3, 0.5, 0.7])
            x /= np.linalg.norm(x)
            frame = np.stack([x, np.cross(z, x), z])
            for a, c in zip(element.shell_exps[ishell], element.shell_coeffs[ishell], strict=True):
                r_max = np.sqrt(60 / a)
                n = int(0.7 * q_norm * r_max) + 40
                t, w_r = leggauss(n)
                r, w_r = r_max * (t + 1) / 2, w_r * r_max / 2
                cos_t, w_t = leggauss(n)
                sin_t = np.sqrt(1 - cos_t**2)
                local = np.stack(
                    [
                        sin_t[:, None] * np.cos(phi),
                        sin_t[:, None] * np.sin(phi),
                        np.broadcast_to(cos_t[:, None], (n, n_phi)),
                    ],
                    axis=-1,
                )
                unit = local @ frame
                angular = np.prod(unit[..., None, :] ** powers, axis=-1) @ c2s
                plane = np.exp(1j * q_norm * np.outer(cos_t, r))
                shell = np.einsum("t,tpm,tr->rm", w_t, angular, plane) * (2 * np.pi / n_phi)
                out[iq, start : start + 2 * ell + 1] += (
                    c * w_r * r ** (2 + ell) * np.exp(-a * r**2)
                ) @ shell
    return out


@pytest.mark.parametrize("z", [8, 53])
def test_the_analytic_transform_matches_a_direct_quadrature_to_1e_12(z):
    """Every shell of O and I (``l`` up to 4) at ``|q|`` up to 20 Å⁻¹ in six directions."""
    basis = AuxBasis.build([z])
    assert basis.elements[0].shell_l.max() == 4
    directions = np.random.default_rng(0).normal(size=(len(Q_LENGTHS), 3))
    directions /= np.linalg.norm(directions, axis=1, keepdims=True)
    q = directions * np.array(Q_LENGTHS)[:, None]
    reference = _quadrature(basis, q * BOHR)
    assert np.abs(reference[-1]).max() > 1e-3  # the tight shells still scatter at 20 Å⁻¹
    np.testing.assert_allclose(origin_fourier(basis, 0, q), reference, rtol=0, atol=1e-12)
