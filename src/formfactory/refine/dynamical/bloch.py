"""Bloch-wave physics: the structure matrix, excitation errors, Bloch-wave amplitudes, R factors.

Independent implementation, in PyTorch with autodiff, of the algorithm published by Palatinus,
Petříček & Corrêa, *Acta Cryst.* **A71**, 235 (2015), in the continuous-rotation variant of Klar
*et al.*, *Nat. Chem.* **15**, 848 (2023). Nothing here calls Jana2020/Dyngo or Olex2's ACED.

The crystal potential enters the Bloch-wave equations through its Fourier coefficients

    U_g = gamma * F_e(-g) / (pi * V)         [Å^-2]

with ``F_e(g)`` the electron structure factor in Å (Peng / *International Tables* convention,
``f_e(s) = 0.023934 (Z - f_x)/s^2``, ``s = sin(theta)/lambda``), ``V`` the cell volume in Å^3 and
``gamma = 1 + eU/(m0 c^2)`` the relativistic factor (1.3914 at 200 kV). Absorption adds an
absorptive potential proportional to the elastic one, ``U_g -> U_g (1 + i a)``, which makes the
potential part of the structure matrix ``(1 + i a)`` times a Hermitian matrix, so that the matrix
is not Hermitian.

For a beam set ``{g}`` the structure matrix is

    M_gg = S_g,      M_gh = U_(g-h) / (2 K),      K = 1/lambda

and the scattered amplitudes after a thickness ``t`` are the first column of
``exp(2 pi i M t)``, i.e. ``psi_g(t) = [exp(2 pi i M t)]_{g,0}``; ``I_g = |psi_g|^2``. In the
thin-crystal limit this reduces to ``I_g = (pi t |U_g| / K)^2 sinc^2(pi t S_g)``, the kinematical
intensity, and the two-beam case to the Pendellösung ``I_g = sin^2(pi t |U_g| / K)`` at
``S_g = 0`` (see ``tests/refine/dynamical/test_dynamical.py``).

The beam set of a matrix is the reflections with ``|g| <= g_max`` and ``|S_g| <= sg_matrix`` at
some integration point of the block
(:class:`~formfactory.refine.dynamical.settings.DynamicalSettings`); beams outside it are left out
of the matrix, not folded in as Bethe (Löwdin) potentials.
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import scipy.constants as sc
import torch

#: rest energy of the electron, keV
ELECTRON_REST_ENERGY = sc.m_e * sc.c**2 / sc.e * 1e-3
#: Planck constant times the speed of light, keV Å
PLANCK_C = sc.h * sc.c / sc.e * 1e7
#: Jana's instability factor ``u`` of the weight ``1/(sigma(F)^2 + (u F)^2)`` of a refinement on
#: ``F``
INSTABILITY = 0.01
#: smallest gap between two eigenvalues of a matrix that ``bloch_amplitudes`` solves by ``eigh``,
#: in machine epsilons of the largest eigenvalue
EIGH_GAP = 10.0


def relativistic_gamma(voltage_kv: float) -> float:
    """``1 + eU/(m0 c^2)``: 1.3914 at 200 kV.

    Args:
        voltage_kv: Accelerating voltage, kV.

    Returns:
        The relativistic factor.
    """
    return 1.0 + voltage_kv / ELECTRON_REST_ENERGY


def voltage_from_wavelength(wavelength: float) -> float:
    """Accelerating voltage (kV) from the relativistic electron wavelength (Å).

    ``lambda = hc / sqrt(eU (eU + 2 m0 c^2))``, inverted in closed form, with the CODATA constants
    of :mod:`scipy.constants`.

    Args:
        wavelength: Electron wavelength, Å.

    Returns:
        Accelerating voltage, kV.
    """
    momentum = PLANCK_C / wavelength  # pc, keV
    return momentum**2 / (ELECTRON_REST_ENERGY + math.sqrt(ELECTRON_REST_ENERGY**2 + momentum**2))


def excitation_errors(g: np.ndarray, n: np.ndarray, wavelength: float) -> np.ndarray:
    """``S_g = g.n - |g|^2/(2K)``, which is ``(K^2 - |k+g|^2)/(2K)`` exactly.

    CrysAlisPro and PETS2 use the same form.

    The diffracted wave vector is ``k + g`` and ``n`` is antiparallel to the incident ``k``:
    ``|k + g|^2 - |k|^2 = -2 K S_g`` for ``k = -K n``.

    Args:
        g: Cartesian scattering vectors, Å^-1, ``(n, 3)``.
        n: Unit vector antiparallel to the incident wave vector, ``(3,)``, or one per reflection,
            ``(n, 3)``.
        wavelength: Electron wavelength, Å.

    Returns:
        The excitation error of every reflection, ``(n,)``.
    """
    K = 1.0 / wavelength
    return np.einsum("ij,ij->i", g, np.broadcast_to(n, g.shape)) - np.einsum("ij,ij->i", g, g) / (
        2 * K
    )


def observed_amplitudes(
    intensity: torch.Tensor, sigma: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    """Observed amplitudes and their uncertainties, ``F_o`` and ``sigma(F_o)``, as Jana sets them.

    A reflection with ``I < 0.01 sigma(I)``, negative ones included, gets ``F_o = 0`` and
    ``sigma(F_o) = 5 sqrt(sigma(I))``; any other gets ``F_o = sqrt(I)`` and
    ``sigma(F_o) = sigma(I) / (2 F_o)``. The two branches meet at ``I = 0.01 sigma(I)``. The rule is
    the one stated in the SI of Klar *et al.*, *Nat. Chem.* **15**, 848 (2023), p. SI 6.

    Args:
        intensity: Observed intensities ``I``, ``(n,)``.
        sigma: Standard uncertainties of the intensities, ``(n,)``.

    Returns:
        ``(F_o, sigma(F_o))``, each ``(n,)``.
    """
    weak = intensity < 0.01 * sigma
    f_obs = torch.where(weak, 0.0, torch.sqrt(torch.clamp(intensity, min=0)))
    sig_f = torch.where(
        weak,
        5 * torch.sqrt(torch.clamp(sigma, min=0)),
        sigma / (2 * torch.clamp(f_obs, min=1e-12)),
    )
    return f_obs, sig_f


def jana_variance(
    intensity: torch.Tensor, sigma: torch.Tensor, instability: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """``F_o`` and ``sigma(F_o)^2 + (u F_o)^2``, the inverse of Jana's weight of a refinement on F.

    Args:
        intensity: Observed intensities ``I``, ``(n,)``.
        sigma: Standard uncertainties of the intensities, ``(n,)``.
        instability: Jana's instability factor ``u``.

    Returns:
        ``(F_o, variance)`` of every reflection, each ``(n,)``, with ``F_o`` and ``sigma(F_o)`` from
        :func:`observed_amplitudes`.
    """
    f_obs, sig_f = observed_amplitudes(intensity, sigma)
    return f_obs, sig_f**2 + (instability * f_obs) ** 2


def rotate_about(v: np.ndarray, axis: np.ndarray, angles: np.ndarray) -> np.ndarray:
    """Rodrigues rotation of ``v`` about the unit ``axis`` by each angle (radians).

    Args:
        v: Vector(s) to rotate, broadcastable against ``angles``, ``(..., 3)``.
        axis: Unit rotation axis, ``(3,)``.
        angles: Rotation angles, radians, ``(n,)``.

    Returns:
        The rotated vectors, ``(len(angles), 3)``.
    """
    c, s = np.cos(angles)[:, None], np.sin(angles)[:, None]
    return c * v + s * np.cross(axis, v) + (1 - c) * float(axis @ v) * axis


def bloch_amplitudes(
    matrix: torch.Tensor, thickness: torch.Tensor, *, hermitian: bool = True
) -> torch.Tensor:
    """First column of ``exp(2 pi i M t)`` for a batch of structure matrices.

    The structure matrix and its eigendecomposition follow the Bloch-wave (physical-optics)
    formalism of Palatinus, Petříček & Corrêa, Acta Cryst. A71, 235 (2015), eqs. 1-5.

    Args:
        matrix: ``(..., N, N)`` complex structure matrix ``M`` (diagonal ``S_g``, off-diagonal
            ``U_(g-h)/(2K)``), with beam 0 (the transmitted beam) first.
        thickness: Thickness in Å: a scalar, ``(T,)`` samples shared by every matrix, or
            ``(..., T)`` samples of each matrix.
        hermitian: Use ``eigh`` (exact without absorption, cheaper and more stable to
            differentiate than the general eigendecomposition). A matrix with nearly degenerate
            eigenvalues, or whose eigenvectors fail ``|M C - C Lambda| <= sqrt(eps) |M|`` and
            ``|C^dagger C - 1| <= sqrt(eps)``, takes the matrix exponential instead.

    Returns:
        ``(..., N)`` complex amplitudes ``psi_g(t)``, ``(..., T, N)`` for sampled thicknesses.
    """
    t = torch.as_tensor(thickness)
    vector = t.ndim > 0
    t = t.reshape(1) if t.ndim == 0 else t
    if hermitian:
        source = matrix.view_as(matrix)
        try:
            values, vectors = torch.linalg.eigh(source)
        except torch.linalg.LinAlgError:
            # cuSOLVER gives up on the near-degenerate beam sets of a high-symmetry crystal
            # (quartz); the matrix exponential has no such failure mode
            warnings.warn(
                "eigh failed on a batch of Bloch matrices (near-degenerate beams); "
                "that batch takes the matrix exponential",
                RuntimeWarning,
                stacklevel=2,
            )
            return bloch_amplitudes(matrix, thickness, hermitian=False)
        # psi = C exp(2 pi i Lambda t) C^dagger e_0
        phase = 2j * math.pi * t.to(vectors.dtype)[..., None] * values.unsqueeze(-2)
        coefficients = torch.exp(phase) * vectors[..., 0, :].unsqueeze(-2).conj()
        out = torch.einsum("...gj,...tj->...tg", vectors, coefficients)
        # the gradient of eigh divides by the eigenvalue gaps: near-degenerate matrices take the
        # matrix exponential, and eigh passes no gradient to them
        spectrum, basis, target = values.detach(), vectors.detach(), source.detach()
        eps = torch.finfo(spectrum.dtype).eps
        close = spectrum.diff(dim=-1).amin(-1) < EIGH_GAP * eps * spectrum.abs().amax(-1)
        # so do the matrices whose decomposition is wrong: the batched complex eigh of cuSOLVER
        # 11.7.1 returns wrong eigenvectors for part of a batch
        residual = (target @ basis - basis * spectrum.unsqueeze(-2)).abs().amax((-2, -1))
        overlap = basis.mH @ basis
        overlap.diagonal(dim1=-2, dim2=-1).sub_(1)
        wrong = (
            torch.maximum(residual / target.abs().amax((-2, -1)), overlap.abs().amax((-2, -1)))
            > eps**0.5
        )
        if wrong.any():
            warnings.warn(
                "eigh gave a wrong eigendecomposition of Bloch matrices (a defect of "
                "the linear-algebra library); they take the matrix exponential",
                RuntimeWarning,
                stacklevel=2,
            )
        close = close | wrong
        if close.any():
            if not close.ndim:
                return bloch_amplitudes(matrix, thickness, hermitian=False)
            if source.requires_grad:
                source.register_hook(lambda grad: torch.where(close[..., None, None], 0, grad))
            exact = bloch_amplitudes(matrix[close], t[close] if t.ndim > 1 else t, hermitian=False)
            out = out.index_put((close,), exact)
    else:
        out = torch.stack(
            [
                torch.linalg.matrix_exp(2j * math.pi * t[..., k, None, None] * matrix)[..., :, 0]
                for k in range(t.shape[-1])
            ],
            dim=-2,
        )
    return out if vector else out.squeeze(-2)


def r_factors(
    intensity: np.ndarray,
    sigma: np.ndarray,
    calculated: np.ndarray,
    *,
    instability: float = INSTABILITY,
) -> dict[str, float]:
    """R factors exactly as Jana reports them for a dynamical refinement.

    ``R = sum |F_obs - F_calc| / sum F_obs`` with ``F_calc = sqrt(I_calc)`` and ``F_obs`` from
    :func:`observed_amplitudes`, and, for a least squares on ``F`` (Jana's ``fsquare 0``),
    ``wR = sqrt( sum w (F_obs - F_calc)^2 / sum w F_obs^2 )`` with
    ``w = ( sigma(F_obs)^2 + (u F_obs)^2 )^-1`` and instability factor ``u`` -- the weight Jana
    prints in its listing. ``wRI`` is instead the intensity form quoted in the SI of Klar
    *et al.* (2023), ``sqrt( sum (w' |I_o - I_c|)^2 / sum (w' I_o)^2 )``, ``w' = sqrt(w)``; the two
    differ by a factor of about 2.5 in practice. ``obs`` sums run over ``I_obs > 3 sigma(I_obs)``.

    Args:
        intensity: Observed intensities, shape ``(n,)``.
        sigma: Observed sigmas, shape ``(n,)``.
        calculated: Calculated intensities on the observed scale, shape ``(n,)``.
        instability: Jana's instability factor ``u``.

    Returns:
        ``Robs``/``Rall``, ``wRobs``/``wRall``, ``wRIobs``/``wRIall``, ``n_obs``, ``n_all``.
    """
    i_obs = np.asarray(intensity, dtype=float)
    i_calc = np.asarray(calculated, dtype=float)
    sig = np.asarray(sigma, dtype=float)
    f_calc = np.sqrt(np.clip(i_calc, 0.0, None))
    f_obs, variance = (
        x.numpy()
        for x in jana_variance(torch.from_numpy(i_obs), torch.from_numpy(sig), instability)
    )
    # 1/sigma(F): the SI's w; zero for a reflection with no uncertainty and no intensity
    root = np.divide(1.0, np.sqrt(variance), out=np.zeros_like(variance), where=variance > 0)
    weight = root**2  # 1/sigma(F)^2: the weight of a least squares on F
    observed = i_obs > 3 * sig
    out = {}
    for tag, mask in (("obs", observed), ("all", np.ones_like(observed))):
        if not mask.any():
            out[f"R{tag}"] = out[f"wR{tag}"] = out[f"wRI{tag}"] = float("nan")
            continue
        out[f"R{tag}"] = float(np.abs(f_obs[mask] - f_calc[mask]).sum() / np.abs(f_obs[mask]).sum())
        out[f"wR{tag}"] = float(
            np.sqrt(
                (weight[mask] * (f_obs[mask] - f_calc[mask]) ** 2).sum()
                / (weight[mask] * f_obs[mask] ** 2).sum()
            )
        )
        num = ((root[mask] * np.abs(i_obs[mask] - i_calc[mask])) ** 2).sum()
        den = ((root[mask] * i_obs[mask]) ** 2).sum()
        out[f"wRI{tag}"] = float(np.sqrt(num / den))
    out["n_obs"] = int(observed.sum())
    out["n_all"] = int(len(i_obs))
    return out
