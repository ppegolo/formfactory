"""Complex and real spherical harmonics on a torch device."""

from __future__ import annotations

import math

import numpy as np
import torch


def harmonics(lmax: int, directions: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Complex spherical harmonics ``Y_lm`` of ``directions``, shape ``(N, (lmax+1)^2)``.

    Columns run ``l = 0..lmax``, ``m = -l..l``; a zero vector counts as the z axis. Same
    convention as ``scipy.special.sph_harm_y`` (Condon-Shortley phase), built by the normalised
    associated-Legendre recurrence.

    Args:
        lmax: Highest angular momentum.
        directions: Vectors, shape ``(N, 3)``; only their directions matter. A tensor stays on
            its device; floating point is kept, anything else becomes float64.

    Returns:
        ``Y_lm`` of every direction, complex with the precision of ``directions``, on its device.
    """
    d = torch.as_tensor(directions)
    if not d.is_floating_point():
        d = d.to(torch.float64)
    one = torch.ones_like(d[:, 0])
    norm = torch.linalg.norm(d, dim=1)
    safe = torch.where(norm > 0, norm, one)
    x = torch.where(norm > 0, d[:, 2] / safe, one)
    rho_xy = torch.hypot(d[:, 0], d[:, 1])
    sin_theta = rho_xy / safe
    planar = rho_xy > 0
    azimuth = torch.complex(d[:, 0], d[:, 1]) / torch.where(planar, rho_xy, one)
    phase = torch.where(planar, azimuth, torch.ones_like(azimuth))
    out = torch.empty((len(d), (lmax + 1) ** 2), dtype=phase.dtype, device=d.device)
    p_mm = torch.full_like(one, 0.5 / math.sqrt(math.pi))
    e_m = torch.ones_like(phase)
    for m in range(lmax + 1):
        if m > 0:
            p_mm = -math.sqrt((2 * m + 1) / (2 * m)) * sin_theta * p_mm
            e_m = e_m * phase
        p_prev, p = torch.zeros_like(p_mm), p_mm
        for ell in range(m, lmax + 1):
            if ell == m + 1:
                p_prev, p = p, math.sqrt(2 * m + 3) * x * p
            elif ell > m + 1:
                a = math.sqrt((4 * ell**2 - 1) / (ell**2 - m**2))
                b = math.sqrt(((ell - 1) ** 2 - m**2) / (4 * (ell - 1) ** 2 - 1))
                p_prev, p = p, a * (x * p - b * p_prev)
            y = p * e_m
            out[:, ell * ell + ell + m] = y
            if m > 0:
                out[:, ell * ell + ell - m] = (-1) ** m * torch.conj(y)
    return out


def real_harmonics(lmax: int, directions: torch.Tensor | np.ndarray) -> torch.Tensor:
    """Real spherical harmonics of ``directions``, shape ``(N, (lmax+1)^2)``.

    Built from :func:`harmonics`, in its column order: ``sqrt(2) Re Y_lm`` for ``m > 0``,
    ``sqrt(2) Im Y_lm`` for ``m < 0`` and ``Y_l0``. They span the same space as ``Y_lm`` for each
    ``l`` and are orthonormal, so ``sum_m Y*_lm(a) Y_lm(b)`` equals the same sum over them.

    Args:
        lmax: Highest angular momentum.
        directions: Vectors, shape ``(N, 3)``; only their directions matter. A tensor stays on
            its device; floating point is kept, anything else becomes float64.

    Returns:
        The real harmonics of every direction, with the precision of ``directions``, on its
        device.
    """
    y = harmonics(lmax, directions)
    m = torch.as_tensor(
        np.concatenate([np.arange(-ell, ell + 1) for ell in range(lmax + 1)]), device=y.device
    )
    return torch.where(
        m > 0, math.sqrt(2) * y.real, torch.where(m < 0, math.sqrt(2) * y.imag, y.real)
    )
