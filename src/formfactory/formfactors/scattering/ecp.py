"""The spherical free atom and the ECP core of the heavy elements.

Each element from rubidium on is predicted with an effective core potential, so its ML density
lacks the core electrons. ``ecp_core_form_factors`` is what to add back. For X-rays it is the
tabulated all-electron atom minus the valence-only free atom of the Hirshfeld promolecule
(``spherical_atom_form_factor``). For electrons it is the core orbitals of the all-electron
scalar-relativistic atom (``core_density``), which hold exactly the core electrons, so that the
Mott–Bethe term of the core stays finite at low angle.
"""

from __future__ import annotations

from collections.abc import Callable
from functools import cache

import numpy as np
from scipy.interpolate import CubicSpline

from formfactory.formfactors.partition.atoms import core_density, free_atom_density
from formfactory.formfactors.scattering.iam import it92_form_factor
from formfactory.model.basis import n_core
from formfactory.structure.constants import BOHR

#: Node spacing (Å⁻¹) of :func:`spherical_atom_spline`.
_SPLINE_STEP = 1.0 / 256.0


def spherical_atom_form_factor(z: int, q_norm: np.ndarray) -> np.ndarray:
    """Form factor of the spherical free atom, ``f(q) = 4π ∫ ρ(r) r² sin(qr)/(qr) dr``.

    The atom is the spherically averaged Hartree-Fock atom behind the Hirshfeld promolecule, so
    the independent-atom model built from it is the Fourier transform of that promolecule, which
    is what a deformation density must be measured against. It is **not** the independent-atom
    model a refinement uses: against ``it92_form_factor`` this atom is up to 4 per cent lower
    for light elements at intermediate angle, and for hydrogen 20-30 per cent lower, since the
    tabulated hydrogen is the contracted bonded atom rather than a free one.

    Args:
        z: Atomic number.
        q_norm: ``|q|`` in Å⁻¹ (with the ``2π``), any shape.

    Returns:
        The form factor in electrons, in ``q_norm``'s shape.
    """
    r = np.geomspace(1e-4, 20.0, 4000)  # Bohr
    rho = free_atom_density(z, r)
    q_bohr = np.asarray(q_norm, dtype=float).reshape(-1) * BOHR
    qr = np.outer(q_bohr, r)
    kernel = np.ones_like(qr)
    nonzero = qr > 1e-12
    kernel[nonzero] = np.sin(qr[nonzero]) / qr[nonzero]
    f = 4.0 * np.pi * np.trapezoid(kernel * (rho * r**2)[None, :], r, axis=1)
    return np.asarray(np.reshape(f, np.shape(q_norm)))


def _core_shells_form_factor(z: int, q_norm: np.ndarray) -> np.ndarray:
    """Form factor of ``core_density``, integrated in ``ln r``, where its shells are smooth."""
    r = np.geomspace(1e-6, 20.0, 4000)  # Bohr
    rho = core_density(z, r)
    qr = np.outer(np.asarray(q_norm, dtype=float).reshape(-1) * BOHR, r)
    f = 4.0 * np.pi * np.trapezoid(np.sinc(qr / np.pi) * (rho * r**3)[None, :], np.log(r), axis=1)
    return np.reshape(f, np.shape(q_norm))


@cache
def _spline(
    form_factor: Callable[[int, np.ndarray], np.ndarray],
    z: int,
    q_top: float,
) -> CubicSpline:
    """``form_factor`` of ``z``, splined on a uniform ``|q|`` grid to ``q_top``."""
    nodes = np.linspace(0.0, q_top, int(round(q_top / _SPLINE_STEP)) + 1)
    return CubicSpline(nodes, np.real(form_factor(z, nodes)))


def _q_top(q_max: float) -> float:
    """``q_max`` rounded up to a multiple of 2 Å⁻¹, at least 2 Å⁻¹."""
    return 2.0 * max(1.0, np.ceil(q_max / 2.0))


def spherical_atom_spline(z: int, q_max: float) -> CubicSpline:
    """Cubic spline of ``spherical_atom_form_factor``, for repeated evaluation.

    The exact form factor costs about a millisecond per ``|q|``; the spline is built once per
    element and agrees with it to about 1e-12 electrons.

    Args:
        z: Atomic number.
        q_max: Highest ``|q|`` (Å⁻¹) the spline will be evaluated at.

    Returns:
        The spline of the real form factor, defined from ``|q| = 0`` to ``q_max`` rounded up to
        a multiple of 2 Å⁻¹.
    """
    return _spline(spherical_atom_form_factor, int(z), _q_top(q_max))


def core_form_factor(z: int, q_norm: np.ndarray, radiation: str = "xray") -> np.ndarray:
    """Electron-density form factor of the ECP core of one element.

    What a valence-only density is missing, as the core is compact and spherical. For X-rays,
    the tabulated all-electron atom minus our valence-only free atom. For electrons, the form
    factor of ``core_density``, which is exactly ``n_core`` at ``q = 0``, so that the Mott–Bethe
    term ``(n_core - f) / s²`` of the core is finite there.

    Args:
        z: Atomic number.
        q_norm: ``|q|`` in Å⁻¹, any shape.
        radiation: ``"xray"`` (default) or ``"electron"``, the radiation the core is for.

    Returns:
        The core form factor in electrons, in ``q_norm``'s shape; zero for an all-electron atom.
    """
    q_norm = np.asarray(q_norm, dtype=float)
    if n_core(z) == 0:
        return np.zeros_like(q_norm)
    q_top = _q_top(float(q_norm.max(initial=0.0)))
    if radiation == "electron":
        return _spline(_core_shells_form_factor, z, q_top)(q_norm)
    return it92_form_factor(z, q_norm) - _spline(spherical_atom_form_factor, z, q_top)(q_norm)


def ecp_core_form_factors(
    numbers: np.ndarray,
    q: np.ndarray,
    radiation: str = "xray",
) -> np.ndarray:
    """Electron-density form factor of the ECP core each atom's valence-only density lacks.

    Zero below rubidium. For iodine it is 28 electrons at ``q = 0``.

    Args:
        numbers: Atomic number of each atom, shape ``(n_atoms,)``.
        q: Scattering vectors in Å⁻¹, shape ``(n, 3)``.
        radiation: ``"xray"`` (default) or ``"electron"``, as for :func:`core_form_factor`.

    Returns:
        Real form factors in electrons, shape ``(n, n_atoms)``; zero columns for atoms without
        an ECP core.
    """
    q_norm = np.linalg.norm(q, axis=1)
    out = np.zeros((len(q), len(numbers)))
    for z in np.unique(numbers):
        if n_core(int(z)) == 0:
            continue
        out[:, numbers == z] = core_form_factor(int(z), q_norm, radiation)[:, None]
    return out
