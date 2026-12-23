"""Charge normalisation of the RI coefficients, and the one-centre Coulomb blocks it uses.

The one-centre blocks match the diagonal (same-atom) blocks of PySCF's
``auxmol.intor("int2c2e")``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy import special

from formfactory.model.basis import AuxBasis, ElementBasis, effective_charge, element_basis

#: Absolute floor of the charge-shift warning threshold, electrons.
CHARGE_GUARD_ABSOLUTE = 0.5

#: Size-dependent part of the same threshold, fraction of the electron count.
CHARGE_GUARD_RELATIVE = 3e-3


def s_integrals(basis: AuxBasis) -> np.ndarray:
    """Analytical integral ``∫ χ_i(r) d^3r`` for every auxiliary function.

    Only ``l=0`` shells contribute; entries for ``l>0`` shells are zero.

    Args:
        basis: Auxiliary basis.

    Returns:
        Vector of shape ``(basis.nao,)``.
    """
    return basis.per_atom([_element_s_integrals(int(z)) for z in basis.element_numbers])


@cache
def _element_s_integrals(z: int) -> np.ndarray:
    """``s_integrals`` of one atom of element ``z``."""
    element = element_basis(z)
    s = np.zeros(element.n_fn)
    for ishell in np.flatnonzero(element.shell_l == 0):
        exps, coeffs = element.shell_exps[ishell], element.shell_coeffs[ishell]
        prim = (np.pi / exps) ** 1.5 / np.sqrt(4 * np.pi)
        s[element.shell_offset[ishell]] = np.sum(coeffs * prim)
    return s


def _double_factorial_odd(n: int) -> float:
    """``n!!`` for odd ``n >= -1``, with the convention ``(-1)!! = 1``."""
    return 1.0 if n <= 0 else float(special.factorial2(n))


def _coulomb_prefactor(ell: int) -> float:
    """``C_l`` of the same-centre Coulomb repulsion ``(l,a|l,b) = C_l / (a b (a+b)^(l+1/2))``."""
    return np.pi**1.5 * _double_factorial_odd(2 * ell - 1) / 2 ** (ell + 1)


def _shell_pair_coulomb(
    ell: int, exps_p: np.ndarray, coeffs_p: np.ndarray, exps_q: np.ndarray, coeffs_q: np.ndarray
) -> float:
    """``(P|Q)`` between two contracted shells of the same angular momentum, one ``m``."""
    a, b = exps_p[:, None], exps_q[None, :]
    j = _coulomb_prefactor(ell) / (a * b * (a + b) ** (ell + 0.5))
    return float((coeffs_p[:, None] * coeffs_q[None, :] * j).sum())


def atom_coulomb_blocks(basis: AuxBasis) -> list[np.ndarray]:
    """One-centre Coulomb matrix ``(P|Q)`` of every atom's own functions.

    Equal to the diagonal (same-atom) blocks of PySCF's ``auxmol.intor("int2c2e")``:
    functions of different angular momentum or different ``m`` do not couple.

    Args:
        basis: Auxiliary basis.

    Returns:
        One dense matrix per atom, in atom order, shapes ``(n_fn, n_fn)``; atoms of one element
        share their matrix, which must not be modified.
    """
    by_element = [_element_coulomb_block(int(z)) for z in basis.element_numbers]
    return [by_element[k] for k in basis.element_index]


@cache
def _element_coulomb_block(z: int) -> np.ndarray:
    """:func:`atom_coulomb_blocks` of one atom of element ``z``."""
    return _coulomb_block(element_basis(z))


def _coulomb_block(element: ElementBasis) -> np.ndarray:
    """Compute the one-centre block from the supplied shells."""
    block = np.zeros((element.n_fn, element.n_fn))
    for si in range(element.n_shells):
        li, oi = int(element.shell_l[si]), int(element.shell_offset[si])
        for sj in range(element.n_shells):
            if li != element.shell_l[sj]:
                continue
            oj = int(element.shell_offset[sj])
            j = _shell_pair_coulomb(
                li,
                element.shell_exps[si],
                element.shell_coeffs[si],
                element.shell_exps[sj],
                element.shell_coeffs[sj],
            )
            for m in range(2 * li + 1):
                block[oi + m, oj + m] = j
    return block


def charge_groups(basis: AuxBasis, bare: np.ndarray) -> np.ndarray:
    """Charge-correction group of every auxiliary function: 0 for the system, k for bare O k.

    Args:
        basis: Auxiliary basis.
        bare: Boolean mask of the bare oxygens, shape ``(n_atoms,)``.

    Returns:
        Group index per function, shape ``(basis.nao,)``.
    """
    counts = np.diff(np.append(basis.atom_slices, basis.nao))
    atom_group = np.zeros(len(bare), dtype=int)
    atom_group[bare] = np.arange(1, bare.sum() + 1)
    return np.repeat(atom_group, counts)


def electron_count(numbers: np.ndarray, charge: int) -> int:
    """ECP-aware electron count: sum of effective nuclear charges minus ``charge``.

    Args:
        numbers: Atomic numbers, shape ``(n_atoms,)``.
        charge: Total charge of the system.

    Returns:
        The number of electrons.
    """
    return int(sum(effective_charge(int(z)) for z in numbers) - charge)


def max_shift(n_electrons: float) -> float:
    """The charge-shift warning threshold for a system of this size.

    Args:
        n_electrons: Electron count of the system.

    Returns:
        The threshold, electrons.
    """
    return max(CHARGE_GUARD_ABSOLUTE, CHARGE_GUARD_RELATIVE * n_electrons)


def atom_coulomb_direction(basis: AuxBasis, s_vec: np.ndarray) -> np.ndarray:
    """``J_atom⁻¹ S`` solved one atom's own Coulomb block at a time, O(N).

    Args:
        basis: Auxiliary basis.
        s_vec: The integrals ``∫χ_P`` (``s_integrals``), shape ``(basis.nao,)``.

    Returns:
        The direction, shape ``(basis.nao,)``.
    """
    direction = np.zeros_like(s_vec)
    for k, z in enumerate(basis.element_numbers):
        element = basis.elements[k]
        rows = basis.atom_slices[basis.element_index == k][:, None] + np.arange(element.n_fn)
        solved = np.linalg.solve(_element_coulomb_block(int(z)), s_vec[rows].T)
        direction[rows] = solved.T
    return direction


def normalize_charge(basis: AuxBasis, coeffs: np.ndarray, shift: float) -> np.ndarray:
    """Shift coefficients by ``shift`` electrons, in the atom-Coulomb minimum-norm direction.

    The direction is ``δc ∝ J_atom⁻¹ S``: one atom's own Coulomb block at a time, O(N), unlike
    the dense Coulomb metric.

    Args:
        basis: Auxiliary basis.
        coeffs: RI coefficients, shape ``(basis.nao,)``. Not modified.
        shift: Electrons to add to the density's integral.

    Returns:
        Corrected coefficients, shape ``(basis.nao,)``.
    """
    s_vec = s_integrals(basis)
    direction = atom_coulomb_direction(basis, s_vec)
    return coeffs + (shift / (s_vec @ direction)) * direction
