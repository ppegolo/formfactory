"""The def2-universal-jfit auxiliary basis: regression data and self-consistency."""

from __future__ import annotations

import subprocess
import sys

import numpy as np
import pytest
from _fourier import fourier
from _golden import check

from formfactory.model.basis import AuxBasis, effective_charge, n_core
from formfactory.model.charge import atom_coulomb_blocks, s_integrals

ELEMENTS = ["H", "C", "N", "O", "S", "Cl", "Fe", "Br", "I"]


def _numbers(symbols):
    from formfactory.structure.constants import ELEMENTS as SYMBOLS

    table = {SYMBOLS[z]: z for z in range(1, 87)}
    return np.array([table[s] for s in symbols])


def _random_positions(n, seed=0):
    rng = np.random.default_rng(seed)
    return rng.normal(scale=1.5, size=(n, 3))


@pytest.mark.full
def test_imports_without_pyscf():
    code = (
        "import sys\n"
        "import formfactory.model.basis, formfactory.model.fourier\n"
        "import formfactory.model.charge, formfactory.model.model\n"
        "assert not any(m.split('.')[0] == 'pyscf' for m in sys.modules)\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fourier_at_q_zero_equals_s_integrals():
    numbers = _numbers(["O", "H", "H"])
    basis = AuxBasis.build(numbers)
    positions = _random_positions(3)
    ft0 = fourier(basis, positions, np.zeros((1, 3)))[0]
    s = s_integrals(basis)
    np.testing.assert_allclose(ft0.real, s, atol=1e-12)
    np.testing.assert_allclose(ft0.imag, 0.0, atol=1e-12)


def test_n_core_and_effective_charge():
    assert n_core(8) == 0
    assert effective_charge(8) == 8
    assert n_core(53) == 28
    assert effective_charge(53) == 25


def test_s_integrals_regression():
    for symbol in ELEMENTS:
        check(f"s_integrals_{symbol}", s_integrals(AuxBasis.build(_numbers([symbol, "H"]))))


def test_atom_coulomb_blocks_regression():
    for symbol in ELEMENTS:
        (block,) = atom_coulomb_blocks(AuxBasis.build(_numbers([symbol])))
        check(f"atom_coulomb_block_{symbol}", block)


def test_a_basis_is_its_atoms_bases_end_to_end():
    numbers = np.array([8, 1, 53, 8, 6])
    basis = AuxBasis.build(numbers)
    solo = [AuxBasis.build(np.array([z])) for z in numbers]
    assert basis.nao == sum(b.nao for b in solo)
    np.testing.assert_array_equal(basis.atom_slices, np.cumsum([0, *(b.nao for b in solo[:-1])]))
    np.testing.assert_array_equal(
        basis.shell_atom, np.repeat(np.arange(len(numbers)), [b.n_shells for b in solo])
    )
    np.testing.assert_array_equal(basis.shell_l, np.concatenate([b.shell_l for b in solo]))
    np.testing.assert_array_equal(
        basis.shell_offset,
        np.concatenate(
            [b.shell_offset + start for b, start in zip(solo, basis.atom_slices, strict=True)]
        ),
    )
    exps = [e for b in solo for e in b.shell_exps]
    coeffs = [c for b in solo for c in b.shell_coeffs]
    assert len(basis.shell_exps) == len(exps) == basis.n_shells
    for got, ref in zip(basis.shell_exps + basis.shell_coeffs, exps + coeffs, strict=True):
        np.testing.assert_array_equal(got, ref)


def test_atoms_of_one_element_share_their_shells_and_kinds():
    basis = AuxBasis.build(np.array([8, 1, 8, 6]))
    assert list(basis.element_numbers) == [1, 6, 8]
    assert list(basis.element_index) == [2, 0, 2, 1]
    assert basis.elements[2] is basis.elements[basis.element_index[2]]
    per_atom = np.cumsum([0, *(basis.elements[k].n_shells for k in basis.element_index)])
    first_o, second_o = (basis.shell_kind[per_atom[a] : per_atom[a + 1]] for a in (0, 2))
    np.testing.assert_array_equal(first_o, second_o)
    assert len(basis.kind_first) == sum(e.n_shells for e in basis.elements)
    np.testing.assert_array_equal(
        basis.shell_kind[basis.kind_first], np.arange(len(basis.kind_first))
    )
