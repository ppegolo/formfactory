"""The reflection loop of a CIF, in the small-molecule and the mmCIF dialect."""

from __future__ import annotations

import re

import gemmi
import numpy as np
import pytest

from formfactory.core.errors import InputError
from formfactory.structure.cif import refln_reflections

SMALL_MOLECULE = """data_x
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_squared_meas
_refln_F_squared_sigma
1 0 0 10.0 1.0
0 1 0 ? 1.0
0 0 1 30.0 3.0
"""
AMPLITUDES = """data_x
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_meas
_refln_F_sigma
1 0 0 -3.0 0.5
0 1 0 4.0 0.25
0 0 1 0.0 0.5
"""
MMCIF = """data_x
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.intensity_meas
_refln.intensity_sigma
1 0 0 10.0 1.0
0 0 1 30.0 3.0
"""


def _small_molecule(text):
    return gemmi.hkl_cif_as_refln_block(gemmi.cif.read_string(text).sole_block())


def test_intensities_drop_the_reflections_without_a_value():
    data = refln_reflections(_small_molecule(SMALL_MOLECULE))
    np.testing.assert_array_equal(data.hkl, [[1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(data.fo2, [10.0, 30.0])
    np.testing.assert_array_equal(data.sigma, [1.0, 3.0])


def test_amplitudes_become_squared_amplitudes_with_propagated_uncertainties():
    data = refln_reflections(_small_molecule(AMPLITUDES))
    np.testing.assert_array_equal(data.fo2, [9.0, 16.0, 0.0])
    np.testing.assert_allclose(
        data.sigma, np.sqrt([9.0 + 2 * 0.5**4, 4.0 + 2 * 0.25**4, 2 * 0.5**4])
    )
    assert (data.sigma > 0).all()


def test_the_mmcif_dialect_reads_the_same_loop():
    doc = gemmi.cif.read_string(MMCIF)
    data = refln_reflections(gemmi.as_refln_blocks(doc)[0])
    np.testing.assert_array_equal(data.hkl, [[1, 0, 0], [0, 0, 1]])
    np.testing.assert_array_equal(data.fo2, [10.0, 30.0])


def test_a_column_without_uncertainties_is_refused_unless_estimated():
    text = SMALL_MOLECULE.replace("_refln_F_squared_sigma\n", "_refln_F_squared_calc\n")
    labels = _small_molecule(text).column_labels()
    with pytest.raises(
        InputError, match=f"^{re.escape(f'no uncertainties of the intensities: {labels}')}$"
    ):
        refln_reflections(_small_molecule(text))
    data = refln_reflections(_small_molecule(text), estimate_sigma=True)
    np.testing.assert_allclose(data.sigma, 0.05 * data.fo2)


def test_a_block_without_a_reflection_loop_is_refused():
    with pytest.raises(InputError, match="^no reflection loop$"):
        refln_reflections(_small_molecule("data_x\n_cell_length_a 5.0\n"))


def test_friedel_amplitudes_are_averaged_as_squared_amplitudes():
    text = """data_x
loop_
_refln.index_h
_refln.index_k
_refln.index_l
_refln.pdbx_F_plus
_refln.pdbx_F_plus_sigma
_refln.pdbx_F_minus
_refln.pdbx_F_minus_sigma
1 0 0 3.0 0.5 5.0 0.5
0 0 1 ? ? 4.0 1.0
"""
    data = refln_reflections(gemmi.as_refln_blocks(gemmi.cif.read_string(text))[0])
    np.testing.assert_array_equal(data.hkl, [[1, 0, 0], [0, 0, -1]])
    np.testing.assert_allclose(data.fo2, [17.0, 16.0])
    np.testing.assert_allclose(
        data.sigma,
        [0.5 * np.hypot(np.sqrt(9 + 2 * 0.5**4), np.sqrt(25 + 2 * 0.5**4)), np.sqrt(64 + 2)],
    )


def test_status_columns_are_read_without_regard_to_the_case_of_the_tags():
    from formfactory.structure.cif import excluded_rows

    loop = """data_x
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_squared_meas
_refln_F_squared_sigma
_refln_include_status
1 0 0 123 10 o
0 0 1 124 10 <
0 1 0 125 10 x
"""
    for text in (loop, re.sub(r"(?m)^_\S+", lambda m: m.group().upper(), loop)):
        block = _small_molecule(text)
        assert excluded_rows(block).tolist() == [False, False, True]
        assert refln_reflections(block).fo2.tolist() == [123, 124]
