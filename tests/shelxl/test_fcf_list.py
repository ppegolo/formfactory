"""The reflection list of a SHELXL ``.fcf``."""

import numpy as np
import pytest

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.shelxl.program import read_fcf_list

HEADER = """data_t
loop_
 _refln_index_h
 _refln_index_k
 _refln_index_l
 _refln_F_squared_calc
 _refln_F_squared_meas
 _refln_F_squared_sigma
 _refln_observed_status
"""


def test_rows_with_touching_index_columns_are_read(tmp_path):
    fcf = tmp_path / "t.fcf"
    fcf.write_text(
        HEADER + "  -3  -4  -5         35.19         34.23         1.71 o\n"
        "   1-105   3          1.79         34.23         1.71 o\n"
        " -12-100-101          2.50          3.00         0.40 o\n"
    )
    np.testing.assert_array_equal(
        read_fcf_list(fcf),
        [
            [-3, -4, -5, 35.19, 34.23, 1.71],
            [1, -105, 3, 1.79, 34.23, 1.71],
            [-12, -100, -101, 2.50, 3.00, 0.40],
        ],
    )


def test_a_row_that_cannot_be_read_is_an_error(tmp_path):
    fcf = tmp_path / "t.fcf"
    fcf.write_text(HEADER + "   1   2   3          1.79         34.23 o\n")
    with pytest.raises(FormfactoryError, match="cannot read the reflection row"):
        read_fcf_list(fcf)


def test_a_list_3_file_is_refused(tmp_path):
    fcf = tmp_path / "t.fcf"
    fcf.write_text(
        "data_t\n_shelx_refln_list_code          3\nloop_\n _refln_index_h\n"
        " _refln_index_k\n _refln_index_l\n _refln_F_meas\n _refln_F_sigma\n"
        " _refln_A_calc\n _refln_B_calc\n"
        "   2   0   0     27.6627      0.5410    -27.3232      0.0000\n"
    )
    with pytest.raises(
        InputError,
        match=r"^t\.fcf holds a LIST 3 reflection list; only LIST 4 "
        r"is read$",
    ):
        read_fcf_list(fcf)


def test_a_list_4_file_with_its_list_code_is_read(tmp_path):
    fcf = tmp_path / "t.fcf"
    fcf.write_text(
        HEADER.replace("data_t\n", "data_t\n_shelx_refln_list_code          4\n")
        + "   1   2   3          1.79         34.23         1.71 o\n"
    )
    np.testing.assert_array_equal(read_fcf_list(fcf), [[1, 2, 3, 1.79, 34.23, 1.71]])
