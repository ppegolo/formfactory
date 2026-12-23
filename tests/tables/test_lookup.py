"""Lookup by Miller index: ``IndexRows`` and ``IndexedTable``."""

import re

import numpy as np
import pytest

from formfactory.core.errors import InputError
from formfactory.structure.cell import Cell
from formfactory.tables.lookup import IndexedTable, IndexRows, RecordRows

CELL = Cell(np.diag([5.0, 4.0, 10.0]))


def test_the_rows_of_an_index_list_are_found_with_minus_one_for_the_absent():
    hkl = np.array([[1, 0, 0], [0, 2, -3], [5, 5, 5], [0, 2, -3]])
    rows = IndexRows(hkl)
    wanted = np.array([[0, 2, -3], [9, 9, 9], [1, 0, 0], [-1, 0, 0]])
    assert rows(wanted).tolist() == [3, -1, 0, -1]


def test_a_table_completes_a_missing_index_from_its_friedel_pair_before_the_dispersion():
    hkl = np.array([[1, 2, 3], [0, 0, 1]])
    values = np.array([[1 + 2j, 3j], [4 + 0j, 5 + 1j]])
    table = IndexedTable(hkl, values, cell=CELL, disp=np.array([0.5j, 0.0]))
    found = table.by_hkl(np.array([[1, 2, 3], [-1, -2, -3]]))
    np.testing.assert_array_equal(found, [[1 + 2.5j, 3j], [1 - 1.5j, -3j]])


def test_f000_is_taken_from_the_spherical_atoms_where_the_table_lacks_it():
    table = IndexedTable(
        np.array([[1, 0, 0]]),
        np.ones((1, 2), complex),
        cell=CELL,
        zero=lambda q: np.where(np.any(q, axis=1)[:, None], 0.0, [[6.0, 8.0]]),
    )
    found = table.by_hkl(np.array([[0, 0, 0], [1, 0, 0]]))
    np.testing.assert_array_equal(found, [[6, 8], [1, 1]])
    with pytest.raises(InputError, match="1 reflection images missing"):
        IndexedTable(np.array([[1, 0, 0]]), np.ones((1, 2), complex), cell=CELL).by_hkl(
            np.array([[0, 0, 0]])
        )


@pytest.mark.parametrize(
    ("friedel", "missing"),
    [
        (
            True,
            "2 reflection images missing from the table and from their Friedel mates, at |g| 0.400",
        ),
        (False, "3 reflection images missing from the table, at |g| 0.250"),
    ],
)
def test_a_missing_index_is_refused_with_the_range_the_table_lacks_and_the_one_it_needs(
    friedel, missing
):
    table = IndexedTable(
        np.array([[1, 0, 0], [0, 1, 0]]),
        np.ones((2, 2), complex),
        cell=CELL,
        friedel=friedel,
        source="t.tsc",
    )
    low = {True: "0.200", False: "0.125"}[friedel]
    message = (
        f"t.tsc: {missing} to 0.600 1/Å (sin(theta)/lambda {low} to 0.300); this run "
        "needs every index up to |g| 0.600 1/Å (sin(theta)/lambda 0.300)"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        table.by_hkl(np.array([[1, 0, 0], [2, 0, 0], [0, -1, 0], [3, 0, 0]]))


def test_a_table_remembers_the_last_16_index_lists():
    table = IndexedTable(np.array([[1, 0, 0]]), np.ones((1, 2), complex), cell=CELL)
    lists = [np.array([[1, 0, 0]] * n) for n in range(1, 19)]
    for h in lists:
        table.by_hkl(h)
    assert list(table._cache) == [h.tobytes() for h in lists[2:]]


def test_records_are_read_without_os_pread(tmp_path, monkeypatch):
    record = np.dtype([("v", "<f8", (2,))])
    data = np.zeros(1000, record)
    data["v"] = np.arange(2000).reshape(1000, 2)
    path = tmp_path / "records.bin"
    path.write_bytes(b"header" + data.tobytes())
    monkeypatch.delattr("os.pread", raising=False)
    rows = RecordRows(path, 6, record, "v", len(data))
    wanted = np.array([0, 3, 4, 700, 999])
    np.testing.assert_array_equal(rows[wanted], data["v"][wanted])
