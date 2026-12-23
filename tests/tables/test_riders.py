"""The riding groups on which Olex2 pairs hydrogens with each other's table columns.

The inputs in ``data/riders`` are SHELXL files of small structures (``ALA.ins`` and the like),
the same with the hydrogen lines of each group reversed, with ``AFIX 33``, with free hydrogens,
and two files as Olex2 saved them after one cycle. The expected groups are those Olex2
(2026.09.02) was seen to rebuild in the opposite sense: after one cycle, the file it saves holds
the second and third hydrogen of such a group at each other's positions.
"""

from pathlib import Path

import pytest

from formfactory.structure.shelx import read_shelx
from formfactory.tables.riders import exchange_risk, olex2_order

RIDERS = Path(__file__).parent.parent / "data" / "riders"

# per input, the hydrogens of the AFIX 137 and AFIX 23 groups Olex2 exchanged: 9 of the 10 groups
EXCHANGED = {
    "ALA": ["H1 H2 H3", "H5 H6 H7"],
    "DLASP": ["H1 H2 H3"],
    "GLY": ["H1 H2 H3", "H4 H5"],
    "MORPHINE": ["H15A H15B", "H16A H16B", "H17A H17B H17C"],
}


def _hydrogens(path):
    return [group.split(": ")[1] for group in exchange_risk(read_shelx(path))]


@pytest.mark.parametrize("name", EXCHANGED)
def test_the_groups_olex2_exchanged_are_flagged_and_no_others(name):
    assert _hydrogens(RIDERS / f"{name}.ins") == EXCHANGED[name]


def test_a_group_is_named_by_its_code_pivot_and_hydrogens():
    assert exchange_risk(read_shelx(RIDERS / "GLY.ins")) == [
        "AFIX 137 on N: H1 H2 H3",
        "AFIX 23 on C2: H4 H5",
    ]


def test_reversing_the_hydrogens_of_a_group_unflags_it():
    assert _hydrogens(RIDERS / "ALA_reversed.ins") == []


def test_every_afix_33_group_is_flagged():
    assert _hydrogens(RIDERS / "ALA_afix33.ins") == ["H1 H2 H3", "H5 H6 H7"]


@pytest.mark.parametrize("name", ["DLASP_free.ins", "ALA_olex2.res", "GLY_olex2.res"])
def test_free_hydrogens_and_files_olex2_saved_are_not_flagged(name):
    assert _hydrogens(RIDERS / name) == []


def _labels(path):
    return [atom.label for atom in read_shelx(path).atoms]


def test_olex2_order_exchanges_the_labels_of_the_groups_olex2_exchanged():
    labels = _labels(RIDERS / "GLY.ins")
    order = [labels[k] for k in olex2_order(read_shelx(RIDERS / "GLY.ins"))]
    expected = list(labels)
    for first, second in [("H2", "H3"), ("H4", "H5")]:
        i, j = expected.index(first), expected.index(second)
        expected[i], expected[j] = expected[j], expected[i]
    assert order == expected != labels


@pytest.mark.parametrize(
    "name",
    ["ALA_afix33.ins", "ALA_reversed.ins", "DLASP_free.ins", "ALA_olex2.res", "GLY_olex2.res"],
)
def test_olex2_order_keeps_the_other_files_in_their_order(name):
    structure = read_shelx(RIDERS / name)
    assert olex2_order(structure) == list(range(len(structure.atoms)))
