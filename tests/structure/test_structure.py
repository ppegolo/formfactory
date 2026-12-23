"""The structure: array views, riding displacement parameters and changed copies."""

import numpy as np
import pytest

from formfactory.core.errors import InputError
from formfactory.refine.dynamical.model import with_coordinates
from formfactory.structure.shelx import parse_shelx

TEXT = """TITL t
CELL 0.71073 10 11 12 90 100 90
LATT -1
SYMM -X,0.5+Y,-Z
SFAC C H O
FVAR 1.0 0.6
O1 3 0.1000 0.2000 0.3000 11.00000 0.0200 0.0300 =
  0.0250 0.0010 0.0020 0.0030
H1 2 0.1500 0.2500 0.3500 11.00000 -1.20000
C1 1 0.4000 0.1000 0.6000 11.00000 0.02000
H2 2 0.4500 0.1500 0.6500 11.00000 -1.50000
PART 1
C2 1 0.6000 0.1000 0.2000 21.00000 0.03000
PART -2
C3 1 0.6100 0.1100 0.2100 -21.00000 0.04000
PART 0
HKLF 4
END
"""


@pytest.fixture
def structure():
    return parse_shelx(TEXT)


def test_the_array_views_match_the_atoms(structure):
    np.testing.assert_array_equal(structure.frac, [a.frac for a in structure.atoms])
    assert structure.numbers.tolist() == [8, 1, 6, 1, 6, 6]
    assert [a.atomic_number for a in structure.atoms] == structure.numbers.tolist()
    assert structure.parts.tolist() == [0, 0, 0, 0, 1, 2]


def test_the_arrays_of_an_atom_cannot_be_written(structure):
    atom = structure.atoms[0]
    for array in (atom.frac, atom.aniso):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0.9
    np.testing.assert_array_equal(structure.frac[0], [0.1, 0.2, 0.3])


def test_a_riding_u_iso_follows_the_preceding_atom_that_does_not_ride(structure):
    assert [a.ride_u for a in structure.atoms] == [False, True, False, True, False, False]
    assert structure.ride_parent.tolist() == [-1, 0, -1, 2, -1, -1]
    orphan = parse_shelx(
        TEXT.replace(
            "O1 3 0.1000 0.2000 0.3000 11.00000 0.0200 0.0300 =\n  0.0250 0.0010 0.0020 0.0030\n",
            "",
        )
    )
    assert orphan.ride_parent.tolist() == [-1, -1, 1, -1, -1]
    from formfactory.refine.parameters import Constraints

    with pytest.raises(InputError, match="^H1: riding U_iso without a preceding parent$"):
        Constraints.of(orphan, riding="translate")


def test_with_coordinates_returns_a_changed_copy(structure):
    frac = structure.frac + 0.01
    aniso = np.full((len(structure.atoms), 3, 3), 0.05)
    uiso = np.full(len(structure.atoms), 0.07)
    moved = with_coordinates(structure, frac, aniso, uiso)
    np.testing.assert_allclose(moved.frac, frac)
    assert moved.atoms[0].aniso is not None and (moved.atoms[0].aniso == 0.05).all()
    assert moved.atoms[0].uiso is None
    assert [a.uiso for a in moved.atoms[1:]] == [-1.2, 0.07, -1.5, 0.07, 0.07]  # riding codes kept
    assert moved.undecoded is structure.undecoded and moved.cell is structure.cell
    assert moved.atoms[2].label == "C1" and moved.atoms[2].atomic_number == 6


def test_an_explicit_zero_u_iso_stays_zero_and_a_missing_one_is_the_shelxl_default():
    from formfactory.structure.values import model_values

    text = (
        "TITL t\nCELL 0.71073 10 10 10 90 90 90\nZERR 1 0 0 0 0 0 0\nLATT -1\n"
        "SFAC C\nUNIT 1\nFVAR 1\nC1 1 0.1 0.1 0.1 11.0 0.0\nC2 1 0.5 0.5 0.5 11.0\n"
        "HKLF 4\nEND\n"
    )
    u6 = model_values(parse_shelx(text)).u
    assert u6[:, 0].tolist() == [0.0, 0.05]
