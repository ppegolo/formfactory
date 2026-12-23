"""The data sets shipped with the package for the examples."""

import pytest

from formfactory.core.errors import InputError
from formfactory.structure.example_data import example_data
from formfactory.structure.experiment import load


def test_the_alanine_data_set_loads_as_its_model_and_reflections():
    folder = example_data("alanine")
    assert sorted(path.name for path in folder.iterdir()) == ["ALA.hkl", "ALA.res", "README.md"]
    experiment = load(folder / "ALA.res", folder / "ALA.hkl")
    labels = "O1 O2 N1 H1 H2 H3 C1 H4 C2 H5 H6 H7 C3".split()
    assert [atom.label for atom in experiment.structure.atoms] == labels
    assert len(experiment.require_data().hkl) == 2404


def test_an_unknown_data_set_is_an_input_error_listing_the_known_ones():
    with pytest.raises(
        InputError, match="^no example data set 'glycine': the data sets are alanine$"
    ):
        example_data("glycine")
