"""The refusals of the prediction settings, which ``formfactory tsc`` applies."""

import pytest
from _pairs import model_text

from formfactory.core.errors import InputError
from formfactory.core.settings import FRAGMENT_CELL, MOLECULE_PART, Settings
from formfactory.formfactors.scattering.domain import check_prediction
from formfactory.structure.shelx import parse_shelx

#: The settings of each feature that settings alone give.
GIVEN = {"fragment": {"fragment": ["C7:0:1"]}, "molecule": {"unit": "molecule"}}

#: The refusals: features, error and message.
RULES = [
    (("fragment", "molecule"), InputError, FRAGMENT_CELL),
    (("molecule", "disorder"), InputError, MOLECULE_PART),
]


@pytest.mark.parametrize(
    ("features", "error", "message"), RULES, ids=["+".join(r[0]) for r in RULES]
)
def test_each_refusal_of_the_prediction_is_raised_with_its_message(features, error, message):
    text, _ = model_text(frozenset(features))
    given = {}
    for name in sorted(features):
        given |= GIVEN.get(name, {})
    with pytest.raises(error) as raised:
        check_prediction(Settings.resolve(**given), parse_shelx(text))
    assert type(raised.value) is error
    assert str(raised.value) == message


def test_the_features_the_refusals_of_the_prediction_do_not_name_are_accepted():
    model = parse_shelx(model_text(frozenset({"twin", "disorder"}))[0])
    check_prediction(Settings.resolve(), model)
    with pytest.raises(InputError, match="^fragment needs unit=cell$"):
        check_prediction(Settings.resolve(fragment=["C7:0:1"], unit="molecule"), model)
