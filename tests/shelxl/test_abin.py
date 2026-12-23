"""The refusals of ``formfactory fab``, and the settings check of each entry point that starts
work from settings."""

import pytest
from _pairs import model_text
from helpers import DATA

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.core.settings import FRAGMENT_CELL, MOLECULE_PART, Settings
from formfactory.shelxl.abin import check_fab
from formfactory.shelxl.instructions import EXTI_SWAT
from formfactory.structure.shelx import parse_shelx, read_hkl

#: The settings of each feature that settings alone give.
GIVEN = {"fragment": {"fragment": ["C7:0:1"]}, "molecule": {"unit": "molecule"}}

#: The refusals: features, error and message.
RULES = [
    (("fragment", "molecule"), InputError, FRAGMENT_CELL),
    (("molecule", "disorder"), InputError, MOLECULE_PART),
    (("swat", "extinction"), UnsupportedModel, EXTI_SWAT),
]


@pytest.mark.parametrize(
    ("features", "error", "message"), RULES, ids=["+".join(r[0]) for r in RULES]
)
def test_each_refusal_of_fab_is_raised_with_its_message(features, error, message):
    text, _ = model_text(frozenset(features))
    given = {}
    for name in sorted(features):
        given |= GIVEN.get(name, {})
    with pytest.raises(error) as raised:
        check_fab(Settings.resolve(**given), parse_shelx(text))
    assert type(raised.value) is error
    assert str(raised.value) == message


def _entry_points(tmp_path, model):
    """The public entry points that start work from settings, but ``aspherical_term``."""
    from formfactory.shelxl.abin import make_fab
    from formfactory.tables.tsc import write_ml_tsc

    ins = tmp_path / "m.ins"
    ins.write_text((DATA / "m.ins").read_text())
    (tmp_path / "m.hkl").write_text((DATA / "m08.hkl").read_text())
    structure = parse_shelx(ins.read_text())
    hkl = read_hkl(DATA / "m08.hkl").hkl
    return {
        "make_fab": lambda settings: make_fab(ins, settings, model=model),
        "write_ml_tsc": lambda settings: write_ml_tsc(
            tmp_path / "m.tsc", structure, hkl, model, settings=settings
        ),
    }


def test_an_entry_point_checks_the_settings_it_is_given(tmp_path, tiny_model):
    from formfactory.model.model import load_density_model

    model = load_density_model(str(tiny_model), "cpu")
    settings = Settings.resolve(device="cpu", unit="molecule", fragment=["C7:0:1"])
    for call in _entry_points(tmp_path, model).values():
        with pytest.raises(InputError, match=f"^{FRAGMENT_CELL}$"):
            call(settings)


def test_the_features_the_refusals_of_fab_do_not_name_are_accepted():
    model = parse_shelx(model_text(frozenset({"twin", "disorder"}))[0])
    check_fab(Settings.resolve(), model)
    with pytest.raises(InputError, match="^fragment needs unit=cell$"):
        check_fab(Settings.resolve(fragment=["C7:0:1"], unit="molecule"), model)
