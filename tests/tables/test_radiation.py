"""``--radiation`` reaches every spherical-atom, table and dispersion path, not only the ML one."""

from dataclasses import replace

import numpy as np
import pytest
from helpers import DATA, electron_sfac

from formfactory.core.settings import Settings
from formfactory.refine.engine.refinement.parameters import check_dispersion, missing_dispersion
from formfactory.refine.engine.workflow import form_factor_build
from formfactory.refine.options import K, resolve
from formfactory.structure.shelx import parse_shelx, read_shelx
from formfactory.tables.fab import aspherical_term
from formfactory.tables.factory import form_factors
from formfactory.tables.read import table_form_factors, table_labels
from formfactory.tables.tsc import write_tsc

Q = np.random.default_rng(0).uniform(-0.5, 0.5, (6, 3))
HKL = np.array([[1, 0, 0], [0, 1, 1]])


@pytest.fixture
def xray():
    return read_shelx(DATA / "m.ins")


@pytest.fixture
def cards():
    """``m.ins`` with electron ``SFAC`` coefficients, at its X-ray wavelength."""
    return parse_shelx(electron_sfac((DATA / "m.ins").read_text()))


@pytest.fixture
def electron(cards):
    return replace(cards, wavelength=0.0251)


@pytest.mark.parametrize("ff", ["iam", "table"])
def test_the_radiation_setting_decides_the_form_factors_of_a_spherical_run(
    ff, cards, electron, tmp_path
):
    table = tmp_path / "t.tscb"
    write_tsc(table, HKL, np.ones((2, len(cards.atoms))), table_labels(cards), binary=True)
    given = {"ff": ff, "table": str(table)}
    by_setting = form_factors(
        form_factor_build(resolve(K, {**given, "radiation": "electron"})), cards, HKL
    )
    by_wavelength = form_factors(form_factor_build(resolve(K, given)), electron, HKL)
    evaluate = (lambda f: np.asarray(f(Q))) if ff == "iam" else (lambda f: f.by_hkl(HKL))
    np.testing.assert_array_equal(evaluate(by_setting), evaluate(by_wavelength))


@pytest.mark.parametrize(
    ("wavelength", "radiation", "dispersed"),
    [
        ("0.7107", "auto", True),
        ("0.0251", "auto", False),
        ("0.7107", "electron", False),
        ("0.0251", "xray", True),
    ],
)
def test_a_table_takes_its_dispersion_from_the_radiation_setting(
    tmp_path, wavelength, radiation, dispersed
):
    st = parse_shelx((DATA / "m.ins").read_text().replace("0.7107", wavelength, 1))
    write_tsc(tmp_path / "t.tscb", HKL, np.ones((2, len(st.atoms))), table_labels(st), binary=True)
    got = table_form_factors(tmp_path / "t.tscb", st, radiation=radiation).by_hkl(HKL)
    assert bool(np.abs(got.imag).max() > 0) is dispersed


def test_missing_dispersion_follows_the_radiation_setting():
    bare = parse_shelx(
        "\n".join(
            line
            for line in (DATA / "m.ins").read_text().splitlines()
            if not line.startswith("DISP")
        )
    )
    assert missing_dispersion(bare)
    assert missing_dispersion(bare, "electron") == []
    check_dispersion(bare, "electron")


@pytest.mark.full
def test_the_fab_of_an_ml_run_follows_the_radiation_setting(cards, electron, tiny_model):
    from formfactory.model.model import load_density_model

    model = load_density_model(str(tiny_model), "cpu")
    by_setting = aspherical_term(
        cards, HKL, model, settings=Settings.resolve(radiation="electron", device="cpu")
    )
    by_wavelength = aspherical_term(electron, HKL, model, settings=Settings.resolve(device="cpu"))
    np.testing.assert_array_equal(by_setting, by_wavelength)
