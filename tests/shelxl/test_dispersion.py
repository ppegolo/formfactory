"""f' and f'' at wavelengths SHELXL has no values for."""

import re
import shutil

import pytest
from _workspace import shelxl_gated
from helpers import DATA

from formfactory.shelxl.dispersion import (
    SHELXL_DISP_WINDOWS,
    computed_disp_cards,
    shelxl_disp,
    with_computed_disp,
)


def _model(wavelength, disp=True):
    text = (DATA / "m.ins").read_text().replace("0.7107", f"{wavelength}", 1)
    if not disp:
        text = "\n".join(line for line in text.splitlines() if not line.startswith("DISP"))
    text = text.replace("SFAC  O  N  C  H", "SFAC  O  N  C  H  S")
    text = re.sub(r"(UNIT[^\n]*)", r"\1 4", text, count=1)
    return text.replace("HKLF", "S1 5 0.5 0.5 0.5 11.0 0.02\nHKLF", 1)


def _values(cards):
    return {c.split()[1]: tuple(float(v) for v in c.split()[2:4]) for c in cards}


#: f', f'' of International Tables Vol. C, Table 4.2.6.8, at Mo and Cu K-alpha_1 (0.70930 and
#: 1.54056 Å, outside SHELXL's windows), as SHELXL-2025/1 writes them into its CIF at Mo and Cu
#: K-alpha. Cromer and Liberman's values agree with them to 3e-4.
INTERNATIONAL_TABLES = {
    0.70930: {
        "O": (0.0106, 0.0060),
        "N": (0.0061, 0.0033),
        "C": (0.0033, 0.0016),
        "H": (0.0, 0.0),
        "S": (0.1246, 0.1234),
    },
    1.54056: {
        "O": (0.0492, 0.0322),
        "N": (0.0311, 0.0180),
        "C": (0.0181, 0.0091),
        "H": (0.0, 0.0),
        "S": (0.3331, 0.5567),
    },
}


@pytest.mark.parametrize("wavelength", INTERNATIONAL_TABLES)
def test_values_outside_the_windows_of_shelxl_are_those_of_international_tables(wavelength):
    cards = computed_disp_cards(_model(wavelength, disp=False))
    assert [c.split()[1] for c in cards] == ["$O", "$N", "$C", "$H", "$S"]
    assert all(c.split()[4] == "0" for c in cards)
    assert _values(cards) == {
        f"${symbol}": (pytest.approx(fp, abs=5e-4), pytest.approx(fpp, abs=5e-4))
        for symbol, (fp, fpp) in INTERNATIONAL_TABLES[wavelength].items()
    }


@pytest.mark.parametrize(
    "wavelength", [*(0.5 * (lo + hi) for lo, hi in SHELXL_DISP_WINDOWS), 0.71073, 1.54184, 0.5609]
)
def test_shelxl_keeps_its_own_values_within_its_windows(wavelength):
    assert computed_disp_cards(_model(wavelength, disp=False)) == []


def test_an_electron_wavelength_gets_no_dispersion():
    assert computed_disp_cards(_model(0.0251, disp=False)) == []


def test_a_disp_card_of_the_user_wins():
    text = _model(1.0).replace("DISP $O 0.0106 0.0060 0", "DISP $O 0.5 0.25 0")
    cards = computed_disp_cards(text)
    assert [c.split()[1] for c in cards] == ["$S"]
    assert "DISP $O 0.5 0.25 0" in with_computed_disp(text).splitlines()
    assert with_computed_disp(text).count("DISP $O") == 1


def test_shelxl_is_not_run_for_a_wavelength_it_has_no_values_for(monkeypatch, tmp_path):
    import formfactory.shelxl.program as program

    def refuse():
        raise AssertionError("SHELXL was run")

    monkeypatch.setattr(program, "shelxl_binary", refuse)
    cards = shelxl_disp(_model(1.0, disp=False), tmp_path / "none.hkl")
    assert len(cards) == 5


def test_the_computation_is_logged(caplog):
    with caplog.at_level("INFO", logger="formfactory.shelxl.program"):
        computed_disp_cards(_model(1.0, disp=False))
    assert "from Cromer–Liberman at λ = 1 Å" in caplog.text


def test_the_added_cards_are_a_warning_that_names_the_elements_and_the_wavelength(caplog):
    with caplog.at_level("INFO", logger="formfactory.shelxl.program"):
        with_computed_disp(_model(1.0, disp=False))
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        (
            "WARNING",
            "DISP cards added to the instructions for O, N, C, H, S: SHELXL has no f′, f″ "
            "of its own here, so they come from Cromer–Liberman at λ = 1 Å",
        )
    ]


@shelxl_gated
def test_shelxl_reports_the_supplied_values_at_a_wavelength_it_has_none_for(tmp_path):
    from formfactory.shelxl.program import run_shelxl

    text = with_computed_disp(_model(1.0, disp=False)).replace("L.S. 0", "L.S. 1")
    text = text.replace("REM ACTA", "ACTA")
    (tmp_path / "d.ins").write_text(text)
    shutil.copy(DATA / "m08.hkl", tmp_path / "d.hkl")
    run_shelxl(tmp_path / "d.ins", tmp_path / "d.log")
    reported = {
        el: (float(a), float(b))
        for el, a, b in re.findall(
            r"^\s*'(\w+)'\s+'\w+'\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$",
            (tmp_path / "d.cif").read_text(),
            re.MULTILINE,
        )
    }
    given = _values(computed_disp_cards(_model(1.0, disp=False)))
    assert reported == {el.lstrip("$"): v for el, v in given.items()}
    assert reported["S"] != (0.1246, 0.1234)


@pytest.mark.full
def test_formfactory_fab_writes_the_computed_values_into_the_instructions(tmp_path, tiny_model):
    from formfactory._cli.cli import main

    (tmp_path / "g.ins").write_text(_model(1.0, disp=False).replace("S1 5", "S1 4"))
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    expected = computed_disp_cards((tmp_path / "g.ins").read_text())
    main(["fab", str(tmp_path / "g"), "--model", str(tiny_model), "--device", "cpu"])
    assert set(expected) <= set((tmp_path / "g.ins").read_text().splitlines())


@shelxl_gated
def test_the_values_shelxl_takes_do_not_need_the_fab_of_an_abin_card(tmp_path):
    text = _model(0.7107, disp=False)
    shutil.copy(DATA / "m08.hkl", tmp_path / "d.hkl")
    with_abin = text.replace("\nFVAR", "\nABIN\nFVAR", 1)
    assert shelxl_disp(with_abin, tmp_path / "d.hkl") == shelxl_disp(text, tmp_path / "d.hkl")
