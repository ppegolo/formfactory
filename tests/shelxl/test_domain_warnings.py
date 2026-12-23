"""Warnings about a structure that lies where the density model is weak."""

import json
import logging
import shutil

import pytest
from helpers import DATA, ELECTRON_SFAC

from formfactory._cli.cli import main
from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.domain import structure_warnings
from formfactory.shelxl.abin import make_fab
from formfactory.structure.shelx import parse_shelx

OPEN_SHELL = (
    "the cell holds Fe; it is predicted as one system of charge 0 and the lowest spin its "
    "electron count allows, which an open-shell or charged centre is not. For such centres set "
    "unit=molecule, or fragment= for each centre, with charge and multiplicity in "
    "NAME.formfactory.yaml"
)

RI = "partition: ri\n"


def _glycine(element=None):
    """The glycine instructions, with the carbon replaced by ``element``."""
    text = (DATA / "m.ins").read_text()
    if element is None:
        return text
    return text.replace("SFAC  O  N  C  H", f"SFAC  O  N  {element}  H").replace(
        "DISP $C 0.0033 0.0016 0\n", ""
    )


def _job(tmp_path, text, settings=None):
    (tmp_path / "g.ins").write_text(text)
    if settings is not None:
        (tmp_path / "g.formfactory.yaml").write_text(settings)
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    return tmp_path / "g.ins"


@pytest.mark.parametrize(
    ("element", "unit", "expected"),
    [
        (None, "cell", []),
        ("Fe", "cell", [OPEN_SHELL]),
        ("Fe", "molecule", []),
        ("Zn", "cell", []),
        ("Gd", "cell", [OPEN_SHELL.replace("Fe", "Gd")]),
    ],
)
def test_only_a_cell_with_an_open_shell_element_warns(element, unit, expected):
    structure = parse_shelx(_glycine(element))
    assert structure_warnings(structure, Settings.resolve(unit=unit)) == expected


def test_a_cell_of_different_molecules_is_sent_to_fragments():
    water = "O9    1     0.500000    0.500000    0.500000    11.00000    0.02000\nHKLF"
    structure = parse_shelx(_glycine("Fe").replace("HKLF", water, 1))
    assert structure_warnings(structure, Settings.resolve()) == [
        OPEN_SHELL.replace(
            "unit=molecule, or fragment= for each centre, with charge and multiplicity in "
            "NAME.formfactory.yaml",
            "fragment= with each centre's charge and multiplicity in NAME.formfactory.yaml",
        )
    ]


@pytest.mark.full
def test_the_warning_is_printed_and_recorded_in_the_fab_json(tmp_path, tiny_model, caplog):
    ins = _job(tmp_path, _glycine("Fe"))
    with caplog.at_level(logging.WARNING):
        make_fab(ins, Settings.resolve(model=str(tiny_model), device="cpu"))
    assert [r.getMessage() for r in caplog.records] == [OPEN_SHELL]
    assert json.loads(ins.with_suffix(".fab.json").read_text())["warnings"] == [OPEN_SHELL]


@pytest.mark.full
def test_a_structure_inside_the_domain_records_no_warning(tmp_path, tiny_model, caplog):
    ins = _job(tmp_path, _glycine())
    with caplog.at_level(logging.WARNING):
        make_fab(ins, Settings.resolve(model=str(tiny_model), device="cpu"))
    assert not caplog.records
    assert json.loads(ins.with_suffix(".fab.json").read_text())["warnings"] == []


@pytest.mark.full
def test_a_large_electron_count_correction_is_recorded_beside_the_open_shell_warning(
    tmp_path, caplog
):
    from _tiny_model import write_tiny_model

    from formfactory.model.model import DensityModel

    ins = _job(tmp_path, _glycine("Fe"))
    short = write_tiny_model(tmp_path / "short.pt", missing={26: 0.625})
    model = DensityModel(str(short), device="cpu")
    with caplog.at_level(logging.WARNING):
        make_fab(ins, Settings.resolve(device="cpu"), model=model)
    shift = (
        "system 0 (Fe8H20N4O8, charge +0): predicted density is off by +5.000 e (threshold "
        "0.96 e), projected anyway; check the formula and the hydrogens, and with "
        "unit=molecule the charge and multiplicity."
    )
    assert [r.getMessage() for r in caplog.records] == [OPEN_SHELL, shift]
    assert json.loads(ins.with_suffix(".fab.json").read_text())["warnings"] == [OPEN_SHELL, shift]


def test_every_command_prints_the_warning_on_one_line(
    tmp_path, tiny_model, fake_shelxl, monkeypatch, capsys
):
    import formfactory.shelxl.program as program
    from formfactory._cli.dropin import main as dropin

    ins = _job(tmp_path, _glycine("Fe"), RI)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("FORMFACTORY_MODEL", str(tiny_model))
    monkeypatch.setenv("FORMFACTORY_SHELXL", fake_shelxl)
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    monkeypatch.setattr(program, "run_shelxl", lambda ins, **kwargs: None)
    commands = {
        "formfactory-shelxl": lambda: dropin(["g"]),
        "formfactory fab": lambda: main(["fab", "g"]),
        "formfactory tsc": lambda: main(
            ["tsc", str(ins), str(tmp_path / "g.hkl"), str(tmp_path / "g.tsc")]
        ),
    }
    for prefix, command in commands.items():
        command()
        assert f"{prefix}: warning: {OPEN_SHELL}\n" in capsys.readouterr().out


def test_an_element_outside_the_model_stops_fab_with_one_line(tmp_path, tiny_model, monkeypatch):
    _job(tmp_path, _glycine("Po"))
    monkeypatch.chdir(tmp_path)
    with pytest.raises(SystemExit) as stop:
        main(["fab", "g", "--model", str(tiny_model), "--device", "cpu"])
    assert str(stop.value) == (
        "formfactory fab: the density model was not trained on Po; it covers H to Bi"
    )
    assert not (tmp_path / "g.fab").exists()


def _iron_glycine():
    return parse_shelx(_glycine("Fe"))


@pytest.mark.parametrize(
    ("fragment", "warns"),
    [
        ((), True),
        (("C7~1:0:1",), False),
        (("N3~1:0:1",), True),
    ],
)
def test_a_metal_inside_a_fragment_is_not_warned_about(fragment, warns):
    """Both C atoms of the test structure are Fe; ``N3~1`` holds only one of them."""
    warnings = structure_warnings(_iron_glycine(), Settings.resolve(fragment=fragment))
    assert bool(warnings) is warns


def _long_sfac(element, coefficients, c=0.0):
    numbers = " ".join(f"{v:.4f}" for v in coefficients)
    return f"SFAC {element} {numbers} {c} 0 0 0 0 0\n"


def _electron_glycine(sfac_carbon):
    text = _glycine().replace("0.7107", "0.0251", 1)
    return text.replace("SFAC  O  N  C  H", f"SFAC  O  N\n{sfac_carbon}SFAC  H", 1)


def test_an_xray_sfac_card_under_electron_radiation_warns_and_an_electron_one_does_not():
    from formfactory.formfactors.scattering.iam import IT92

    a, b, c = IT92[6]
    xray = _long_sfac("C", [v for pair in zip(a, b, strict=True) for v in pair], c)
    electron = ELECTRON_SFAC["C"] + "\n"
    settings = Settings.resolve(radiation="electron")
    warnings = structure_warnings(parse_shelx(_electron_glycine(xray)), settings)
    assert len(warnings) == 1 and warnings[0].startswith(
        "the SFAC card of C looks like an X-ray scattering factor"
    )
    assert structure_warnings(parse_shelx(_electron_glycine(electron)), settings) == []


def test_an_electron_sfac_card_under_xray_radiation_warns():
    electron = ELECTRON_SFAC["C"] + "\n"
    text = _glycine().replace("SFAC  O  N  C  H", f"SFAC  O  N\n{electron}SFAC  H", 1)
    warnings = structure_warnings(parse_shelx(text), Settings.resolve(radiation="xray"))
    assert len(warnings) == 1 and warnings[0].startswith(
        "the SFAC card of C looks like an electron scattering factor"
    )


@pytest.mark.parametrize(
    ("radiation", "unit", "charge", "expected"),
    [
        ("electron", "molecule", 1, 1),
        ("electron", "molecule", 0, 0),
        ("xray", "molecule", 1, 0),
        ("electron", "cell", 1, 0),
    ],
)
def test_a_net_charge_warns_only_for_electron_radiation(radiation, unit, charge, expected):
    structure = parse_shelx(_glycine().replace("0.7107", "0.0251", 1))
    warnings = structure_warnings(
        structure, Settings.resolve(radiation=radiation, unit=unit, charge=charge)
    )
    assert len(warnings) == expected
    if expected:
        assert "charge of the cell is not zero" in warnings[0]


@pytest.mark.full
def test_the_instructions_keep_bytes_that_are_not_utf8_through_a_fab_call(tmp_path, tiny_model):
    original = (DATA / "m.ins").read_bytes()
    (tmp_path / "g.ins").write_bytes(original.replace(b"TITL ", b"TITL caf\xe9 ", 1))
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    main(["fab", str(tmp_path / "g"), "--model", str(tiny_model), "--device", "cpu"])
    assert (tmp_path / "g.ins").read_bytes().startswith(b"TITL caf\xe9 ")
