"""The settings: flag > NAME.formfactory.yaml > environment > settings file; the one reader of
the environment and of the settings file; the plug-in commands that take the structure settings
from the file alone; and the ``fragment`` setting as a flag, a file entry and a recorded setting."""

import json
import re
import shutil
from dataclasses import replace

import pytest
from helpers import DATA, source_matches

from formfactory._cli.cli import build_parser, main
from formfactory.core.errors import InputError
from formfactory.core.provenance import describe, table_title
from formfactory.core.settings import (
    FragmentSpec,
    Settings,
    config_path,
    machine_settings,
    parse_fragment,
    read_settings,
    structure_keys,
)

KEYS = ", ".join(f"{key}:" for key in structure_keys())

#: The settings file as the suite sees it while collecting the tests.
COLLECTED = config_path()

#: A settings file with two fragments.
SETTINGS = """\
fragment:
  - {atoms: [FE_54~1], charge: -1, multiplicity: 6}
  - atoms: [O1, O2, C10]
    charge: -1
    multiplicity: 1
partition: ri
"""


def test_a_test_reads_a_settings_file_in_its_own_temporary_directory(tmp_path):
    assert config_path() == tmp_path / "none.toml"


def test_the_suite_is_collected_without_a_settings_file():
    assert COLLECTED.name == "none.toml" and not COLLECTED.parent.exists()


def test_flags_override_the_file_and_the_file_overrides_defaults(machine, tmp_path):
    (tmp_path / "t.formfactory.yaml").write_text("partition: ri\nradiation: electron\ncharge: -1\n")
    settings = Settings.resolve(
        tmp_path / "t.ins", partition="hirshfeld", radiation=None, model=None
    )
    found = {name: (getattr(settings, name), origin) for name, origin in settings.origins.items()}
    assert found["partition"] == ("hirshfeld", "flag")
    assert found["radiation"] == ("electron", "yaml")
    assert found["charge"] == (-1, "yaml")
    assert found["unit"] == ("cell", "default")
    assert found["multiplicity"] == (1, "default")


def test_machine_settings_flag_then_environment_then_file(machine, tmp_path):
    machine.setenv("FORMFACTORY_DEVICE", "cpu")
    settings = machine_settings({"model": "flag.pt"})
    assert settings["model"] == ("flag.pt", "flag")
    assert settings["device"] == ("cpu", "environment")
    assert settings["shelxl"] == ("/opt/shelxl", "config")
    (tmp_path / "config.toml").unlink()
    assert machine_settings({})["model"] == ("pet-rho-omol-l", "default")


def test_a_corrupt_settings_file_is_one_line_that_names_it(machine, tmp_path, capsys):
    from helpers import DATA

    from formfactory._cli.cli import main
    from formfactory._cli.dropin import main as dropin

    (tmp_path / "config.toml").write_text("model = \n")
    message = (
        f"the settings file {tmp_path / 'config.toml'} cannot be read (Invalid value (at "
        "line 1, column 9)); correct it, or delete it and run formfactory configure again"
    )
    (tmp_path / "g.ins").write_text((DATA / "m.ins").read_text())
    machine.chdir(tmp_path)
    with pytest.raises(SystemExit, match=f"^formfactory fab: {re.escape(message)}$"):
        main(["fab", "g"])
    with pytest.raises(SystemExit) as stop:
        dropin(["g"])
    assert stop.value.code == 1
    assert capsys.readouterr().out == f"formfactory-shelxl: {message}\n"


def test_deterministic_is_a_flag_only_setting(machine, tmp_path):
    (tmp_path / "t.formfactory.yaml").write_text("partition: ri\n")
    for given, expected in (
        ({"deterministic": True}, (True, "flag")),
        ({"deterministic": False}, (False, "default")),
        ({}, (False, "default")),
    ):
        settings = Settings.resolve(tmp_path / "t.ins", **given)
        assert (settings.deterministic, settings.origins["deterministic"]) == expected


def test_a_value_given_is_taken_even_empty_and_an_empty_variable_is_not_set(machine):
    machine.setenv("FORMFACTORY_DEVICE", "")
    settings = machine_settings({"model": ""})
    assert settings["model"] == ("", "flag")
    assert settings["device"] == ("cuda:1", "config")


def test_the_settings_file_refuses_a_key_no_reader_takes(machine, tmp_path):
    (tmp_path / "config.toml").write_text('modle = "x.pt"\nremote_host = "lab"\n')
    message = (
        f"the settings file {tmp_path / 'config.toml'} sets modle, which is not a setting "
        "(model, device, shelxl); correct it, or delete it and run formfactory configure "
        "again"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        Settings.resolve()
    (tmp_path / "config.toml").write_text('device = "cpu"\nremote_host = "lab"\n')
    assert Settings.resolve().device == "cpu"


def test_the_file_gives_every_science_key_with_its_type(tmp_path):
    (tmp_path / "t.formfactory.yaml").write_text(
        "radiation: electron\npartition: ri\nunit: molecule\ncharge: -2\nmultiplicity: 3\n"
        "fragment:\n  - {atoms: [FE_54~1, O1], charge: -1, multiplicity: 6}\ndamping: 0.5\n"
    )
    assert read_settings(tmp_path / "t.res") == {
        "radiation": "electron",
        "partition": "ri",
        "unit": "molecule",
        "charge": -2,
        "multiplicity": 3,
        "fragment": ["FE_54~1,O1:-1:6"],
        "damping": 0.5,
    }
    assert [type(v) for v in read_settings(tmp_path / "t.cif").values()] == [
        str,
        str,
        str,
        int,
        int,
        list,
        float,
    ]


def test_a_structure_without_the_file_has_no_settings(tmp_path):
    (tmp_path / "t.ins").write_text("TITL t\n")
    assert read_settings(tmp_path / "t.ins") == {}


def test_the_values_of_the_file_are_read_as_the_text_of_a_flag_is(tmp_path):
    (tmp_path / "t.formfactory.yaml").write_text(
        "partition: RI\nfragment:\n  - {atoms: [NO, ON, 1E5], charge: +1, multiplicity: 2}\n"
        "  - {atoms: Yes, charge: 0, multiplicity: 1}\n"
    )
    assert read_settings(tmp_path / "t.ins") == {
        "partition": "ri",
        "fragment": ["NO,ON,1E5:+1:2", "Yes:0:1"],
    }


def test_the_file_is_named_after_its_structure_with_either_extension(tmp_path):
    for name in ("t.ins", "other.res"):
        (tmp_path / name).write_text("TITL t\n")
    (tmp_path / "other.formfactory.yaml").write_text("partition: ri\n")
    assert read_settings(tmp_path / "t.ins") == {}
    (tmp_path / "t.formfactory.yml").write_text("unit: molecule\n")
    assert read_settings(tmp_path / "t.ins") == {"unit": "molecule"}
    (tmp_path / "t.formfactory.yaml").write_text("unit: cell\n")
    with pytest.raises(
        InputError,
        match="^t.formfactory.yaml and t.formfactory.yml both give "
        "the settings of t.ins; keep one$",
    ):
        read_settings(tmp_path / "t.ins")


@pytest.mark.parametrize("stray", ["T.formfactory.yaml", "old.formfactory.yml"])
def test_a_settings_file_named_after_no_structure_is_a_warning(tmp_path, stray, caplog):
    for name in ("t.ins", "u.ins"):
        (tmp_path / name).write_text("TITL t\n")
    if stray.startswith("T") and (tmp_path / "T.ins").exists():
        pytest.skip("the file system does not tell T from t")
    (tmp_path / stray).write_text("partition: ri\n")
    settings = Settings.resolve(tmp_path / "t.ins")
    assert (settings.partition, settings.origins["partition"]) == ("hirshfeld", "default")
    assert caplog.messages == [
        f"{stray} not read, as no structure file has its name; the "
        "settings file of t.ins would be t.formfactory.yaml"
    ]
    caplog.clear()
    (tmp_path / "t.formfactory.yaml").write_text("unit: molecule\n")
    assert read_settings(tmp_path / "t.ins") == {"unit": "molecule"}
    assert caplog.messages == []


FORMAT = "expected ATOMS:CHARGE:MULTIPLICITY, the multiplicity at least 1, for example FE_54~1:-1:6"
MALFORMED = (
    "t.formfactory.yaml: not key: value lines, a fragment given by its atoms (a list), "
    "charge and multiplicity"
)


@pytest.mark.parametrize(
    "text, message",
    [
        (
            "water: keep\n",
            f"t.formfactory.yaml: the settings are {KEYS}; water: is not one of them",
        ),
        ("model: l\n", f"t.formfactory.yaml: the settings are {KEYS}; model: is not one of them"),
        (
            "radiaton: xray\n",
            f"t.formfactory.yaml: the settings are {KEYS}; radiaton: is not one of them",
        ),
        ("partition\n", MALFORMED),
        ("- partition: ri\n", MALFORMED),
        ("partition: becke\n", "t.formfactory.yaml: partition=becke: not one of hirshfeld, ri"),
        ("charge: 1.5\n", "t.formfactory.yaml: charge=1.5: not an integer"),
        ("multiplicity: 0\n", "t.formfactory.yaml: multiplicity=0: must be at least 1"),
        (
            "fragment:\n  - {atoms: [FE], charge: 0, multiplicity: 0}\n",
            f"t.formfactory.yaml: fragment=FE:0:0: {FORMAT}",
        ),
        (
            "fragment:\n  - {atoms: [FE~x], charge: 0, multiplicity: 1}\n",
            f"t.formfactory.yaml: fragment=FE~x:0:1: {FORMAT}",
        ),
        (
            "partition: [ri\n",
            "t.formfactory.yaml: not YAML, line 2: expected ',' or ']', but got '<stream end>'",
        ),
        ("damping: [0.5]\n", MALFORMED),
        ("fragment:\n  - {atoms: [FE], charge: 0}\n", MALFORMED),
        ("fragment:\n  - {atoms: [FE], charge: 0, multiplicity: 1, spin: 0}\n", MALFORMED),
    ],
)
def test_an_unknown_key_or_value_in_the_file_is_an_error(tmp_path, text, message):
    (tmp_path / "t.formfactory.yaml").write_text(text)
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        read_settings(tmp_path / "t.ins")


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"partition": "becke"}, "partition=becke: not one of hirshfeld, ri"),
        ({"unit": "crystal"}, "unit=crystal: not one of cell, molecule"),
        ({"multiplicity": 0}, "multiplicity=0: must be at least 1"),
        ({"damping": 1.5}, "damping=1.5: must be in (0, 1]"),
        ({"fragment": ("FE",)}, f"fragment=FE: {FORMAT}"),
        ({"fragment": "FE1:0:1"}, "fragment=FE1:0:1: not a list"),
        ({"device": 5}, "device=5: not text"),
        ({"device": "gpu"}, "device=gpu: not auto, cpu, cuda, cuda:N or mps"),
    ],
)
def test_settings_built_in_python_are_checked_like_the_file(kwargs, message):
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        Settings.resolve(**kwargs)
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        replace(Settings.resolve(), **kwargs)


def test_the_resolver_reads_the_option_variables_and_the_others_are_process_state():
    """The resolver reads ``FORMFACTORY_<KEY>``, the settings module the file's location and the
    export module the cache's; the other variables are the ranks, debugging, the kernels switch
    and the SHELXL time limit."""
    found = source_matches(r"os\.(?:environ(?:\.get|\.setdefault)?|getenv)[(\[]\s*([^,)\]]+)")
    assert found == {
        ("core/settings.py", 'f"FORMFACTORY_{name.upper('),
        ("core/settings.py", "FORMFACTORY_CONFIG"),
        ("core/settings.py", "APPDATA"),
        ("core/settings.py", "XDG_CONFIG_HOME"),
        ("model/export.py", "LOCALAPPDATA"),
        ("model/export.py", "XDG_CACHE_HOME"),
        ("_cli/configure.py", "var"),
        ("_cli/cli.py", "FORMFACTORY_PEAK_MEMORY"),
        ("_cli/dropin.py", "FORMFACTORY_DEBUG"),
        ("core/errors.py", "RANK"),
        ("core/errors.py", "FORMFACTORY_DEBUG"),
        ("core/device.py", "CUBLAS_WORKSPACE_CONFIG"),
        ("core/device.py", "LOCAL_RANK"),
        ("core/native.py", "FORMFACTORY_NO_KERNELS"),
        ("shelxl/program.py", "FORMFACTORY_SHELXL_TIMEOUT"),
    }


def test_only_the_command_line_modules_parse_arguments():
    found = {module for module, _ in source_matches(r"^\s*(?:import argparse|from argparse )")}
    assert found == {
        "_cli/cli.py",
        "_cli/configure.py",
        "_cli/parser.py",
        "_cli/engine_options.py",
        "_cli/run.py",
        "_cli/refine.py",
        "_cli/fab.py",
        "_cli/dropin.py",
        "_cli/tsc.py",
    }


def test_only_the_resolver_and_configure_read_the_settings_file():
    found = {module for module, _ in source_matches(r"(read_config\(|config_path\(|tomllib\.)")}
    assert found == {"core/settings.py", "_cli/configure.py", "_cli/engine_options.py"}


@pytest.mark.parametrize("command", ["fab", "tsc"])
def test_fab_and_tsc_take_the_structure_settings_from_the_file_alone(command, capsys):
    argv = {"fab": ["fab", "g"], "tsc": ["tsc", "g.ins", "g.tsc"]}[command]
    for flag in (
        "--radiation",
        "--partition",
        "--unit",
        "--charge",
        "--multiplicity",
        "--fragment",
        "--damping",
    ):
        with pytest.raises(SystemExit) as exit_:
            build_parser().parse_args([*argv, flag, "1"])
        assert exit_.value.code == 2
        assert f"unrecognized arguments: {flag} 1" in capsys.readouterr().err


@pytest.mark.parametrize("name", ["free_frac", "cycles", "devise"])
def test_a_name_that_is_no_setting_is_refused_with_the_settings(name):
    message = (
        f"no setting {name}; the settings are model, device, radiation, partition, unit, "
        "charge, multiplicity, fragment, damping, deterministic"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        Settings.resolve(**{name: 1})


def test_a_fragment_is_atoms_with_bond_shells_charge_and_multiplicity():
    assert parse_fragment("FE_54~1:-1:6") == FragmentSpec((("FE_54", 1),), -1, 6)
    assert parse_fragment("O1,o2~2,C10:0:1") == FragmentSpec(
        (("O1", 0), ("o2", 2), ("C10", 0)), 0, 1
    )


FORMAT = "expected ATOMS:CHARGE:MULTIPLICITY, the multiplicity at least 1, for example FE_54~1:-1:6"


@pytest.mark.parametrize(
    "spec, message",
    [
        ("FE_54:0", f"fragment=FE_54:0: {FORMAT}"),
        ("FE~x:0:1", f"fragment=FE~x:0:1: {FORMAT}"),
        ("FE:x:1", f"fragment=FE:x:1: {FORMAT}"),
        ("FE:0:0", f"fragment=FE:0:0: {FORMAT}"),
    ],
)
def test_a_malformed_fragment_is_refused(spec, message):
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        parse_fragment(spec)


def test_each_fragment_of_the_file_is_one_fragment(tmp_path):
    (tmp_path / "s.formfactory.yaml").write_text(SETTINGS)
    settings = read_settings(tmp_path / "s.ins")
    assert settings == {"fragment": ["FE_54~1:-1:6", "O1,O2,C10:-1:1"], "partition": "ri"}
    resolved = Settings.resolve(tmp_path / "s.ins")
    assert resolved.fragment == ("FE_54~1:-1:6", "O1,O2,C10:-1:1")
    assert resolved.origins["fragment"] == "yaml"


@pytest.mark.parametrize(
    "text",
    [
        "fragment: FE_54~1:-1:6\n",
        "fragment: [FE_54~1:-1:6]\n",
        "fragment: {atoms: [FE_54~1], charge: -1, multiplicity: 6}\n",
    ],
)
def test_one_fragment_of_the_file_may_be_written_alone_or_as_the_text_of_its_flag(tmp_path, text):
    (tmp_path / "s.formfactory.yaml").write_text(text)
    assert read_settings(tmp_path / "s.ins") == {"fragment": ["FE_54~1:-1:6"]}


def test_a_flag_overrides_the_fragments_of_the_file(tmp_path):
    (tmp_path / "s.formfactory.yaml").write_text(SETTINGS)
    resolved = Settings.resolve(tmp_path / "s.ins", fragment=["FE:0:6"])
    assert resolved.fragment == ("FE:0:6",)
    assert resolved.origins["fragment"] == "flag"


def test_the_fragments_are_recorded_with_the_prediction_settings():
    plain = describe("none.pt", Settings.resolve())
    assert "fragment" not in plain["settings"]
    given = describe("none.pt", Settings.resolve(fragment=["FE_54~1:-1:6", "O1:0:1"]))
    assert given["settings"]["fragment"] == ["FE_54~1:-1:6", "O1:0:1"]
    assert table_title("s", given).endswith(
        "charge=0, multiplicity=1, fragment=FE_54~1:-1:6, fragment=O1:0:1"
    )


def test_an_electron_table_title_gives_the_units():
    title = table_title("s", describe("none.pt", Settings.resolve(radiation="electron")))
    assert title.endswith("charge=0, multiplicity=1 (electron scattering factors, Angstrom)")


@pytest.mark.full
def test_the_fab_json_of_formfactory_fab_carries_the_fragments_of_the_file(tmp_path, tiny_model):
    (tmp_path / "g.ins").write_text(DATA.joinpath("m.ins").read_text())
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    (tmp_path / "g.formfactory.yaml").write_text(
        "fragment:\n  - {atoms: [O1, O2, C10], charge: -1, multiplicity: 1}\n"
        "  - {atoms: [N3], charge: 1, multiplicity: 1}\n"
    )
    main(["fab", str(tmp_path / "g"), "--model", str(tiny_model), "--device", "cpu"])
    record = json.loads((tmp_path / "g.fab.json").read_text())
    assert record["settings"]["fragment"] == ["O1,O2,C10:-1:1", "N3:1:1"]
