"""The option table of the ``refine`` commands and its resolver: the keys of the structure's file
each command takes, the refusals, the recorded options, the precedence and ``--config``."""

import re

import pytest

from formfactory._cli.cli import build_parser
from formfactory._cli.engine_options import resolve_args
from formfactory.core.errors import InputError
from formfactory.core.settings import Settings
from formfactory.refine.options import COMMANDS, OPTIONS, By, D, K, resolve
from formfactory.structure.shelx import parse_shelx


def test_a_key_of_the_file_the_command_does_not_take_is_left_out(tmp_path):
    (tmp_path / "m.formfactory.yaml").write_text("damping: 0.5\nradiation: xray\npartition: ri\n")
    structure = tmp_path / "m.ins"
    settings = Settings.resolve(structure)
    assert (settings.damping, settings.origins["damping"]) == (0.5, "yaml")
    for command in (K, D):
        spec = resolve(command, {}, structure=structure)
        assert (spec["damping"], spec.origins["damping"]) == (1.0, "default")
        assert (spec["partition"], spec.origins["partition"]) == ("ri", "yaml")
    assert resolve(D, {}, structure=structure).origins["radiation"] == "default"
    assert resolve(K, {}, structure=structure)["radiation"] == "xray"


@pytest.mark.parametrize(
    ("command", "given", "message"),
    [
        (K, {"seed": 4}, "formfactory refine kinematical has no option seed"),
        (K, {"har_iterations": -1}, "har_iterations=-1: must be at least 1"),
        (K, {"cycles": "3"}, "cycles=3: not an integer"),
        (K, {"tol": "abc"}, "tol=abc: not a number"),
        (K, {"exact": 1}, "exact=1: not true or false"),
        (D, {"precision": "mixed"}, "precision=mixed: not one of single, double"),
        (K, {"fragment": ["C7"]}, "fragment=C7: expected ATOMS:CHARGE:MULTIPLICITY"),
        (K, {"cycles": -3}, "cycles=-3: must be 0 or more"),
        (K, {"iterations": 0}, "iterations=0: must be at least 1"),
        (K, {"free_fraction": 1.0}, "free_fraction=1.0: must be at least 0 and below 1"),
        (K, {"free_fraction": -0.1}, "free_fraction=-0.1: must be at least 0 and below 1"),
        (K, {"free_seed": -1}, "free_seed=-1: must be 0 or more"),
        (K, {"chunk": 0}, "chunk=0: must be at least 1"),
        (K, {"exact_chunk": 0}, "exact_chunk=0: must be at least 1"),
        (K, {"lmax": -1}, "lmax=-1: must be 0 or more"),
        (K, {"disorder_steps": -1}, "disorder_steps=-1: must be 0 or more"),
        (K, {"max_u": 0.0}, "max_u=0.0: must be positive"),
        (K, {"release_ordered": -0.01}, "release_ordered=-0.01: must be positive"),
        (K, {"exact_prox": 0.0}, "exact_prox=0.0: must be positive"),
        (K, {"map_spacing": -1.0}, "map_spacing=-1.0: must be positive"),
        (K, {"su_parameters": -5}, "su_parameters=-5: must be 0 or more"),
        (K, {"swat_esd": -1}, "swat_esd=-1: must be 0 or more"),
        (D, {"converge_tol": -0.1}, "converge_tol=-0.1: must be 0 or more"),
        (D, {"fold_cycles": -1}, "fold_cycles=-1: must be 0 or more"),
        (D, {"thickness": [400.0, 0.0]}, "thickness=0.0: must be positive"),
        (D, {"g_max": 0.0}, "g_max=0.0: must be positive"),
        (D, {"g_max_refine": [-1.0]}, "g_max_refine=-1.0: must be positive"),
        (D, {"sg_matrix": 0.0}, "sg_matrix=0.0: must be positive"),
        (D, {"sg_refine": 0.0}, "sg_refine=0.0: must be positive"),
        (D, {"rsg_max": [0.0]}, "rsg_max=0.0: must be positive"),
        (D, {"steps_per_degree": 0.0}, "steps_per_degree=0.0: must be positive"),
        (D, {"absorption": -0.1}, "absorption=-0.1: must be 0 or more"),
        (D, {"mosaic": -0.1}, "mosaic=-0.1: must be 0 or more"),
        (D, {"flatness": 0.0}, "flatness=0.0: must be positive"),
        (D, {"thickness_points": 0}, "thickness_points=0: must be at least 1"),
        (D, {"block": 0}, "block=0: must be at least 1"),
    ],
)
def test_the_library_resolver_refuses_what_the_flags_refuse(command, given, message):
    with pytest.raises(InputError, match=re.escape(message)):
        resolve(command, given)


def test_each_route_records_its_options_in_this_order():
    from formfactory.refine.dynamical.workflow import RECORDED as DYNAMICAL
    from formfactory.refine.engine.workflow import RECORDED as KINEMATICAL

    assert KINEMATICAL == (
        "ff",
        "har_iterations",
        "convergence",
        "tol",
        "table",
        "solvent",
        "swat_bounds",
        "cycles",
        "iterations",
        "lmax",
        "chunk",
        "precision",
        "free_h",
        "disorder_steps",
        "max_u",
        "release_ordered",
        "exact",
        "exact_chunk",
        "exact_prox",
        "free_fraction",
        "free_seed",
        "free_file",
        "merge",
        "maps",
        "map_spacing",
        "su_parameters",
        "swat_esd",
        "fab",
        "distributed",
    )
    assert DYNAMICAL == (
        "ff",
        "save_table",
        "har_iterations",
        "table",
        "format",
        "jana_m42",
        "jana_m50",
        "jana_m90",
        "jana_blocks",
        "thickness",
        "tilt_c",
        "cycles",
        "iterations",
        "converge_tol",
        "fix_thickness",
        "exclude_frames",
        "folds",
        "fold_cycles",
        "free_seed",
        "distributed",
    )


def test_a_per_command_value_names_exactly_the_commands_that_take_the_option():
    for name, option in OPTIONS.items():
        takers = {command for command, names in COMMANDS.items() if name in names}
        for value in vars(option).values():
            if isinstance(value, By):
                assert set(value) == takers, name


@pytest.fixture
def yaml_and_machine(tmp_path, monkeypatch):
    """A model whose ``NAME.formfactory.yaml`` sets ``unit``, ``charge`` and ``damping``;
    ``device`` set in the environment and ``model`` and ``device`` in the settings file."""
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    (tmp_path / "config.toml").write_text('model = "file.pt"\ndevice = "cuda:2"\n')
    monkeypatch.delenv("FORMFACTORY_MODEL", raising=False)
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cuda:1")
    (tmp_path / "m.formfactory.yaml").write_text("unit: molecule\ncharge: 2\ndamping: 0.5\n")
    return parse_shelx("TITL t\nCELL 0.71073 5 5 5 90 90 90\n")


def _resolved(tmp_path, structure, *flags, config=None):
    argv = ["refine", "kinematical", str(tmp_path / "m.ins"), "run", *flags]
    if config is not None:
        (tmp_path / "run.toml").write_text(config)
        argv += ["--config", str(tmp_path / "run.toml")]
    args = build_parser().parse_args(argv)
    return resolve_args(K, args, args.ins, structure)


@pytest.mark.parametrize("flag", ["--thickness", "--dsg-min"])
def test_a_flag_of_several_values_before_the_files_says_to_give_the_files_first(capsys, flag):
    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["refine", "dynamical", flag, "0.4", "a.ins", "d.cif_pets", "out"]
        )
    name = flag[2:].replace("-", "_")
    assert (
        capsys.readouterr()
        .err.splitlines()[-1]
        .endswith(
            f"argument {flag}: {name}=a.ins: not a number; the values of {flag} run up to the next "
            "flag, so give the input files and the run directory first"
        )
    )


def test_the_command_line_then_config_then_file_then_environment_then_settings_file(
    tmp_path, yaml_and_machine
):
    structure = yaml_and_machine
    spec = _resolved(tmp_path, structure)
    assert (spec["unit"], spec["charge"], spec["device"], spec["model"]) == (
        "molecule",
        2,
        "cuda:1",
        "file.pt",
    )
    assert [spec.origins[k] for k in ("unit", "charge", "device", "model", "multiplicity")] == [
        "yaml",
        "yaml",
        "environment",
        "config",
        "default",
    ]
    assert (spec["damping"], spec.origins["damping"]) == (1.0, "default")
    spec = _resolved(
        tmp_path,
        structure,
        "--charge",
        "4",
        config='unit = "cell"\ncharge = 3\ndevice = "cuda:3"\ncycles = 2\n',
    )
    assert (spec["unit"], spec["charge"], spec["device"], spec["cycles"]) == (
        "cell",
        4,
        "cuda:3",
        2,
    )
    assert {spec.origins[k] for k in ("unit", "charge", "device", "cycles")} == {"flag"}
    assert (spec["radiation"], spec.origins["radiation"]) == ("xray", "default")


def test_a_flag_given_once_per_value_replaces_the_list_of_the_config_file(tmp_path):
    (tmp_path / "run.toml").write_text('fragment = ["C1:0:1"]\n')
    config = ["--config", str(tmp_path / "run.toml")]
    for flags, fragment in (
        ([], ["C1:0:1"]),
        ([*config, "--fragment", "C2:0:1"], ["C2:0:1"]),
        (["--fragment", "C2:0:1", *config], ["C2:0:1"]),
        ([*config, "--fragment", "C2:0:1", "--fragment", "C3:0:1"], ["C2:0:1", "C3:0:1"]),
    ):
        args = build_parser().parse_args(
            ["refine", "kinematical", "m.ins", "run", *(flags or config)]
        )
        assert args.fragment == fragment, flags
