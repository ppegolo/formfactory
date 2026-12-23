"""The command line: the command tree, the flag defaults and the model download."""

import json
import re
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from formfactory._cli.cli import build_parser, main
from formfactory.refine import options
from formfactory.refine.options import resolve


@pytest.mark.parametrize("gpu", [True, False])
def test_every_command_defaults_to_the_gpu_when_one_is_available(monkeypatch, gpu):
    import torch

    from formfactory.core.device import parse_device
    from formfactory.core.settings import machine_settings

    monkeypatch.setattr(torch.cuda, "is_available", lambda: gpu)
    monkeypatch.delenv("FORMFACTORY_DEVICE", raising=False)
    parser = build_parser()
    commands = {
        "refine": ["refine", "kinematical", "m.ins", "m.hkl", "run", "--ff", "iam"],
        "dynamical": ["refine", "dynamical", "m.ins", "d.cif_pets", "run"],
        "tsc": ["tsc", "m.ins", "m.hkl", "m.tsc"],
        "fab": ["fab", "g"],
    }
    devices = {
        name: parse_device(machine_settings(vars(parser.parse_args(argv)))["device"][0])
        for name, argv in commands.items()
    }
    assert devices == dict.fromkeys(commands, "cuda" if gpu else "cpu")


def test_help_shows_defaults_and_hides_internal_flags(capsys):
    with pytest.raises(SystemExit):
        main(["refine", "kinematical", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "random seed of the --free-fraction selection (default: 0)" in text
    assert "auto: cuda if a GPU is available, else cpu (default: auto)" in text
    assert "--lmax" not in text


def test_fetch_model_downloads_and_prints_path_size_and_digest(tmp_path, hub, capsys):
    import hashlib

    main(["fetch-model", "--to", str(tmp_path / "models")])
    digest = hashlib.sha256(b"weights").hexdigest()
    assert capsys.readouterr().out == f"{hub.cached} (0 MB, sha256 {digest})\n"
    assert hub.calls == [False] and hub.local_dirs == [str(tmp_path / "models")]


@pytest.mark.parametrize(
    "command, message",
    [
        (
            ["fetch-model", "nope"],
            "formfactory fetch-model: density model nope does not exist and is not a model name "
            "(pet-rho-omol-l)",
        ),
        (
            ["tsc", "m.ins", "m08.hkl", "m.tsc", "--model", "nope.pt", "--device", "cpu"],
            "formfactory tsc: density model nope.pt does not exist and is not a model name "
            "(pet-rho-omol-l)",
        ),
        (
            ["refine", "map", "nowhere"],
            f"formfactory refine map: no {Path('nowhere') / 'coefficients.npz'} "
            "(engine runs write it with --maps)",
        ),
        (
            ["configure", "--model", "nope.pt"],
            "formfactory configure: --model nope.pt: no such file",
        ),
    ],
)
def test_a_failure_of_the_input_ends_any_command_with_one_line_naming_it(
    command, message, monkeypatch
):
    from helpers import DATA

    monkeypatch.chdir(DATA)
    with pytest.raises(SystemExit) as stop:
        main(command)
    assert str(stop.value) == message


def test_the_table_refuses_an_hklf_matrix_that_is_not_numbers(tmp_path):
    from helpers import DATA

    text = (DATA / "m.ins").read_text().replace("HKLF 4", "HKLF 4 1 a 0 0 0 1 0 0 0 1")
    (tmp_path / "m.ins").write_text(text)
    with pytest.raises(SystemExit) as stop:
        main(["tsc", str(tmp_path / "m.ins"), str(DATA / "m08.hkl"), str(tmp_path / "m.tsc")])
    assert str(stop.value) == (
        "formfactory tsc: the HKLF instruction has a field that is not a number"
    )


def test_the_commands_take_positional_outputs_and_leave_machine_settings_unset():
    parser = build_parser()
    args = parser.parse_args(["tsc", "olex2.cif", "m.tscb"])
    assert (args.hkl, args.output) == (None, Path("m.tscb"))
    args = parser.parse_args(["refine", "kinematical", "m.ins", "m.hkl", "run"])
    spec = resolve(
        "refine kinematical", {n: getattr(args, n) for n in options.COMMANDS["refine kinematical"]}
    )
    assert (spec["ff"], spec["har_iterations"]) == ("ml", None)
    assert (args.radiation, args.partition, args.model, args.device) == (None,) * 4


def test_building_the_parser_does_not_import_torch():
    code = (
        "import sys\n"
        "from formfactory._cli.cli import build_parser\n"
        "build_parser()\n"
        "print(sorted(m for m in sys.modules if m == 'torch' or "
        "m.startswith(('formfactory.refine.engine', 'formfactory.refine.dynamical'))))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert "'torch'" not in out.stdout


COMMANDS = [
    ["fab"],
    ["tsc"],
    ["configure"],
    ["fetch-model"],
    ["refine"],
    ["refine", "kinematical"],
    ["refine", "dynamical"],
    ["refine", "prepare"],
    ["refine", "prepare", "cif"],
    ["refine", "report"],
    ["refine", "map"],
]


def test_help_shows_no_empty_or_boolean_defaults(capsys):
    for command in COMMANDS:
        with pytest.raises(SystemExit) as stop:
            main([*command, "--help"])
        assert stop.value.code == 0
        text = " ".join(capsys.readouterr().out.split())
        for default in ("[]", "True", "False", "None"):
            assert f"(default: {default})" not in text, command


def test_engine_without_a_subcommand_says_which_there_are(capsys):
    with pytest.raises(SystemExit) as stop:
        main(["refine"])
    assert stop.value.code == 2
    err = capsys.readouterr().err
    assert "a subcommand is required: kinematical, dynamical, prepare, report, map" in err
    assert "required: engine" not in err


def test_the_top_level_help_names_the_three_tasks(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    out = capsys.readouterr().out
    assert "formfactory fab NAME" in out and "formfactory tsc STRUCTURE OUT" in out
    assert "formfactory refine kinematical" in out


def test_version_prints_the_package_version_and_commit(capsys):
    from formfactory import __version__

    with pytest.raises(SystemExit) as stop:
        main(["--version"])
    assert stop.value.code == 0
    assert re.fullmatch(
        rf"formfactory {re.escape(__version__)}( \(\w{{8}}(\+dirty)?\))?\n", capsys.readouterr().out
    )


def test_the_package_runs_as_a_module():
    done = subprocess.run(
        [sys.executable, "-m", "formfactory", "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    assert re.fullmatch(r"formfactory \S+( \(\w{8}(\+dirty)?\))?\n", done.stdout)


def test_the_peak_cuda_memory_of_a_command_is_written_where_the_environment_asks(
    tmp_path, monkeypatch
):
    import torch

    args = SimpleNamespace(command="noop", handler=lambda args, argv: None)
    monkeypatch.setattr(
        "formfactory._cli.cli.build_parser", lambda: SimpleNamespace(parse_args=lambda argv: args)
    )
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "max_memory_allocated", lambda: 3)
    monkeypatch.setattr(torch.cuda, "max_memory_reserved", lambda: 7)
    monkeypatch.setenv("FORMFACTORY_PEAK_MEMORY", str(tmp_path / "peak.json"))
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: False)
    main([])
    assert not (tmp_path / "peak.json").exists()
    monkeypatch.setattr(torch.cuda, "is_initialized", lambda: True)
    main([])
    assert json.loads((tmp_path / "peak.json").read_text()) == {
        "max_memory_allocated": 3,
        "max_memory_reserved": 7,
    }


def test_out_of_memory_on_the_gpu_is_one_message(tmp_path, monkeypatch):
    import torch

    import formfactory._cli.tsc as tables

    def exhausted(args, argv):
        raise torch.OutOfMemoryError("CUDA out of memory")

    monkeypatch.delenv("FORMFACTORY_DEBUG", raising=False)
    monkeypatch.setattr(tables, "_run", exhausted)
    with pytest.raises(
        SystemExit,
        match=r"^formfactory tsc: out of memory on the GPU; use the "
        r"CPU \(--device cpu\)$",
    ):
        main(["tsc", "m.ins", "m.hkl", str(tmp_path / "m.tsc")])


@pytest.mark.parametrize("debug", [False, True])
def test_an_unexpected_error_is_one_line_unless_debugging(monkeypatch, debug):
    import formfactory._cli.fab as fab

    def failing(args, argv):
        raise ValueError("bad value\nsecond line")

    monkeypatch.setattr(fab, "_run_fab", failing)
    monkeypatch.setenv("FORMFACTORY_DEBUG", "1" if debug else "")
    with pytest.raises(
        ValueError if debug else SystemExit,
        match=r"^bad value"
        if debug
        else r"^formfactory fab: ValueError: bad value "
        r"\(FORMFACTORY_DEBUG=1 for the traceback\)$",
    ):
        main(["fab", "g"])


def test_ctrl_c_is_one_line_on_what_is_on_disk_and_status_130(monkeypatch, capsys):
    import formfactory._cli.fab as fab

    def interrupted(args, argv):
        raise KeyboardInterrupt

    monkeypatch.setattr(fab, "_run_fab", interrupted)
    with pytest.raises(SystemExit) as stop:
        main(["fab", "g"])
    assert stop.value.code == 130
    assert capsys.readouterr().err == (
        "formfactory fab: interrupted; g.ins is complete, and the same command starts again from "
        "it\n"
    )


def test_the_help_of_configure_says_what_a_bare_call_does(capsys):
    with pytest.raises(SystemExit):
        main(["--help"])
    top = " ".join(capsys.readouterr().out.split())
    assert (
        "configure first-run setup: find SHELXL, download the density model and write this "
        "machine's settings"
    ) in top
    with pytest.raises(SystemExit):
        main(["configure", "--help"])
    text = " ".join(capsys.readouterr().out.split())
    assert "Without options: find SHELXL" in text and "An option stores that setting" in text


def test_tsc_help_lists_the_structure_settings_with_an_example_file(capsys, tmp_path):
    from formfactory._cli.parser import _EXAMPLE
    from formfactory.core.settings import KEYS, read_settings, structure_keys

    with pytest.raises(SystemExit):
        main(["tsc", "--help"])
    out = capsys.readouterr().out
    text = " ".join(out.split())
    for name in structure_keys():
        assert f" {name}: " in text and " ".join(KEYS[name].help.split()) in text
    assert "radiation: auto, xray or electron (default: auto);" in text
    assert "multiplicity: an integer (default: 1);" in text
    assert _EXAMPLE in out
    (tmp_path / "t.formfactory.yaml").write_text(_EXAMPLE)
    assert read_settings(tmp_path / "t.ins") == {
        "radiation": "electron",
        "fragment": ["FE_54~1:-1:6"],
    }


@pytest.mark.parametrize(
    "command",
    [
        ["--help"],
        ["tsc", "--help"],
        ["configure", "--help"],
        ["fab", "--help"],
        ["refine", "kinematical", "--help"],
    ],
)
def test_the_help_fits_an_80_column_terminal(capsys, monkeypatch, command):
    monkeypatch.setenv("COLUMNS", "80")
    with pytest.raises(SystemExit):
        main(command)
    assert max(len(line) for line in capsys.readouterr().out.splitlines()) <= 80


def test_tsc_lists_distributed_in_a_group_of_its_own(capsys):
    with pytest.raises(SystemExit):
        main(["tsc", "--help"])
    out = capsys.readouterr().out
    assert re.search(r"several GPUs \(experimental\):\n  --distributed ", out)


@pytest.mark.parametrize(
    "argv, message",
    [
        (
            ["tsc", "g", "out.tsc"],
            "argument structure: g is not a structure file: give NAME.ins, NAME.res or NAME.cif",
        ),
        (
            ["tsc", "g.ins", "out.txt"],
            "argument output: out.txt: a table is a .tsc (text) or a .tscb (binary) file",
        ),
    ],
)
def test_tsc_refuses_a_structure_or_table_name_of_another_kind(capsys, argv, message):
    with pytest.raises(SystemExit) as stop:
        main(argv)
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == f"formfactory tsc: error: {message}"


def test_the_package_lists_its_public_names():
    import formfactory

    assert dir(formfactory) == sorted(formfactory.__all__)
    assert "write_ml_tsc" in dir(formfactory) and "import_module" not in dir(formfactory)
