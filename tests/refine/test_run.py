"""``result.json``: one record for the engine, the dynamical and the SHELXL routes."""

import json
import logging
import multiprocessing
import os
import re
import shutil
from dataclasses import fields
from pathlib import Path

import numpy as np
import pytest
from _alanine import INS
from _dynamical_fixtures import CLI_FLAGS, write_cli_inputs
from helpers import DATA, engine_refine

from formfactory._cli.cli import build_parser, main
from formfactory._cli.run import input_files
from formfactory.core.errors import InputError
from formfactory.refine.refined import warn_displaced
from formfactory.refine.run import BACKUP, LOCK, Run, RunSummary, earlier_outputs
from formfactory.structure.shelx import parse_shelx

ENTRIES = {f.name for f in fields(RunSummary) if f.name != "details"}


def _tree(directory):
    # the lock file is empty, and Windows refuses to read it while a run holds it
    return {
        p: (b"" if p.name == LOCK else p.read_bytes()) if p.is_file() else None
        for p in directory.rglob("*")
    }


def _earlier_run(out):
    for name in ("result.json", "refined.res", "refined.cif", "notes.txt"):
        (out / name).write_text(f"earlier {name}")
    return _tree(out) | {out / LOCK: b""}


def _new_run(run):
    run.write("refined.res", "new")
    (run.dir / "sub").mkdir()
    run.write("sub/more.rests", "new")
    run.save(RunSummary(ff="iam"))


def test_the_outputs_of_an_earlier_run_are_those_of_a_directory_with_its_result(tmp_path):
    for name in ("input.ins", "refined.cif", "notes.txt"):
        (tmp_path / name).write_text("mine")
    assert earlier_outputs(tmp_path) == []
    (tmp_path / "result.json").write_text("{}")
    assert earlier_outputs(tmp_path, keep=[tmp_path / "input.ins"]) == [
        tmp_path / "result.json",
        tmp_path / "refined.cif",
    ]


def test_the_outputs_of_an_earlier_run_include_the_tables_of_every_round_of_a_dynamical_run(
    tmp_path,
):
    for name in ("result.json", "table.tsc", "table_1.tsc", "table_2.tsc", "m.tsc"):
        (tmp_path / name).write_text("{}")
    assert sorted(p.name for p in earlier_outputs(tmp_path)) == [
        "result.json",
        "table.tsc",
        "table_1.tsc",
        "table_2.tsc",
    ]


def test_a_run_moves_its_files_into_its_directory_once_it_has_saved(tmp_path):
    before = _earlier_run(tmp_path)
    killed = tmp_path / ".formfactory-run-killed"
    killed.mkdir()
    (killed / "refined.res").write_text("killed")
    with pytest.raises(KeyboardInterrupt), Run(tmp_path, "cpu", False) as run:
        run.write("refined.res", "stopped")
        raise KeyboardInterrupt
    assert _tree(tmp_path) == before
    with Run(tmp_path, "cpu", False) as run:
        _new_run(run)
    assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
        LOCK,
        "notes.txt",
        "refined.res",
        "result.json",
        "sub",
        "sub/more.rests",
    ]
    assert (tmp_path / "notes.txt").read_text() == "earlier notes.txt"
    assert (tmp_path / "refined.res").read_text() == "new"
    assert RunSummary.read(tmp_path / "result.json").ff == "iam"


@pytest.mark.parametrize("k", range(1, 7))
def test_a_run_that_fails_to_move_a_file_leaves_its_directory_as_it_was(tmp_path, monkeypatch, k):
    _earlier_run(tmp_path)
    moves, replace = [], Path.replace

    def failing(self, target):
        moves.append(target)
        if len(moves) == k:
            raise OSError("disk full")
        return replace(self, target)

    with pytest.raises(OSError, match="disk full"), Run(tmp_path, "cpu", False) as run:
        before = {p: b for p, b in _tree(tmp_path).items() if not p.is_relative_to(run.dir)}
        monkeypatch.setattr(Path, "replace", failing)
        _new_run(run)
    assert _tree(tmp_path) == before


def _killed_while_it_publishes(run, k):
    def kill(*args):
        os._exit(9)

    if k is None:
        shutil.rmtree = kill
    else:
        moves, replace = [], Path.replace
        Path.replace = lambda self, target: (
            kill() if moves.append(target) or len(moves) == k else replace(self, target)
        )
    with run:
        _new_run(run)


@pytest.mark.parametrize("k", [*range(1, 7), None])
def test_the_next_run_restores_the_earlier_run_of_one_killed_while_it_moved_its_files_in(
    tmp_path, k
):
    earlier = _earlier_run(tmp_path)
    run = Run(tmp_path, "cpu", False)
    killed = multiprocessing.get_context("spawn").Process(
        target=_killed_while_it_publishes, args=(run, k)
    )
    killed.start()
    killed.join(timeout=120)
    assert killed.exitcode == 9
    assert [p for p in tmp_path.iterdir() if p.name.startswith(BACKUP)]
    with Run(tmp_path, "cpu", False):
        pass
    if k is not None:
        assert _tree(tmp_path) == earlier
    else:
        assert sorted(p.relative_to(tmp_path).as_posix() for p in tmp_path.rglob("*")) == [
            LOCK,
            "notes.txt",
            "refined.res",
            "result.json",
            "sub",
            "sub/more.rests",
        ]
        assert RunSummary.read(tmp_path / "result.json").ff == "iam"


def test_a_second_run_cannot_open_a_directory_that_a_run_holds(tmp_path):
    with Run(tmp_path, "cpu", False) as first:
        with (
            pytest.raises(
                InputError, match=f"another run is writing into {re.escape(str(tmp_path))}"
            ),
            Run(tmp_path, "cpu", False),
        ):
            pass
        first.write("refined.res", "first")
        first.save(RunSummary(ff="iam"))
    assert sorted(p.name for p in tmp_path.iterdir()) == [LOCK, "refined.res", "result.json"]
    with Run(tmp_path, "cpu", False) as again:
        assert again.dir.is_dir()


@pytest.mark.parametrize(
    "command, files",
    [
        (
            ["kinematical", "m.ins", "m.hkl", "run"],
            ["--config", "c.toml", "--table", "t.tsc", "--free-file", "free.npy", "--fab", "m.fab"],
        ),
        (
            ["dynamical", "m.ins", "d.cif_pets", "e.cif_pets", "run"],
            [
                "--table",
                "t.tsc",
                "--jana-m42",
                "x.m42",
                "--jana-m50",
                "x.m50",
                "--jana-m90",
                "x.m90",
            ],
        ),
    ],
)
def test_every_file_a_refine_command_names_is_an_input_of_its_run(
    tmp_path, monkeypatch, command, files
):
    monkeypatch.chdir(tmp_path)
    (tmp_path / "m.ins").write_text(INS)
    (tmp_path / "c.toml").write_text("")
    args = build_parser().parse_args(["refine", *command, *files])
    beside = ["m.formfactory.yaml", "m.formfactory.yml"] + (
        ["hkl.npy"] if "--free-file" in files else []
    )
    expected = [name for name in command if "." in name] + files[1::2] + beside
    assert sorted(map(str, input_files(args))) == sorted(expected)


def test_a_summary_reads_back_what_it_wrote(tmp_path):
    summary = RunSummary(
        ff="iam",
        R1=0.04,
        n_refl=9,
        seconds={"total": 1.5},
        details={"history": [1, 2], "exti": 0.1},
    )
    summary.write(tmp_path / "result.json")
    stored = json.loads((tmp_path / "result.json").read_text())
    assert stored["history"] == [1, 2] and stored["R1"] == 0.04 and "details" not in stored
    assert RunSummary.read(tmp_path / "result.json") == summary
    assert summary.brief("exti") == {
        "R1": 0.04,
        "R1_all": None,
        "wR2": None,
        "goof": None,
        "R1_free": None,
        "wR2_free": None,
        "n_refl": 9,
        "ff": "iam",
        "exti": 0.1,
    }


def test_a_summary_is_written_through_a_temporary_file_of_the_same_folder(tmp_path, monkeypatch):
    moves, real = [], os.replace

    def replace(source, target):
        moves.append((source, target, json.loads(open(source).read())["R1"]))
        real(source, target)

    monkeypatch.setattr(os, "replace", replace)
    RunSummary(ff="iam", R1=0.04).write(tmp_path / "result.json")
    [(source, target, r1)] = moves
    assert os.path.dirname(source) == str(tmp_path) and target == tmp_path / "result.json"
    assert r1 == 0.04
    assert [f.name for f in tmp_path.iterdir()] == ["result.json"]


def test_a_summary_has_the_permissions_of_the_other_files_of_the_run(tmp_path):
    RunSummary(ff="iam").write(tmp_path / "result.json")
    (tmp_path / "refined.res").write_text("")
    modes = {f.name: f.stat().st_mode for f in tmp_path.iterdir()}
    assert modes["result.json"] == modes["refined.res"]


def test_the_command_writes_result_json_once_with_the_digests_of_its_inputs(tmp_path, monkeypatch):
    written = []
    write = RunSummary.write
    monkeypatch.setattr(
        RunSummary,
        "write",
        lambda self, path: (
            written.append((os.path.basename(path), self.inputs is not None)) or write(self, path)
        ),
    )
    out, result = engine_refine(tmp_path, "--ff", "iam")
    assert written == [("result.json", True)]
    assert set(result["inputs"]) == {str(DATA / "m.ins"), str(DATA / "m08.hkl")}


def test_the_engine_writes_result_json_after_the_cif(tmp_path, monkeypatch):
    out = tmp_path / "run"
    seen = []

    def killed(path, *args, **kwargs):
        seen.append((out / "result.json").exists())
        raise KeyboardInterrupt

    monkeypatch.setattr("formfactory.refine.engine.workflow.write_cif", killed)
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--ff", "iam")
    assert stop.value.code == 130
    assert seen == [False]
    assert not (out / "result.json").exists()


def test_every_route_writes_the_same_entries(tmp_path):
    engine, _ = engine_refine(tmp_path / "engine", "--ff", "iam")
    inputs = write_cli_inputs(tmp_path)
    dynamical = tmp_path / "dynamical"
    main(
        [
            "refine",
            "dynamical",
            str(inputs[0]),
            str(inputs[1]),
            str(dynamical),
            *CLI_FLAGS,
            "--ff",
            "iam",
        ]
    )
    for run in (engine, dynamical):
        stored = json.loads((run / "result.json").read_text())
        assert ENTRIES <= stored.keys(), run.name
        assert stored["R1"] == RunSummary.read(run / "result.json").R1
    assert json.loads((dynamical / "result.json").read_text())["wR2"] is None


def test_a_fold_with_no_observed_reflection_is_written_as_null(tmp_path):
    ins, data = write_cli_inputs(tmp_path)
    lines = data.read_text().splitlines(keepends=True)
    for n, t in enumerate(line.split() for line in lines):
        if len(t) == 6 and t[:3] in (["1", "0", "0"], ["1", "1", "0"]):
            lines[n] = f"  {' '.join(t[:3])} {t[4]} {t[4]} {t[5]}\n"  # I = sigma
    data.write_text("".join(lines))
    out = tmp_path / "run"
    command = ["refine", "dynamical", str(ins), str(data), str(out), *CLI_FLAGS, "--ff", "iam"]
    main([*command, "--folds", "2"])

    def refuse(constant):
        raise ValueError(constant)

    result = json.loads((out / "result.json").read_text(), parse_constant=refuse)
    undefined = {"Robs": None, "wRobs": None, "wRIobs": None, "n_obs": 0}
    per_fold = result["folds"]["per_fold"]
    assert per_fold["0"]["free"].items() >= undefined.items()
    assert per_fold["1"]["work"].items() >= undefined.items()
    assert per_fold["0"]["free"]["n_all"] == 5
    assert result["free"]["n_obs"] == 4 and result["R1_free"] == result["free"]["Robs"] > 0


def test_every_route_records_the_same_provenance(tmp_path, tiny_model, monkeypatch):
    import formfactory.refine.dynamical.workflow as workflow
    from formfactory.core.provenance import file_sha256
    from formfactory.formfactors.scattering.iam import iam_form_factors

    def table_stub(model, spec, run, structure, density, name="table.tsc", stem=""):
        model.scattering = iam_form_factors(structure, anomalous=False)
        return name

    monkeypatch.setattr(workflow, "set_form_factors", table_stub)
    engine, _ = engine_refine(tmp_path / "engine", "--ff", "iam")
    inputs = write_cli_inputs(tmp_path)
    dynamical = tmp_path / "dynamical"
    main(
        [
            "refine",
            "dynamical",
            str(inputs[0]),
            str(inputs[1]),
            str(dynamical),
            *CLI_FLAGS,
            "--ff",
            "ml",
            "--model",
            str(tiny_model),
        ]
    )
    kinematical, bloch = (
        json.loads((run / "result.json").read_text())["provenance"] for run in (engine, dynamical)
    )
    assert bloch["model"] == {"path": str(tiny_model), "sha256": file_sha256(str(tiny_model))}
    assert bloch.keys() == kinematical.keys() | {"model", "settings"}
    assert kinematical["world_size"] == bloch["world_size"] == 1
    assert kinematical["cwd"] == bloch["cwd"] == os.getcwd()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"diff": "0" * 64}, "the uncommitted changes to the formfactory source"),
        ({"commit": "0" * 40}, "the formfactory commit"),
        (None, None),
    ],
)
def test_a_result_is_reused_only_by_the_same_formfactory_code(
    tmp_path, monkeypatch, change, message
):
    from formfactory.core import provenance

    recorded: dict = {"version": "1.0"}  # an installed wheel, which has no git record
    if change is not None:  # a git checkout
        recorded["git"] = {"commit": "1" * 40, "dirty": False, "diff": ""}
    monkeypatch.setattr(provenance, "package_info", lambda: recorded)
    out, first = engine_refine(tmp_path, "--ff", "iam")
    assert first["provenance"]["formfactory"] == recorded
    stamp = (out / "result.json").stat().st_mtime_ns
    if change is not None:
        changed = {"version": "1.0", "git": recorded["git"] | change}
        monkeypatch.setattr(provenance, "package_info", lambda: changed)
        with pytest.raises(SystemExit, match=f"differs in: {message}"):
            engine_refine(tmp_path, "--ff", "iam")
    else:
        engine_refine(tmp_path, "--ff", "iam")
    assert (out / "result.json").stat().st_mtime_ns == stamp


def test_a_run_that_stopped_leaves_no_file_for_the_next(tmp_path, monkeypatch):
    out = tmp_path / "run"

    def killed(path, *args, **kwargs):
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr("formfactory.refine.engine.workflow.write_cif", killed)
        with pytest.raises(SystemExit):
            engine_refine(tmp_path, "--ff", "iam")
    assert [p.name for p in out.iterdir()] == [LOCK]
    engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    assert (out / "result.json").is_file() and not (out / "coefficients.npz").exists()


@pytest.mark.full
def test_a_run_compares_its_end_with_its_input_across_har_iterations(
    tmp_path, tiny_model, monkeypatch
):
    from formfactory.refine.engine import workflow
    from formfactory.structure.shelx import read_shelx

    seen = []
    monkeypatch.setattr(workflow, "warn_displaced", lambda structure, delta: seen.append(delta))
    out, _ = engine_refine(
        tmp_path,
        "--model",
        str(tiny_model),
        "--lmax",
        "4",
        "--har-iterations",
        "2",
        "--convergence",
        "none",
    )
    [delta] = seen
    start, end = read_shelx(DATA / "m.ins").frac, read_shelx(out / "refined.res").frac
    assert delta.shape == start.shape and np.abs(delta).max() > 1e-6
    np.testing.assert_allclose(delta, end - start, atol=1e-5)


@pytest.mark.parametrize("route", ["engine", "dynamical"])
def test_a_route_records_the_source_of_each_machine_setting(tmp_path, monkeypatch, route):
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("FORMFACTORY_DEVICE", raising=False)
    main(["configure", "--device", "cpu"])
    inputs = write_cli_inputs(tmp_path)
    command = {
        "engine": [
            "refine",
            "kinematical",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            "{out}",
            "--ff",
            "iam",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "2",
        ],
        "dynamical": [
            "refine",
            "dynamical",
            str(inputs[0]),
            str(inputs[1]),
            "{out}",
            *CLI_FLAGS[2:],
            "--ff",
            "iam",
        ],
    }[route]

    def source(name, *flags):
        out = tmp_path / name
        main([str(out) if part == "{out}" else part for part in command] + list(flags))
        settings = json.loads((out / "result.json").read_text())["options"]["settings"]
        return settings["device"], settings["sources"]["device"]

    assert source("config") == ("cpu", "config")
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    assert source("environment") == ("cpu", "environment")
    assert source("flag", "--device", "cpu") == ("cpu", "flag")


def test_an_atom_that_moved_more_than_5_angstrom_is_named_in_one_warning(caplog):
    structure = parse_shelx(INS)
    delta = np.zeros((4, 3))
    delta[1, 0] = 7.0  # 41 Å along a
    delta[0, 1] = 0.3  # 3.7 Å along b
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        assert warn_displaced(structure, delta) == ["N1"]
    [record] = caplog.records
    assert "N1 (41.5 Å)" in record.message and "O1" not in record.message
    caplog.clear()
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        assert warn_displaced(structure, np.zeros((4, 3))) == []
    assert not caplog.records
