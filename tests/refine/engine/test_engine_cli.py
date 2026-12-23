"""``formfactory refine kinematical``: run directory, TOML configuration, flag precedence, --json,
provenance."""

import hashlib
import json
import logging
import os
import re
from pathlib import Path

import numpy as np
import pytest
import torch
from helpers import DATA, engine_refine, olex2_cif, run_distributed

from formfactory import __version__
from formfactory._cli.cli import main
from formfactory.core.errors import InputError
from formfactory.refine.compatibility import check
from formfactory.refine.options import K, resolve
from formfactory.refine.run import LOCK, Run
from formfactory.structure.shelx import read_shelx


def test_the_log_gives_the_agreement_in_percent_and_where_the_run_was_written(tmp_path, caplog):
    with caplog.at_level(logging.INFO, logger="formfactory.refine.engine.workflow"):
        out, result = engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    lines = [r.getMessage() for r in caplog.records]
    assert "0 atoms on special positions" in lines
    assert (
        f"start: R1 {100 * result['R1_start']:.2f} %, wR2 {100 * result['wR2_start']:.2f} %"
        in lines
    )
    assert (
        f"final, with the weights updated after the last cycle: R1 {100 * result['R1']:.2f} "
        f"%, wR2 {100 * result['wR2']:.2f} %, GooF {result['goof']:.3f}"
    ) in lines
    written = next(line for line in lines if line.startswith(f"wrote {out} in "))
    assert written.split(": ")[1] == (
        "geometry.json, refined.cif, refined.fcf, refined.npz, "
        "refined.res, reflections.npz, result.json"
    )


def test_engine_writes_the_run_directory_with_provenance(iam_run):
    out, result = iam_run
    assert (out / "refined.res").exists() and (out / "refined.npz").exists()
    assert result["provenance"]["formfactory"]["version"] == __version__


def test_config_file_with_flags_taking_precedence(tmp_path, capsys):
    config = tmp_path / "run.toml"
    config.write_text("ff = \"table\"\ntable = '%s'\ncycles = 7\n" % (DATA / "ml08.tscb"))
    out, result = engine_refine(tmp_path, "--config", str(config), "--json")
    assert result["ff"] == "table" and result["options"]["table"].endswith("ml08.tscb")
    assert result["options"]["cycles"] == 1  # the flag overrides the file
    summary = json.loads(capsys.readouterr().out.strip().splitlines()[-1])
    assert summary["R1"] == result["R1"] and summary["ff"] == "table"


def test_finished_run_is_not_repeated_without_force(tmp_path):
    out, first = engine_refine(tmp_path, "--ff", "iam")
    stamp = (out / "result.json").stat().st_mtime_ns
    engine_refine(tmp_path, "--ff", "iam")
    assert (out / "result.json").stat().st_mtime_ns == stamp
    engine_refine(tmp_path, "--ff", "iam", "--force")
    assert (out / "result.json").stat().st_mtime_ns != stamp


def test_force_leaves_only_the_files_of_the_new_run(tmp_path):
    out, _ = engine_refine(tmp_path, "--ff", "iam", "--maps", "on")
    assert (out / "peaks.json").exists()
    engine_refine(tmp_path, "--ff", "iam", "--maps", "off", "--force")
    assert not [
        p.name
        for p in out.iterdir()
        if p.name in ("peaks.json", "coefficients.npz", "residual.cube", "fo.cube")
    ]
    assert (out / "result.json").exists()


def test_force_keeps_the_earlier_run_when_the_new_one_is_refused(tmp_path):
    out, _ = engine_refine(tmp_path, "--ff", "iam")
    with pytest.raises(SystemExit, match="--ff table needs --table"):
        engine_refine(tmp_path, "--ff", "table", "--force")
    assert (out / "result.json").exists() and (out / "refined.res").exists()


def test_force_keeps_the_earlier_run_until_the_new_one_has_finished(tmp_path):
    out, _ = engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    before = {p.name: p.read_bytes() for p in out.iterdir()}
    np.save(tmp_path / "free.npy", np.zeros(3, dtype=bool))
    with pytest.raises(SystemExit, match="free.npy: needs hkl.npy"):
        engine_refine(tmp_path, "--ff", "iam", "--force", "--free-file", str(tmp_path / "free.npy"))
    assert {p.name: p.read_bytes() for p in out.iterdir()} == before
    engine_refine(tmp_path, "--ff", "iam", "--maps", "off", "--force")
    assert sorted(p.name for p in out.iterdir()) == sorted(before)


def test_a_run_changes_no_other_file_of_its_directory(tmp_path):
    out = tmp_path / "run"
    (out / "earlier_run").mkdir(parents=True)
    mine = {out / "earlier_run" / "notes.txt": b"notes", out / "notes.txt": b"more notes"}
    for path, text in mine.items():
        path.write_bytes(text)
    engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    written = sorted(p.name for p in out.iterdir() if p.name not in ("earlier_run", "notes.txt"))
    engine_refine(tmp_path, "--ff", "iam", "--maps", "off", "--force")
    assert {path: path.read_bytes() for path in mine} == mine
    assert sorted(p.name for p in out.iterdir()) == sorted([*written, "earlier_run", "notes.txt"])


def test_a_run_killed_before_its_result_is_neither_reused_nor_kept(tmp_path):
    out = tmp_path / "run"
    killed = out / ".formfactory-run-killed"
    killed.mkdir(parents=True)
    for name in ("unfinished", "result.json", "refined.res"):
        (killed / name).write_text("{}")
    _, result = engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    assert result["ff"] == "iam" and not killed.exists()
    assert [p.name for p in out.iterdir() if p.name.startswith(".")] == [LOCK]


def test_a_failed_rerun_leaves_the_earlier_run_and_its_includes_as_they_were(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    ins.write_text((DATA / "m.ins").read_text().replace("FVAR", "+gly.rests\nFVAR", 1))
    (tmp_path / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n+more.rests\n")
    (tmp_path / "more.rests").write_text("DFIX 1.40 0.01 C7 C10\n")
    flags = ["--device", "cpu", "--solvent", "none", "--cycles", "1", "--ff", "iam"]
    main(["refine", "kinematical", str(ins), str(DATA / "m08.hkl"), str(out), *flags])
    before = {p: p.read_bytes() if p.is_file() else None for p in out.rglob("*")}
    assert {"gly.rests", "more.rests"} <= {p.name for p in before}
    (tmp_path / "gly.rests").write_text("DFIX 1.55 0.01 O1 C10\n+more.rests\n")
    (tmp_path / "more.rests").write_text("DFIX 1.60 0.01 C7 C10\n")
    np.save(tmp_path / "free.npy", np.zeros(3, dtype=bool))
    free = ["--force", "--free-file", str(tmp_path / "free.npy")]
    with pytest.raises(SystemExit, match="free.npy: needs hkl.npy"):
        main(["refine", "kinematical", str(ins), str(DATA / "m08.hkl"), str(out), *flags, *free])
    assert {p: p.read_bytes() if p.is_file() else None for p in out.rglob("*")} == before


def test_a_run_directory_holds_the_files_its_res_includes(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    ins.write_text((DATA / "m.ins").read_text().replace("FVAR", "+gly.rests\nFVAR", 1))
    (tmp_path / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    main(
        ["refine", "kinematical", str(ins), str(DATA / "m08.hkl"), str(out)]
        + ["--device", "cpu", "--solvent", "none", "--cycles", "1", "--ff", "iam"]
    )
    assert "+gly.rests" in (out / "refined.res").read_text().splitlines()
    assert (out / "gly.rests").read_text() == "DFIX 1.25 0.01 O1 C10\n"
    included = [c.tokens for c in read_shelx(out / "refined.res").undecoded if c.included]
    assert included == [("DFIX", "1.25", "0.01", "O1", "C10")]


def _refine_with_includes(ins, out, *flags):
    main(
        ["refine", "kinematical", str(ins), str(DATA / "m08.hkl"), str(out)]
        + ["--device", "cpu", "--solvent", "none", "--cycles", "1", "--ff", "iam", *flags]
    )


def _includes(path, line):
    path.write_text((DATA / "m.ins").read_text().replace("FVAR", f"{line}\nFVAR", 1))


def _tree(directory):
    return {p: p.read_bytes() if p.is_file() else None for p in directory.rglob("*")}


def test_an_include_outside_the_directory_of_the_ins_is_refused_before_anything_is_written(
    tmp_path,
):
    ins, out = tmp_path / "w" / "m.ins", tmp_path / "w" / "run"
    ins.parent.mkdir()
    (tmp_path / "common.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    _includes(ins, "+../common.rests")
    message = "includes ../common.rests, outside its directory; copy the file next to the .ins"
    with pytest.raises(SystemExit, match=message):
        _refine_with_includes(ins, out)
    assert not out.exists()
    _includes(ins, "")
    _refine_with_includes(ins, out)
    before = _tree(tmp_path)
    _includes(ins, "+../common.rests")
    with pytest.raises(SystemExit, match=message):
        _refine_with_includes(ins, out, "--force")
    assert _tree(tmp_path) == {**before, ins: ins.read_bytes()}


def test_a_file_of_the_run_directory_that_an_include_would_replace_is_refused(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    _includes(ins, "+gly.rests")
    (tmp_path / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    out.mkdir()
    (out / "gly.rests").write_bytes(b"my own restraints\n")
    name = re.escape(str(Path("run", "gly.rests")))
    message = f"{name} is not a file of an earlier run.*move it or choose another run"
    with pytest.raises(SystemExit, match=message):
        _refine_with_includes(ins, out)
    assert _tree(out) == {out / "gly.rests": b"my own restraints\n", out / LOCK: b""}


def test_a_file_where_an_include_copy_needs_a_directory_is_refused_before_the_run(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    _includes(ins, "")
    _refine_with_includes(ins, out)
    (out / "restraints").write_text("my notes\n")
    (tmp_path / "restraints").mkdir()
    (tmp_path / "restraints" / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    _includes(ins, "+restraints/gly.rests")
    before = _tree(out)
    name = re.escape(str(Path("run", "restraints")))
    message = f"{name} is a file where the run writes a directory; move it"
    with pytest.raises(SystemExit, match=message):
        _refine_with_includes(ins, out, "--force")
    assert _tree(out) == before


@pytest.mark.parametrize("force", [[], ["--force"]])
def test_a_first_run_refuses_to_replace_a_refined_res_of_no_run(tmp_path, force):
    out = tmp_path / "run"
    out.mkdir()
    (out / "refined.res").write_bytes(b"my model\n")
    name = re.escape(str(Path("run", "refined.res")))
    message = f"{name} is not a file of an earlier run; move it"
    with pytest.raises(SystemExit, match=message):
        engine_refine(tmp_path, "--ff", "iam", *force)
    assert _tree(out) == {out / "refined.res": b"my model\n", out / LOCK: b""}


def test_an_include_with_the_name_of_a_file_of_the_run_is_refused(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    _includes(ins, "+refined.res")
    (tmp_path / "refined.res").write_text("DFIX 1.25 0.01 O1 C10\n")
    message = "m.ins includes refined.res, the name of a file the run writes; rename the include"
    with pytest.raises(SystemExit, match=message):
        _refine_with_includes(ins, out)
    assert _tree(out) == {out / LOCK: b""}


def test_a_rerun_replaces_the_include_copy_of_the_earlier_run(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    _includes(ins, "+gly.rests")
    (tmp_path / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    _refine_with_includes(ins, out)
    (tmp_path / "gly.rests").write_text("DFIX 1.55 0.01 O1 C10\n")
    _refine_with_includes(ins, out, "--force")
    included = [c.tokens for c in read_shelx(out / "refined.res").undecoded if c.included]
    assert included == [("DFIX", "1.55", "0.01", "O1", "C10")]


def test_a_run_reads_the_includes_of_an_ins_in_its_directory_where_they_are(tmp_path):
    out = tmp_path / "run"
    out.mkdir()
    ins = out / "m.ins"
    _includes(ins, "+gly.rests")
    (out / "gly.rests").write_text("DFIX 1.25 0.01 O1 C10\n")
    before = (out / "gly.rests").stat()
    _refine_with_includes(ins, out)
    after = (out / "gly.rests").stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)
    included = [c.tokens for c in read_shelx(out / "refined.res").undecoded if c.included]
    assert included == [("DFIX", "1.25", "0.01", "O1", "C10")]


def test_reusing_a_result_names_what_changed_since_it_was_written(tmp_path):
    engine_refine(tmp_path, "--ff", "iam", "--maps", "on")
    with pytest.raises(
        SystemExit,
        match=r"differs in: --maps off \(new\), "
        r"--maps on \(no longer given\);",
    ):
        engine_refine(tmp_path, "--ff", "iam", "--maps", "off")


def test_a_result_of_other_arguments_is_refused_without_force(tmp_path):
    out, first = engine_refine(tmp_path, "--ff", "iam")
    stamp = (out / "result.json").stat().st_mtime_ns
    with pytest.raises(SystemExit, match=r"differs in: --maps off \(new\); --force.*overwrites"):
        engine_refine(tmp_path, "--ff", "iam", "--maps", "off")
    assert (out / "result.json").stat().st_mtime_ns == stamp
    _, again = engine_refine(tmp_path, "--ff", "iam", "--maps", "off", "--force")
    assert again["options"]["maps"] == "off"


def test_a_result_made_on_another_device_is_refused_without_force(tmp_path, monkeypatch):
    command = [
        "refine",
        "kinematical",
        str(DATA / "m.ins"),
        str(DATA / "m08.hkl"),
        str(tmp_path / "run"),
        "--solvent",
        "none",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--ff",
        "iam",
    ]
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    main(command)
    main(command)
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cuda:0")
    with pytest.raises(SystemExit, match=r"differs in: the device \(was cpu\)"):
        main(command)


def test_a_result_made_on_the_default_device_is_reused(tmp_path, monkeypatch):
    command = [
        "refine",
        "kinematical",
        str(DATA / "m.ins"),
        str(DATA / "m08.hkl"),
        str(tmp_path / "run"),
        "--solvent",
        "none",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--ff",
        "iam",
    ]
    monkeypatch.delenv("FORMFACTORY_DEVICE", raising=False)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    main(command)
    stamp = (tmp_path / "run" / "result.json").stat().st_mtime_ns
    main(command)
    assert (tmp_path / "run" / "result.json").stat().st_mtime_ns == stamp


def test_a_result_of_other_free_file_indices_is_refused_without_force(tmp_path):
    from formfactory.structure.shelx import read_hkl

    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    np.save(tmp_path / "hkl.npy", hkl)
    np.save(tmp_path / "free.npy", np.arange(len(hkl)) % 7 == 0)
    flags = ("--ff", "iam", "--free-file", str(tmp_path / "free.npy"))
    engine_refine(tmp_path, *flags)
    np.save(tmp_path / "hkl.npy", hkl[::-1])
    with pytest.raises(SystemExit, match=r"differs in: .*hkl\.npy \(content\)"):
        engine_refine(tmp_path, *flags)


def test_a_free_file_flagging_every_reflection_is_refused(tmp_path):
    from formfactory.structure.shelx import read_hkl

    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    np.save(tmp_path / "hkl.npy", hkl)
    np.save(tmp_path / "free.npy", np.ones(len(hkl), dtype=bool))
    with pytest.raises(
        SystemExit, match=r"free\.npy: all of the \d+ reflections are in the test set, none is left"
    ):
        engine_refine(tmp_path, "--ff", "iam", "--free-file", str(tmp_path / "free.npy"))


def test_a_result_of_other_input_content_is_refused_without_force(tmp_path):
    ins, hkl, out = tmp_path / "m.ins", tmp_path / "m.hkl", tmp_path / "run"
    ins.write_text((DATA / "m.ins").read_text())
    hkl.write_text((DATA / "m08.hkl").read_text())
    command = [
        "refine",
        "kinematical",
        str(ins),
        str(hkl),
        str(out),
        "--device",
        "cpu",
        "--solvent",
        "none",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--ff",
        "iam",
    ]
    main(command)
    stored = json.loads((out / "result.json").read_text())["inputs"]
    assert stored == {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in (ins, hkl)}
    main(command)
    hkl.write_text(hkl.read_text() + "\n")
    with pytest.raises(SystemExit, match=rf"differs in: {re.escape(str(hkl))} \(content\)"):
        main(command)
    main([*command, "--force"])
    main(command)


def test_a_result_of_other_structure_settings_is_refused_without_force(tmp_path):
    ins, out = tmp_path / "m.ins", tmp_path / "run"
    ins.write_text((DATA / "m.ins").read_text())
    command = [
        "refine",
        "kinematical",
        str(ins),
        str(DATA / "m08.hkl"),
        str(out),
        "--device",
        "cpu",
        "--solvent",
        "none",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--ff",
        "iam",
    ]
    main(command)
    main(command)
    settings = tmp_path / "m.formfactory.yml"
    settings.write_text("partition: ri\n")
    with pytest.raises(SystemExit, match=rf"differs in: {re.escape(str(settings))} \(content\)"):
        main(command)
    main([*command, "--force"])
    main(command)
    settings.write_text("partition: hirshfeld\n")
    with pytest.raises(SystemExit, match=rf"differs in: {re.escape(str(settings))} \(content\)"):
        main(command)


def test_a_result_of_another_included_file_or_table_is_refused_without_force(tmp_path):
    ins, hkl, out = tmp_path / "m.ins", tmp_path / "m.hkl", tmp_path / "run"
    rests, table = tmp_path / "gly.rests", tmp_path / "ml08.tscb"
    ins.write_text((DATA / "m.ins").read_text().replace("FVAR", "+gly.rests\nFVAR", 1))
    hkl.write_text((DATA / "m08.hkl").read_text())
    rests.write_text("DFIX 1.25 0.01 O1 C10\n")
    table.write_bytes((DATA / "ml08.tscb").read_bytes())
    command = [
        "refine",
        "kinematical",
        str(ins),
        str(hkl),
        str(out),
        "--device",
        "cpu",
        "--solvent",
        "none",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--ff",
        "table",
        "--table",
        str(table),
    ]
    main(command)
    stored = json.loads((out / "result.json").read_text())["inputs"]
    assert set(stored) == {str(p) for p in (ins, hkl, rests, table)}
    for path in (rests, table):
        path.write_bytes(path.read_bytes() + b"\n")
        with pytest.raises(SystemExit, match=rf"differs in: {re.escape(str(path))} \(content\)"):
            main(command)
        if path == rests:
            main([*command, "--force"])


def test_a_result_without_the_record_to_compare_is_refused_without_force(tmp_path):
    out, result = engine_refine(tmp_path, "--ff", "iam")
    (out / "result.json").write_text(json.dumps({k: v for k, v in result.items() if k != "inputs"}))
    with pytest.raises(SystemExit, match=r"records no command line or input digests.*--force"):
        engine_refine(tmp_path, "--ff", "iam")


def test_engine_refines_an_olex2_cif_like_its_ins_and_hkl(tmp_path):
    from formfactory._cli.cli import main

    out = tmp_path / "cif_run"
    main(
        [
            "refine",
            "kinematical",
            str(olex2_cif(tmp_path / "m.cif")),
            str(out),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
            "--ff",
            "iam",
        ]
    )
    result = json.loads((out / "result.json").read_text())
    _, reference = engine_refine(tmp_path, "--ff", "iam")
    assert result["R1"] == reference["R1"] and result["n_refl"] == reference["n_refl"]
    assert result["hkl"] == str(out / "input.hkl")


def test_a_run_directory_that_is_a_file_is_refused_in_one_line(tmp_path):
    (tmp_path / "run").write_text("")
    message = r"^formfactory refine kinematical: \S+run is a file, not a run directory$"
    with pytest.raises(SystemExit, match=message):
        engine_refine(tmp_path, "--ff", "iam")


def test_exact_needs_ml(tmp_path):
    message = r"^formfactory refine kinematical: --exact needs --ff ml$"
    with pytest.raises(SystemExit, match=message):
        engine_refine(tmp_path, "--ff", "iam", "--exact")


def test_config_given_as_an_equals_flag_loads_and_flags_still_override_it(tmp_path):
    config = tmp_path / "run.toml"
    config.write_text("ff = 'iam'\ncycles = 7\niterations = 9\n")
    _, result = engine_refine(tmp_path, f"--config={config}", "--iterations", "3")
    assert result["options"]["cycles"] == 1 and result["options"]["iterations"] == 3
    _, result = engine_refine(tmp_path, f"--config={config}", "--force", "--cycles", "2")
    assert result["options"]["cycles"] == 2 and result["options"]["iterations"] == 5


def test_config_with_an_unknown_key_is_refused(tmp_path, capsys):
    config = tmp_path / "run.toml"
    config.write_text("ff = 'iam'\ncyles = 4\n")
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--config", str(config))
    assert stop.value.code == 2
    assert f"--config {config}: unknown option cyles" in capsys.readouterr().err


@pytest.mark.parametrize(
    ("line", "message"),
    [
        ("ff = 'bogus'", "ff = 'bogus': not one of iam, ml, table"),
        ("tol = 'abc'", "tol = 'abc': not a number"),
        ("cycles = '3'", "cycles = '3': not an integer"),
        ("cycles = 3.0", "cycles = 3.0: not an integer"),
        ("exact = 1", "exact = 1: not true or false"),
        ("precision = 'bogus'", "precision = 'bogus': not one of"),
        ("tol = -1", "tol=-1: must be positive"),
        ("fragment = 'C7:0:1'", "fragment = 'C7:0:1': not a list"),
        ("har_iterations = 0", "har_iterations=0: must be at least 1"),
    ],
)
def test_a_config_value_is_checked_as_the_flag_is(tmp_path, capsys, line, message):
    config = tmp_path / "run.toml"
    config.write_text(f"{line}\n")
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--config", str(config))
    assert stop.value.code == 2
    assert f"--config {config}: {message}" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["0", "-1"])
def test_fewer_than_one_har_iteration_is_refused(tmp_path, capsys, value):
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--har-iterations", value)
    assert stop.value.code == 2
    assert f"har_iterations={value}: must be at least 1" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["1", "2"])
def test_a_free_fraction_of_one_or_more_is_refused(tmp_path, capsys, value):
    with pytest.raises(SystemExit) as stop:
        engine_refine(tmp_path, "--ff", "iam", "--free-fraction", value)
    assert stop.value.code == 2
    assert f"free_fraction={value}: must be at least 0 and below 1" in capsys.readouterr().err


def test_engine_takes_the_structure_settings_from_the_file_beside_the_ins(tmp_path):
    from formfactory._cli.cli import main

    (tmp_path / "card.ins").write_text((DATA / "m.ins").read_text())
    (tmp_path / "card.formfactory.yaml").write_text("partition: ri\n")
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "card.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--ff",
            "iam",
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "2",
        ]
    )
    stored = json.loads((out / "result.json").read_text())["options"]["settings"]
    assert (stored["partition"], stored["sources"]["partition"]) == ("ri", "yaml")


def test_deterministic_switches_torch_to_deterministic_algorithms(tmp_path, torch_determinism):
    os.environ.pop("CUBLAS_WORKSPACE_CONFIG", None)
    torch.use_deterministic_algorithms(False)
    engine_refine(tmp_path / "off", "--ff", "iam")
    assert not torch.are_deterministic_algorithms_enabled()
    assert "CUBLAS_WORKSPACE_CONFIG" not in os.environ
    out, result = engine_refine(tmp_path / "on", "--ff", "iam", "--deterministic")
    assert torch.are_deterministic_algorithms_enabled()
    assert os.environ["CUBLAS_WORKSPACE_CONFIG"] == ":4096:8"
    assert result["options"]["settings"]["deterministic"] is True


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a CUDA device")
def test_two_deterministic_gpu_runs_agree_bit_for_bit(tmp_path, torch_determinism):
    flags = (
        "--ff",
        "iam",
        "--device",
        "cuda",
        "--merge",
        "engine",
        "--precision",
        "single",
        "--cycles",
        "2",
        "--deterministic",
    )
    runs = [engine_refine(tmp_path / str(i), *flags)[0] for i in range(2)]
    assert (runs[0] / "refined.res").read_bytes() == (runs[1] / "refined.res").read_bytes()
    stored = [np.load(run / "refined.npz") for run in runs]
    assert stored[0].files == stored[1].files
    for name in stored[0].files:
        assert np.array_equal(stored[0][name], stored[1][name]), name


def _restrained_model(tmp_path: Path) -> Path:
    text = (
        (DATA / "m.ins")
        .read_text()
        .replace(
            "REM <hkl>", "DFIX 1.25 0.01 C10 O1 C10 O2\nRIGU 0.004 0.004\nISOR 0.1 0.2\nREM <hkl>"
        )
    )
    ins = tmp_path / "restrained.ins"
    ins.write_text(text)
    return ins


@pytest.mark.full
def test_distributed_refine_equals_the_single_process_refine(tmp_path):
    ins = _restrained_model(tmp_path)
    commands = {
        mode: [
            "refine",
            "kinematical",
            str(ins),
            str(DATA / "m08.hkl"),
            str(tmp_path / mode),
            "--ff",
            "table",
            "--table",
            str(DATA / "ml08.tscb"),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--precision",
            "double",
            "--cycles",
            "2",
            "--iterations",
            "10",
            *flags,
        ]
        for mode, flags in (("single", []), ("sharded", ["--distributed"]))
    }
    main(commands["single"])
    run_distributed([commands["sharded"]])
    results = [
        json.loads((tmp_path / mode / "result.json").read_text()) for mode in ("single", "sharded")
    ]
    assert [r["provenance"]["world_size"] for r in results] == [1, 2]
    assert results[1]["R1"] == pytest.approx(results[0]["R1"], rel=1e-5)
    single, sharded = (np.load(tmp_path / mode / "refined.npz") for mode in ("single", "sharded"))
    np.testing.assert_allclose(sharded["frac"], single["frac"], rtol=0, atol=1e-5)
    np.testing.assert_allclose(sharded["u"], single["u"], rtol=0, atol=1e-5)


@pytest.mark.parametrize(
    "kwargs, message",
    [
        ({"exact": True, "fragment": ["C7:0:1"]}, "--exact does not support --fragment"),
        ({"ff": "iam", "fragment": ["C7:0:1"]}, "--fragment needs --ff ml"),
        ({"fragment": ["C7:0:1"], "unit": "molecule"}, "--fragment needs --unit cell"),
        ({"ff": "table"}, "--ff table needs --table"),
        ({"ff": "iam", "unit": "molecule"}, "--unit molecule needs --ff ml"),
    ],
)
def test_inconsistent_options_are_refused(kwargs, message):
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        check(resolve(K, {"ff": "ml", **kwargs}), read_shelx(DATA / "m.ins"))


def test_distributed_refuses_what_it_does_not_shard():
    refused = {
        "--exact": {"exact": True},
        "--unit molecule": {"unit": "molecule"},
        "--free-fraction": {"free_fraction": 0.1},
        "--free-file": {"free_file": "free.npy"},
    }
    for flag, kwargs in refused.items():
        message = re.escape(f"--distributed does not support {flag}")
        with pytest.raises(InputError, match=f"^{message}$"):
            check(
                resolve(K, {"ff": "ml", "distributed": True, **kwargs}), read_shelx(DATA / "m.ins")
            )


@pytest.mark.parametrize(
    "hkl, flags, message",
    [
        (None, [True], "free.npy: needs hkl.npy, its indices, beside it"),
        ([[1, 0, 0], [2, 0, 0]], [True], "free.npy: 1 flags but 2 indices in hkl.npy"),
        (
            [[1, 0, 0], [2, 0, 0], [1, 1, 0], [1, 2, 0]],
            [False, True, True, False],
            "free.npy: symmetry-equivalent reflections are flagged both free and work "
            "(1 0 0 work, 1 1 0 free, 1 2 0 work); give all reflections of a Laue orbit one flag",
        ),
    ],
)
def test_a_free_file_without_its_indices_is_refused_in_one_line(tmp_path, hkl, flags, message):
    from types import SimpleNamespace

    from formfactory.refine.engine.inputs.load import free_flags

    np.save(tmp_path / "free.npy", np.array(flags))
    if hkl is not None:
        np.save(tmp_path / "hkl.npy", np.array(hkl))
    laue = SimpleNamespace(orbit_key=lambda h: np.asarray(h)[:, 0])
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        free_flags(
            SimpleNamespace(operations=SimpleNamespace(laue=laue)),
            SimpleNamespace(hkl=np.array([[1, 0, 0]])),
            resolve(K, {"free_file": str(tmp_path / "free.npy")}),
        )


def test_a_free_fraction_flags_a_reflection_by_its_orbit_and_the_seed_alone():
    from formfactory.refine.engine.inputs.load import free_flags
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.structure.reflections import Reflections, merge_reflections
    from formfactory.structure.shelx import read_hkl, read_shelx

    structure, raw = read_shelx(DATA / "m.ins"), read_hkl(DATA / "m08.hkl")
    data = merge_reflections(
        raw.hkl, raw.fo2, raw.sigma, RefinementProblem.of(structure).merge_group
    )
    opts = resolve(K, {"free_fraction": 0.1, "free_seed": 3})
    free = free_flags(structure, data, opts)
    n = len(free)
    assert abs(free.sum() - 0.1 * n) < 3 * np.sqrt(0.09 * n)
    kept = np.arange(n) % 3 != 0
    subset = Reflections(data.hkl[kept], data.fo2[kept], data.sigma[kept])
    assert free_flags(structure, subset, opts).tolist() == free[kept].tolist()
    rotation = structure.operations.laue.point_group[1]
    mates = Reflections(-data.hkl @ rotation, data.fo2, data.sigma)
    assert free_flags(structure, mates, opts).tolist() == free.tolist()
    other = free_flags(structure, data, opts.with_values(free_seed=4))
    assert other.tolist() != free.tolist()


@pytest.mark.full
def test_an_electron_ml_table_carries_no_dispersion(tiny_model):
    from formfactory.formfactors.scattering.ml import expansion_parts, parts_form_factors
    from formfactory.model.model import load_density_model
    from formfactory.refine.engine.workflow import form_factor_build
    from formfactory.structure.shelx import parse_shelx
    from formfactory.tables.factory import form_factors

    structure = parse_shelx((DATA / "m.ins").read_text().replace("0.71073", "0.0251", 1))
    model = load_density_model(str(tiny_model), "cpu")
    q = np.random.default_rng(0).uniform(-0.5, 0.5, (12, 3))
    spec = resolve(K, {"ff": "ml", "radiation": "electron", "device": "cpu"})
    table = form_factors(form_factor_build(spec), structure, np.array([[1, 1, 1]]), model)(q)
    parts = expansion_parts(structure, model, 4.0, settings=spec.settings)
    expected = parts_form_factors(
        parts, len(structure.atoms), "electron", device="cpu", dtype=torch.complex128
    )(q)
    np.testing.assert_allclose(np.asarray(table), expected.numpy(), rtol=0, atol=1e-12)


def _reference_set_input(tmp_path):
    """Glycine with ``L.S. 10 -1`` and batch -1 on every tenth reflection of its ``.hkl``."""
    from formfactory.structure.shelx import read_hkl, write_hkl

    (tmp_path / "b.ins").write_text((DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 10 -1"))
    raw = read_hkl(DATA / "m08.hkl")
    batch = np.where(np.arange(len(raw.hkl)) % 10 == 0, -1, 1)
    write_hkl(tmp_path / "b.hkl", raw.hkl, raw.fo2, raw.sigma, batch)
    return raw.hkl[batch == -1]


def _inputs(tmp_path, spec):
    """The inputs of a refinement of ``b.ins`` and ``b.hkl`` as the engine takes them."""
    from formfactory.refine.engine.inputs.load import load_inputs, read_inputs

    ins, hkl = tmp_path / "b.ins", tmp_path / "b.hkl"
    return load_inputs(
        Run(tmp_path / "in", "cpu", False), ins, hkl, spec, *read_inputs(ins, hkl, spec)
    )


def test_batch_minus_one_reflections_are_the_free_set(tmp_path, caplog):
    reference = _reference_set_input(tmp_path)
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "b.ins"),
            str(tmp_path / "b.hkl"),
            str(out),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
            "--ff",
            "iam",
        ]
    )
    result = json.loads((out / "result.json").read_text())
    assert result["R1_free"] is not None
    assert "free set (batch -1 of the .hkl)" in caplog.text
    inputs = _inputs(tmp_path, resolve(K, {"ff": "iam"}))
    laue = inputs.structure.operations.laue
    assert set(laue.orbit_key(inputs.data.hkl[inputs.free]).tolist()) == set(
        laue.orbit_key(reference).tolist()
    )


def test_an_hkl_of_only_batch_minus_one_reflections_is_refused(tmp_path):
    from formfactory.structure.shelx import read_hkl, write_hkl

    _reference_set_input(tmp_path)
    raw = read_hkl(tmp_path / "b.hkl")
    write_hkl(tmp_path / "b.hkl", raw.hkl, raw.fo2, raw.sigma, np.full(len(raw.hkl), -1))
    with pytest.raises(InputError, match=r"^the batch -1 reflections of the \.hkl: all of the "):
        _inputs(tmp_path, resolve(K, {"ff": "iam"}))


@pytest.mark.parametrize(
    ("fraction", "message"),
    [(0.999999999, "all of the \\d+ reflections are in the test set"), (1e-12, "none of the \\d+")],
)
def test_a_free_fraction_that_leaves_no_work_or_no_free_reflection_is_refused(
    tmp_path, fraction, message
):
    _reference_set_input(tmp_path)
    (tmp_path / "b.hkl").write_text((DATA / "m08.hkl").read_text())
    with pytest.raises(InputError, match=rf"^--free-fraction {fraction}: {message}"):
        _inputs(tmp_path, resolve(K, {"ff": "iam", "free_fraction": fraction}))


def test_a_free_file_wins_over_batch_minus_one(tmp_path, caplog):
    _reference_set_input(tmp_path)
    data = _inputs(tmp_path, resolve(K, {"ff": "iam"})).data
    np.save(tmp_path / "hkl.npy", data.hkl)
    np.save(tmp_path / "free.npy", np.arange(len(data.hkl)) % 7 == 0)
    with caplog.at_level(logging.INFO, logger="formfactory.refine.engine.inputs.load"):
        inputs = _inputs(
            tmp_path, resolve(K, {"ff": "iam", "free_file": str(tmp_path / "free.npy")})
        )
    assert inputs.free.tolist() == (np.arange(len(data.hkl)) % 7 == 0).tolist()
    assert "--free-file given" in caplog.text


def test_an_abin_card_without_fab_is_refused_in_one_line(tmp_path):
    from formfactory.structure.shelx import read_hkl

    text = (DATA / "m.ins").read_text().replace("\nFVAR", "\nABIN\nFVAR", 1)
    (tmp_path / "m.ins").write_text(text)
    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    np.savetxt(
        tmp_path / "m.fab",
        np.column_stack([hkl, np.zeros((len(hkl), 2))]),
        fmt="%d %d %d %.2f %.2f",
    )
    args = [
        "refine",
        "kinematical",
        str(tmp_path / "m.ins"),
        str(DATA / "m08.hkl"),
        str(tmp_path / "run"),
        "--ff",
        "iam",
        "--device",
        "cpu",
        "--solvent",
        "none",
        "--cycles",
        "0",
    ]
    message = (
        r"^formfactory refine kinematical: the input has an ABIN card: pass --fab FILE "
        r"with its \.fab, or remove the card$"
    )
    with pytest.raises(SystemExit, match=message):
        main(args)
    main([*args, "--fab", str(tmp_path / "m.fab")])
    assert (tmp_path / "run" / "result.json").exists()


@pytest.mark.parametrize("ff", ["iam", "table"])
def test_a_fab_with_aspherical_form_factors_is_taken_as_a_mask_with_a_warning(tmp_path, caplog, ff):
    from formfactory.structure.shelx import read_hkl

    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    np.savetxt(
        tmp_path / "m.fab",
        np.column_stack([hkl, np.zeros((len(hkl), 2))]),
        fmt="%d %d %d %.2f %.2f",
    )
    with caplog.at_level(logging.WARNING):
        engine_refine(
            tmp_path,
            "--ff",
            ff,
            "--table",
            str(DATA / "ml08.tscb"),
            "--fab",
            str(tmp_path / "m.fab"),
        )
    warned = "is taken to be a solvent mask" in caplog.text
    assert warned is (ff == "table")


def test_an_abin_card_with_arguments_is_refused_in_one_line(tmp_path):
    from formfactory.structure.shelx import read_hkl

    text = (DATA / "m.ins").read_text().replace("\nFVAR", "\nABIN 2 3\nFVAR", 1)
    (tmp_path / "m.ins").write_text(text)
    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    np.savetxt(
        tmp_path / "m.fab",
        np.column_stack([hkl, np.zeros((len(hkl), 2))]),
        fmt="%d %d %d %.2f %.2f",
    )
    message = (
        r"^formfactory refine kinematical: ABIN with free variables would scale the ML "
        r"term too; write plain ABIN \(a mask \.fab is already on the absolute scale\)$"
    )
    with pytest.raises(SystemExit, match=message):
        main(
            [
                "refine",
                "kinematical",
                str(tmp_path / "m.ins"),
                str(DATA / "m08.hkl"),
                str(tmp_path / "run"),
                "--ff",
                "iam",
                "--device",
                "cpu",
                "--solvent",
                "none",
                "--cycles",
                "0",
                "--fab",
                str(tmp_path / "m.fab"),
            ]
        )


def test_cards_without_effect_leave_the_result_unchanged(tmp_path):
    results = []
    extra = "MOLE 1\nGRID\nEQIV $1 x+1, y, z\nHTAB O1 O1_$1\n"
    for name, cards in (("plain", ""), ("cards", extra)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "m.ins").write_text(
            (DATA / "m.ins").read_text().replace("HKLF 4", cards + "HKLF 4")
        )
        main(
            [
                "refine",
                "kinematical",
                str(tmp_path / name / "m.ins"),
                str(DATA / "m08.hkl"),
                str(tmp_path / name / "run"),
                "--ff",
                "iam",
                "--device",
                "cpu",
                "--solvent",
                "none",
                "--cycles",
                "2",
                "--iterations",
                "5",
            ]
        )
        results.append(json.loads((tmp_path / name / "run" / "result.json").read_text()))
    assert results[0]["R1"] == results[1]["R1"]
    assert results[0]["wR2"] == results[1]["wR2"]
    assert results[0]["n_refl"] == results[1]["n_refl"]


def test_a_result_of_the_same_arguments_in_another_order_is_refused_without_force(tmp_path):
    out = tmp_path / "run"
    command = [
        "refine",
        "kinematical",
        str(DATA / "m.ins"),
        str(DATA / "m08.hkl"),
        str(out),
        "--device",
        "cpu",
        "--solvent",
        "none",
        "--ff",
        "iam",
    ]
    main([*command, "--cycles", "1", "--iterations", "5"])
    with pytest.raises(SystemExit, match=r"differs in: the order of the arguments;"):
        main([*command, "--iterations", "5", "--cycles", "1"])


def test_a_result_of_another_formfactory_is_refused_without_force(tmp_path):
    out, result = engine_refine(tmp_path, "--ff", "iam")
    result["provenance"]["formfactory"]["version"] = "0.0.1"
    (out / "result.json").write_text(json.dumps(result))
    with pytest.raises(SystemExit, match=r"differs in: formfactory \(was 0\.0\.1\);"):
        engine_refine(tmp_path, "--ff", "iam")
