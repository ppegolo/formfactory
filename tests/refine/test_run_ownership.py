"""Preservation of inputs and other files when a run publishes its outputs."""

import json
from pathlib import Path

import pytest
from helpers import DATA

from formfactory._cli.cli import main
from formfactory.core.errors import InputError
from formfactory.refine.run import Run, RunSummary
from formfactory.structure.shelx import read_shelx


def _command(ins, out):
    return [
        "refine",
        "kinematical",
        str(ins),
        str(DATA / "m08.hkl"),
        str(out),
        "--ff",
        "iam",
        "--device",
        "cpu",
        "--maps",
        "off",
        "--cycles",
        "1",
        "--iterations",
        "5",
        "--su-parameters",
        "0",
    ]


@pytest.mark.parametrize("local", [True, False])
def test_rerun_keeps_borrowed_includes_and_unrelated_tables(tmp_path, local):
    out = tmp_path / "run"
    out.mkdir()
    ins = (out if local else tmp_path) / "m.ins"
    original = (DATA / "m.ins").read_text()
    ins.write_text(original.replace("HKLF 4", "+original.rests\nHKLF 4", 1))
    rests = out / "original.rests"
    rests.write_text("DFIX 1.25 O1 C10\n")
    if not local:
        (tmp_path / rests.name).write_bytes(rests.read_bytes())
    before = rests.stat()
    command = _command(ins, out)
    main(command)
    ins.write_text(original)
    table = out / "table_user.tsc"
    table.write_bytes(b"my table")
    main([*command, "--force"])

    assert table.read_bytes() == b"my table"
    assert rests.read_text() == "DFIX 1.25 O1 C10\n"
    after = rests.stat()
    assert (after.st_ino, after.st_mtime_ns) == (before.st_ino, before.st_mtime_ns)


@pytest.mark.parametrize("nested", [False, True])
def test_refinement_refuses_an_unrelated_file_shadowing_an_include(tmp_path, nested):
    out = tmp_path / "run"
    out.mkdir()
    ins = tmp_path / "m.ins"
    include = "+nested.rests" if nested else "+a"
    ins.write_text((DATA / "m.ins").read_text().replace("HKLF 4", f"{include}\nHKLF 4", 1))
    if nested:
        (tmp_path / "nested.rests").write_text("+a\n")
    (tmp_path / "a.rests").write_text("DFIX 1.25 O1 C10\n")
    shadow = out / "a"
    shadow.write_text("DFIX 1.55 O1 C10\n")

    with pytest.raises(SystemExit, match=r"would change the resolution of \+a"):
        main(_command(ins, out))

    assert shadow.read_text() == "DFIX 1.55 O1 C10\n"
    assert not (out / "result.json").exists()


def test_rerun_replaces_its_stale_include_when_resolution_changes(tmp_path):
    out = tmp_path / "run"
    ins = tmp_path / "m.ins"
    ins.write_text((DATA / "m.ins").read_text().replace("HKLF 4", "+a\nHKLF 4", 1))
    original = tmp_path / "a"
    original.write_text("DFIX 1.25 O1 C10\n")
    main(_command(ins, out))

    fallback = original.rename(tmp_path / "a.rests")
    fallback.write_text("DFIX 1.55 O1 C10\n")
    main([*_command(ins, out), "--force"])

    assert not (out / "a").exists()
    included = [c.tokens for c in read_shelx(out / "refined.res").undecoded if c.included]
    assert included == [("DFIX", "1.55", "O1", "C10")]


def test_rerun_removes_unchanged_copies_and_preserves_edited_and_unclaimed_files(tmp_path):
    out = tmp_path / "run"
    (out / "restraints").mkdir(parents=True)
    with Run(out, "cpu", False) as run:
        (run.dir / "restraints").mkdir()
        run.write("restraints/copy.rests", "generated copy")
        run.write("fo.cube", "generated map")
        run.write("refined.res", "model")
        run.save(RunSummary())
    record = json.loads((out / "result.json").read_text())
    assert set(record["outputs"]) == {"restraints/copy.rests", "fo.cube", "refined.res"}
    edited = out / "fo.cube"
    edited.write_text("edited")
    table = out / "table_8.tsc"
    table.write_text("unrelated")

    with Run(out, "cpu", False) as run:
        run.write("refined.res", "new model")
        run.save(RunSummary())

    assert edited.read_text() == "edited"
    assert table.read_text() == "unrelated"
    assert not (out / "restraints/copy.rests").exists()
    assert (out / "restraints").is_dir()
    assert (out / "refined.res").read_text() == "new model"


def test_legacy_rerun_preserves_includes_and_table_names_from_other_routes(tmp_path):
    (tmp_path / "refined.res").write_text("+original.rests\n")
    RunSummary(ff="iam", radiation="xray").write(tmp_path / "result.json")
    preserved = ("original.rests", "table.tsc", "table_1.tsc", "coefficients.npz")
    for name in preserved:
        (tmp_path / name).write_text(name)

    with Run(tmp_path, "cpu", False) as run:
        run.write("refined.res", "new model")
        run.save(RunSummary())

    assert all((tmp_path / name).read_text() == name for name in preserved)


def test_publication_refuses_to_replace_an_edited_output(tmp_path):
    with Run(tmp_path, "cpu", False) as run:
        run.write("refined.res", "model")
        run.save(RunSummary())
    model = tmp_path / "refined.res"
    model.write_text("edited")
    result = (tmp_path / "result.json").read_bytes()
    with pytest.raises(InputError, match=r"refined\.res is not a file of an earlier run"):
        with Run(tmp_path, "cpu", False) as run:
            run.write("refined.res", "replacement")
            run.save(RunSummary())
    assert model.read_text() == "edited"
    assert (tmp_path / "result.json").read_bytes() == result


def test_failed_publication_restores_the_manifest_and_its_stale_files(tmp_path, monkeypatch):
    with Run(tmp_path, "cpu", False) as run:
        run.write("iteration_0.res", "iteration")
        run.write("refined.res", "model")
        run.save(RunSummary())
    (tmp_path / "table_user.tsc").write_text("my table")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    real_replace = Path.replace
    with pytest.raises(OSError, match="disk full"), Run(tmp_path, "cpu", False) as run:
        run.write("refined.res", "replacement")
        staged_result = run.dir / "result.json"

        def fail_on_result(self, target):
            if self == staged_result:
                raise OSError("disk full")
            return real_replace(self, target)

        monkeypatch.setattr(Path, "replace", fail_on_result)
        run.save(RunSummary())
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == before
