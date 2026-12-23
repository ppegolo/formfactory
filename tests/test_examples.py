"""The scripts of ``examples`` run against the package they are shipped with."""

import importlib.util
import json
import re
import sys
from pathlib import Path

import numpy as np
import pytest
from _workspace import L_MODEL, model_gated, shelxl_gated
from helpers import DATA

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


def _load(path, monkeypatch):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, path.stem, module)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("path", sorted(EXAMPLES.glob("*.py")), ids=lambda path: path.name)
def test_every_example_imports_and_has_an_entry_point(path, monkeypatch):
    assert callable(_load(path, monkeypatch).main)


def test_the_sharded_example_builds_its_toy_model(monkeypatch):
    model = _load(EXAMPLES / "sharded_refine.py", monkeypatch).toy_model("cpu")
    assert model.data.n_frames == 8 and len(model.data.hkl) == 32


@shelxl_gated
@model_gated
def test_the_shelxl_loop_example_refines_with_the_term_and_records_the_r1_of_shelxl(
    tmp_path, monkeypatch
):
    loop = _load(EXAMPLES / "shelxl_loop.py", monkeypatch)
    out = tmp_path / "run"
    loop.main(
        [
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--model",
            str(L_MODEL),
            "--device",
            "cpu",
            "--har-iterations",
            "2",
            "--ls-cycles",
            "2",
        ]
    )
    result = json.loads((out / "result.json").read_text())
    listed = re.search(r"^ R1 = +([\d.]+) for", (out / "refined.lst").read_text(), re.M)
    assert result["R1"] == float(listed[1])
    assert result["ff"] == "ml" and len(result["history"]) == 2
    assert "ABIN" in (out / "refined.res").read_text().split()


def test_shelxl_loop_keeps_other_files_and_refuses_edited_copies(tmp_path, monkeypatch):
    loop = _load(EXAMPLES / "shelxl_loop.py", monkeypatch)
    work = tmp_path / "run"
    scratch = work / "reference_set"
    scratch.mkdir(parents=True)
    note = scratch / "s.notes"
    note.write_text("keep")
    loop.save_history(work, [])
    ins = tmp_path / "m.ins"
    ins.write_text("+nested.rests\n")
    (tmp_path / "nested.rests").write_text("+sub/a\n")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub/a.rests").write_text("DFIX 1.55 O1 C10\n")
    files = loop.include_files(ins, loop.read_source(ins))
    loop.fresh_directory(work, files)
    loop.save_history(work, [])
    copies = {}
    loop.copy_includes(work, work, files, copies)
    for suffix in ("hkl", "fab", "res"):
        (work / f"s.{suffix}").write_text("")

    def stop_after_copy(*args, **kwargs):
        raise loop.InputError("stop after copying inputs")

    monkeypatch.setattr(loop, "run_shelxl", stop_after_copy)
    loop.reference_set_r1(work, None, None, None, files, copies, None, False)
    assert note.read_text() == "keep"
    for folder in (work, scratch):
        assert (folder / "sub/a").read_text() == "DFIX 1.55 O1 C10\n"
    loop.RunSummary(details={"include_copies": copies}).write(work / "result.json")
    (scratch / "sub/a").write_text("edited")
    with pytest.raises(loop.InputError, match="conflicts"):
        loop.fresh_directory(work, files)
    assert (scratch / "sub/a").read_text() == "edited"
    assert (work / "result.json").exists()


@shelxl_gated
def test_shelxl_loop_uses_current_restraint_on_rerun_and_fresh_run(tmp_path, monkeypatch):
    loop = _load(EXAMPLES / "shelxl_loop.py", monkeypatch)
    ins = tmp_path / "m.ins"
    ins.write_text((DATA / "m.ins").read_text().replace("HKLF 4", "+a\nHKLF 4", 1))
    restraint = tmp_path / "a"
    restraint.write_text("DFIX 1.25 0.001 O1 C10\n")

    def check(folder, target):
        work = tmp_path / folder
        loop.main(
            [
                str(ins),
                str(DATA / "m08.hkl"),
                str(work),
                "--ff",
                "iam",
                "--force",
                "--ls-cycles",
                "2",
            ]
        )
        assert f"DFIX {target} 0.001 O1 C10" in (work / "s.lst").read_text()

    check("run", 1.25)
    restraint.rename(tmp_path / "a.rests").write_text("DFIX 1.55 0.001 O1 C10\n")
    check("run", 1.55)
    check("fresh", 1.55)


@shelxl_gated
@pytest.mark.parametrize("card", ["", "L.S. 2", "L.S. 2 -1", "CGLS 2 -1"])
def test_the_shelxl_loop_example_gives_r_free_only_for_a_reference_set_held_out(
    card, tmp_path, monkeypatch
):
    from formfactory.structure.shelx import read_hkl, write_hkl
    from formfactory.tables.fab import write_fab

    loop = _load(EXAMPLES / "shelxl_loop.py", monkeypatch)
    data = read_hkl(DATA / "m08.hkl")
    batch = np.where(np.arange(len(data.hkl)) % 10 == 0, -1, 1)
    write_hkl(tmp_path / "m.hkl", data.hkl, data.fo2, data.sigma, batch)
    write_fab(tmp_path / "m.mask.fab", data.hkl, np.zeros(len(data.hkl), dtype=complex))
    (tmp_path / "m.ins").write_text((DATA / "m.ins").read_text().replace("L.S. 0", card))
    out = tmp_path / "run"
    loop.main(
        [
            str(tmp_path / "m.ins"),
            str(tmp_path / "m.hkl"),
            str(out),
            "--ff",
            "iam",
            "--ls-cycles",
            "2",
        ]
    )
    result = json.loads((out / "result.json").read_text())
    assert (result["R1_free"] is not None) == card.endswith("-1")
