"""``formfactory fab``: a ``.fab`` beside the instructions, and the twins the term refuses."""

import json
import os
import re

import pytest
from helpers import DATA

from formfactory._cli.cli import main


def _mask_beside_the_ins(tmp_path, name):
    import shutil

    shutil.copy(DATA / "m.ins", tmp_path / "m.ins")
    shutil.copy(DATA / "m08.hkl", tmp_path / "m.hkl")
    shutil.copy(DATA / "mask.fab", tmp_path / name)
    return tmp_path / "m"


@pytest.mark.parametrize("mask", [False, True])
def test_a_fab_beside_the_ins_that_formfactory_did_not_write_is_refused(tmp_path, tiny_model, mask):
    import shutil

    stem = _mask_beside_the_ins(tmp_path, "m.fab")
    if mask:
        shutil.copy(DATA / "mask.fab", tmp_path / "m.mask.fab")
    advice = (
        "delete it"
        if mask
        else "if it is a solvent mask rename it to m.mask.fab, otherwise delete it"
    )
    with pytest.raises(SystemExit) as stop:
        main(["fab", str(stem), "--model", str(tiny_model)])
    assert str(stop.value) == (
        "formfactory fab: m.fab was not written by formfactory (it "
        f"does not match m.fab.json); {advice}"
    )
    assert (tmp_path / "m.fab").read_bytes() == (DATA / "mask.fab").read_bytes()


def test_a_fab_that_does_not_match_its_record_is_refused(tmp_path, tiny_model):
    stem = _mask_beside_the_ins(tmp_path, "m.fab")
    (tmp_path / "m.fab.json").write_text(json.dumps({"sha256": "0" * 64}))
    with pytest.raises(SystemExit, match="^formfactory fab: m.fab was not written by formf"):
        main(["fab", str(stem), "--model", str(tiny_model)])


def test_a_record_that_is_not_json_is_refused_naming_it(tmp_path, tiny_model):
    stem = _mask_beside_the_ins(tmp_path, "m.fab")
    (tmp_path / "m.fab.json").write_text("{")
    with pytest.raises(SystemExit) as stop:
        main(["fab", str(stem), "--model", str(tiny_model)])
    assert str(stop.value) == "formfactory fab: m.fab.json is not valid JSON; delete it and m.fab"


@pytest.mark.skipif(os.name == "nt" or os.geteuid() == 0, reason="POSIX permissions")
def test_a_directory_that_cannot_be_written_is_named_with_one_temporary_file(tmp_path, tiny_model):
    stem = _mask_beside_the_ins(tmp_path, "m.mask.fab")
    (tmp_path / "m.ins.orig").write_text((tmp_path / "m.ins").read_text())
    tmp_path.chmod(0o555)
    try:
        with pytest.raises(SystemExit) as stop:
            main(["fab", str(stem), "--model", str(tiny_model)])
    finally:
        tmp_path.chmod(0o755)
    assert re.fullmatch(
        r"formfactory fab: PermissionError: \[Errno 13\] Permission denied: "
        rf"'{re.escape(str(tmp_path))}/m\.fab\.\d+\.part' "
        r"\(FORMFACTORY_DEBUG=1 for the traceback\)",
        str(stop.value),
    )


def test_a_fab_that_formfactory_wrote_is_not_a_mask(tmp_path, tiny_model):
    import hashlib

    for run in ("given", "clean"):
        (tmp_path / run).mkdir()
    stem = _mask_beside_the_ins(tmp_path / "given", "m.fab")
    digest = hashlib.sha256(stem.with_suffix(".fab").read_bytes()).hexdigest()
    stem.with_suffix(".fab.json").write_text(json.dumps({"sha256": digest}))
    clean = _mask_beside_the_ins(tmp_path / "clean", "m.fab")
    clean.with_suffix(".fab").unlink()
    for run in (stem, clean):
        main(["fab", str(run), "--model", str(tiny_model), "--device", "cpu"])
    assert stem.with_suffix(".fab").read_bytes() == clean.with_suffix(".fab").read_bytes()


def _twin_input(tmp_path, card):
    import shutil

    text = (DATA / "twin.ins").read_text().replace("TWIN -1 0 0 0 -1 0 0 0 1", card)
    (tmp_path / "m.ins").write_text(text)
    shutil.copy(DATA / "m08.hkl", tmp_path / "m.hkl")
    return tmp_path / "m.ins"


def test_the_abin_term_refuses_a_twin_whose_laws_it_cannot_take(tmp_path, tiny_model):
    from formfactory.core.errors import InputError
    from formfactory.core.settings import Settings
    from formfactory.shelxl.abin import make_fab

    ins = _twin_input(tmp_path, "TWIN 1 0 0 0 -1 0 0.5 0 -1")
    message = "TWIN with a matrix that is not integer; refine this file with plain SHELXL"
    with pytest.raises(InputError, match=f"^{message}$"):
        make_fab(ins, Settings.resolve(model=str(tiny_model), device="cpu"))
