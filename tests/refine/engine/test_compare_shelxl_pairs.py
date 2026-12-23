import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from _workspace import shelxl_gated
from helpers import DATA

SCRIPT = Path(__file__).resolve().parents[3] / "tools" / "compare_shelxl.py"


@shelxl_gated
@pytest.mark.parametrize("workers", [1, 2])
@pytest.mark.parametrize("bad_first", [True, False])
def test_strict_comparison_keeps_two_reflection_files_for_one_model(tmp_path, workers, bad_first):
    ins = tmp_path / "m.ins"
    shutil.copyfile(DATA / "m.ins", ins)
    good, bad = tmp_path / "good.hkl", tmp_path / "bad.hkl"
    shutil.copyfile(DATA / "m08.hkl", good)
    bad.write_text("invalid data\n")
    reflections = (bad, good) if bad_first else (good, bad)
    listing, out = tmp_path / "pairs", tmp_path / "out"
    good_alias = tmp_path / ".." / tmp_path.name / good.name
    listing.write_text("".join(f"{ins} {hkl}\n" for hkl in (*reflections, good_alias)))
    command = [
        sys.executable,
        str(SCRIPT),
        str(out),
        "--list",
        str(listing),
        "--workers",
        str(workers),
        "--strict",
        "--keep",
    ]

    first = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    assert first.returncode == 1, first.stdout + first.stderr
    assert (out / "status.txt").read_text() == "2/2 done, finished\n"
    records = sorted((out / "records").glob("*.json"))
    assert len(records) == 2
    verdicts = {}
    for path in records:
        record = json.loads(path.read_text())
        assert Path(record["ins"]) == ins.resolve()
        verdicts[Path(record["hkl"])] = record["verdict"]
        work = out / "work" / path.stem / "shelxl"
        assert any(p.read_bytes() == Path(record["hkl"]).read_bytes() for p in work.rglob("*.hkl"))
    assert verdicts == {good.resolve(): "agrees", bad.resolve(): "SHELXL refuses"}

    timestamps = [path.stat().st_mtime_ns for path in records]
    cached = subprocess.run(command, capture_output=True, text=True, timeout=120, check=False)
    assert (cached.returncode, cached.stdout) == (1, first.stdout), cached.stderr
    assert [path.stat().st_mtime_ns for path in records] == timestamps
