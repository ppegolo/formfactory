from pathlib import Path

import pytest
from test_shelxl_remote import click, remote_dir
from test_shelxl_remote import fab_host as fab_host
from test_shelxl_remote import host as host

from formfactory.structure.source import included_files


@pytest.mark.parametrize("nested", [False, True])
def test_remote_include_fallback_ignores_an_old_exact_name(fab_host, nested):
    work = fab_host / "work"
    ins = work / "g.ins"
    if nested:
        (work / "restraints").write_text("+a\n")
    include = "+restraints" if nested else "+a"
    ins.write_text(ins.read_text().replace("HKLF 4", f"{include}\nHKLF 4"))
    (work / "a").write_text("DFIX 1.0 C1 C2\n")
    first = click(fab_host)
    assert first.returncode == 0, first.stdout + first.stderr

    (work / "a").rename(work / "a.rests")
    (work / "a.rests").write_text("DFIX 1.2 C1 C2\n")
    second = click(fab_host)
    assert second.returncode == 0, second.stdout + second.stderr
    there = remote_dir(fab_host)
    local_names = included_files(ins)
    assert local_names[-1] == "a.rests"
    assert included_files(there / "g.ins") == local_names
    assert (there / "a.rests").read_bytes() == (work / "a.rests").read_bytes()


def test_each_remote_failure_keeps_its_own_diagnostics(fab_host):
    work = fab_host / "work"
    earlier = work / "g.remote-failed"
    earlier.mkdir()
    (earlier / "notes.txt").write_text("keep these notes\n")
    kept = []
    for _ in range(2):
        failed = click(fab_host, FAB_STUB_FAIL="1")
        assert failed.returncode == 3, failed.stdout + failed.stderr
        folder = Path(failed.stdout.splitlines()[-1].rsplit(" in ", 1)[-1])
        kept.append(work / folder)
    assert len(set(kept)) == 2 and earlier not in kept
    assert (earlier / "notes.txt").read_text() == "keep these notes\n"
    assert not (work / "g.fab").exists()
    for folder in kept:
        assert (folder / "output.log").read_text() == "fab stub []\nfab stub failed\n"
        assert (folder / "g.fab").is_file()


def test_remote_upload_copies_the_contents_of_a_linked_include(fab_host):
    work = fab_host / "work"
    ins = work / "g.ins"
    ins.write_text(ins.read_text().replace("HKLF 4", "+a\nHKLF 4"))
    (work / "actual.rests").write_text("DFIX 1.0 C1 C2\n")
    (work / "a.rests").symlink_to("actual.rests")

    result = click(fab_host)
    assert result.returncode == 0, result.stdout + result.stderr
    assert (remote_dir(fab_host) / "a.rests").read_bytes() == (work / "actual.rests").read_bytes()


def test_a_preferred_include_added_during_the_run_stops_the_install(fab_host):
    work = fab_host / "work"
    ins = work / "g.ins"
    ins.write_text(ins.read_text().replace("HKLF 4", "+a\nHKLF 4"))
    (work / "a.rests").write_text("DFIX 1.0 C1 C2\n")

    result = click(fab_host, FAB_STUB_EDIT=str(work / "a"))
    assert result.returncode == 1, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1].startswith("shelxl_remote.py: a changed here")
    assert not (work / "g.fab").exists()
