"""``formfactory.core.provenance``: what a run records."""

import importlib.metadata
import subprocess

import pytest

from formfactory.core import provenance
from formfactory.core.settings import Settings


def test_the_record_holds_the_version_of_every_installed_dependency(monkeypatch):
    installed = {
        "gemmi": "0.7.5",
        "numpy": "2.5.4",
        "scipy": "1.18.1",
        "metatomic-torch": "0.1.19",
        "vesin": "0.6.2",
    }

    def version(name):
        if name not in installed:
            raise importlib.metadata.PackageNotFoundError(name)
        return installed[name]

    monkeypatch.setattr(importlib.metadata, "version", version)
    assert provenance.provenance()["packages"] == installed


def test_a_model_that_is_not_a_file_is_refused():
    with pytest.raises(FileNotFoundError, match="checkpoint pet-rho-omol-l is not a file"):
        provenance.provenance(model="pet-rho-omol-l")


def test_the_record_of_a_checkout_identifies_its_uncommitted_source(tmp_path):
    def git(*args):
        subprocess.run(["git", "-C", str(tmp_path), *args], check=True, capture_output=True)

    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "a.py").write_text("x = 1\n")
    (tmp_path / "notes.txt").write_text("not source\n")
    git("init", "-q")
    git("add", "src/a.py")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
    clean = provenance._git(tmp_path)
    assert clean["diff"] == "" and not clean["dirty"]
    (tmp_path / "src" / "a.py").write_text("x = 2\n")
    edited = provenance._git(tmp_path)
    (tmp_path / "src" / "b.py").write_text("y = 1\n")
    added = provenance._git(tmp_path)
    assert edited["dirty"] and added["dirty"]
    assert len({clean["diff"], edited["diff"], added["diff"]}) == 3
    assert provenance._git(tmp_path)["diff"] == added["diff"]
    assert {clean["commit"]} == {edited["commit"], added["commit"]}


def test_the_record_of_a_checkpoint_names_what_exports_it(tmp_path, monkeypatch):
    monkeypatch.setattr(provenance, "versions", lambda names: dict.fromkeys(names, "1.0"))
    for name in ("m.pt", "m.ckpt"):
        (tmp_path / name).write_bytes(b"weights")
    digest = provenance.file_sha256(str(tmp_path / "m.pt"))
    assert provenance.model_record(str(tmp_path / "m.pt")) == {"sha256": digest}
    record = provenance.model_record(str(tmp_path / "m.ckpt"))
    assert record == {
        "sha256": digest,
        "exported_with": {"metatrain": "1.0", "torch": "1.0", "metatomic-torch": "1.0"},
    }
    described = provenance.describe(str(tmp_path / "m.ckpt"), Settings.resolve())
    assert described["model"] == {"name": "m.ckpt", **record}
    assert provenance.provenance(model=str(tmp_path / "m.ckpt"))["model"] == {
        "path": str(tmp_path / "m.ckpt"),
        **record,
    }


@pytest.mark.parametrize(
    "recorded, change",
    [
        ({"sha256": "a", "exported_with": {"metatrain": "1", "torch": "2"}}, None),
        ({}, "the result records no hash of it"),
        ({"sha256": "b", "exported_with": {"metatrain": "1", "torch": "2"}}, "content"),
        (
            {"sha256": "a", "exported_with": {"metatrain": "0", "torch": "2"}},
            "the packages that export it (was metatrain 0, torch 2)",
        ),
        ({"sha256": "a"}, "the packages that export it (was an exported model)"),
    ],
)
def test_a_model_is_the_same_checkpoint_exported_with_the_same_versions(recorded, change):
    now = {"sha256": "a", "exported_with": {"metatrain": "1", "torch": "2"}}
    assert provenance.model_change(recorded, now) == change
    assert provenance.model_change({"sha256": "a"}, {"sha256": "a"}) is None
