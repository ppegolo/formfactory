"""``formfactory.model.export``: the export of a metatrain checkpoint and its cache."""

import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from helpers import cache_in

from formfactory.core import provenance
from formfactory.core.errors import InputError
from formfactory.model.export import cache_dir, exported
from formfactory.model.model import load_density_model


def _checkpoint(directory, content=b"weights"):
    directory.mkdir(exist_ok=True)
    (directory / "m.ckpt").write_bytes(content)
    return str(directory / "m.ckpt")


@pytest.mark.parametrize(
    ("platform", "variable", "below_home"),
    [
        ("linux", "XDG_CACHE_HOME", ".cache"),
        ("win32", "LOCALAPPDATA", "AppData/Local"),
        ("darwin", None, "Library/Caches"),
    ],
)
def test_the_exports_go_to_the_cache_directory_of_the_platform(
    tmp_path, monkeypatch, platform, variable, below_home
):
    monkeypatch.setattr("sys.platform", platform)
    monkeypatch.setattr(Path, "home", lambda: tmp_path / "home")
    for name in ("XDG_CACHE_HOME", "LOCALAPPDATA"):
        monkeypatch.delenv(name, raising=False)
    assert cache_dir() == tmp_path / "home" / below_home / "formfactory"
    if variable:
        monkeypatch.setenv(variable, str(tmp_path / "set"))
        assert cache_dir() == tmp_path / "set" / "formfactory"


def test_an_exported_model_is_run_as_it_is(loads, tiny_model):
    assert exported(str(tiny_model)) == str(tiny_model)
    assert loads == []


def test_a_checkpoint_is_exported_once_for_its_content_and_the_exporting_versions(
    tmp_path, loads, tiny_model, monkeypatch, caplog
):
    checkpoint = _checkpoint(tmp_path / "a")
    with caplog.at_level(logging.INFO, logger="formfactory"):
        first = exported(checkpoint)
        assert exported(checkpoint) == first
    assert caplog.messages == [
        f"exporting density model m.ckpt to {first}; later runs use this copy"
    ]
    assert loads == [checkpoint]
    assert Path(first).parent == tmp_path / "cache" / "formfactory"
    assert Path(first).read_bytes() == Path(tiny_model).read_bytes()
    assert list(Path(first).parent.iterdir()) == [Path(first)]

    assert exported(_checkpoint(tmp_path / "b")) == first
    other_content = exported(_checkpoint(tmp_path / "c", b"weights of another model"))
    monkeypatch.setattr(provenance, "versions", lambda names: dict.fromkeys(names, "0.0"))
    other_versions = exported(checkpoint)
    assert len({first, other_content, other_versions}) == 3
    assert len(loads) == 3


def test_a_checkpoint_that_metatrain_cannot_export_is_an_input_error(tmp_path, loads):
    checkpoint = _checkpoint(tmp_path / "a", b"junk")
    with pytest.raises(
        InputError,
        match=r"m\.ckpt is not a density model checkpoint: "
        r"no checkpoint$",
    ):
        exported(checkpoint)
    assert not (tmp_path / "cache").exists()


def test_the_export_leaves_no_handler_on_the_root_logger(tmp_path, loads, monkeypatch):
    monkeypatch.setattr(logging.root, "handlers", [])
    exported(_checkpoint(tmp_path / "a"))
    assert logging.root.handlers == []


def test_a_density_model_keeps_the_checkpoint_it_was_exported_from(tmp_path, loads, tiny_model):
    checkpoint = _checkpoint(tmp_path / "a")
    model = load_density_model(checkpoint, "cpu")
    assert model.checkpoint == checkpoint
    assert model.atomic_types == load_density_model(str(tiny_model), "cpu").atomic_types


def test_a_damaged_export_in_the_cache_is_made_again(tmp_path, loads):
    checkpoint = _checkpoint(tmp_path / "a")
    first = Path(exported(checkpoint))
    whole = first.read_bytes()
    first.write_bytes(whole[: len(whole) // 2])
    assert exported(checkpoint) == str(first)
    assert first.read_bytes() == whole
    assert len(loads) == 2


def test_an_export_that_cannot_be_saved_leaves_no_file(tmp_path, monkeypatch):
    import metatrain.utils.io

    def save(to):
        Path(to).write_bytes(b"half")
        raise OSError("No space left on device")

    cache_in(monkeypatch, tmp_path / "cache")
    monkeypatch.setattr(
        metatrain.utils.io,
        "load_model",
        lambda path: SimpleNamespace(export=lambda: SimpleNamespace(save=save)),
    )
    with pytest.raises(OSError, match="No space left"):
        exported(_checkpoint(tmp_path / "a"))
    assert list((tmp_path / "cache" / "formfactory").iterdir()) == []
