"""The settings file code that ``shelxl_remote.py`` copies behaves like ``core/settings.py``'s.

``tools/shelxl_remote.py`` is copied to a laptop on its own, so it cannot import the package and
holds its own ``config_path``, ``read_config`` and ``write_config``.
"""

from __future__ import annotations

import pytest
from helpers import load_tool

from formfactory.core import settings as config

remote = load_tool("shelxl_remote")

SETTINGS = {
    "remote_host": "lab",
    "remote_ssh_options": ["-J", "jump host", "-o", 'Name="quoted"'],
    "remote_command": "formfactory fab --device cpu",
    "partition": "hirshfeld",
    "charge": -1,
    "damping": 0.5,
    "keep": True,
    "unicode": "Å é",
    "empty": "",
}


@pytest.fixture
def environment(monkeypatch, tmp_path):
    for name in ("FORMFACTORY_CONFIG", "XDG_CONFIG_HOME", "APPDATA"):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    return monkeypatch


@pytest.mark.parametrize(
    ("platform", "variables"),
    [
        ("linux", {}),
        ("linux", {"XDG_CONFIG_HOME": "xdg"}),
        ("win32", {}),
        ("win32", {"APPDATA": "appdata"}),
    ],
)
def test_both_copies_look_for_the_file_in_the_same_place(environment, platform, variables):
    environment.setattr("sys.platform", platform)
    for name, value in variables.items():
        environment.setenv(name, value)
    assert remote.config_path() == config.config_path()


def test_each_copy_reads_and_extends_what_the_other_wrote(environment, tmp_path):
    path = tmp_path / "config.toml"
    environment.setenv("FORMFACTORY_CONFIG", str(path))
    for writer, reader in ((config, remote), (remote, config)):
        path.unlink(missing_ok=True)
        assert writer.read_config() == reader.read_config() == {}
        writer.write_config({"remote_host": "old", "charge": 1})
        assert writer.write_config(SETTINGS) == SETTINGS
        assert reader.read_config() == SETTINGS
        assert reader.write_config({"extra": [1, 2]}) == {**SETTINGS, "extra": [1, 2]}
        assert writer.read_config() == {**SETTINGS, "extra": [1, 2]}


def test_both_copies_write_identical_files_and_messages(environment, tmp_path, capsys):
    outputs = []
    for module in (config, remote):
        environment.setenv("FORMFACTORY_CONFIG", str(tmp_path / module.__name__ / "config.toml"))
        module.write_config({"remote_host": "lab", "charge": 2})
        module.write_config(SETTINGS)
        file = tmp_path / module.__name__ / "config.toml"
        outputs.append((file.read_text(), capsys.readouterr().out.replace(str(file), "FILE")))
    assert outputs[0] == outputs[1]


def test_the_fallback_reader_agrees_on_files_written_by_either_copy(environment, tmp_path):
    environment.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    environment.setattr(remote, "tomllib", None)
    config.write_config(SETTINGS)
    assert remote.read_config() == config.read_config() == SETTINGS
    remote.write_config({"extra": ["a", 1]})
    assert remote.read_config() == config.read_config() == {**SETTINGS, "extra": ["a", 1]}


def test_both_readers_take_a_hand_written_file(environment, tmp_path):
    environment.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    (tmp_path / "config.toml").write_text(
        '# comment\n\nremote_host = "lab"\n  # indented comment\nremote_ssh_options = ["-J", "x"]\n'
        "charge = 2\n"
    )
    expected = {"remote_host": "lab", "remote_ssh_options": ["-J", "x"], "charge": 2}
    assert config.read_config() == remote.read_config() == expected
    environment.setattr(remote, "tomllib", None)
    assert remote.read_config() == expected
    (tmp_path / "config.toml").write_text("")
    assert config.read_config() == remote.read_config() == {}
