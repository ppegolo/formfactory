"""``formfactory-shelxl --configure`` and the search for the SHELXL binary."""

import os

import pytest
from _workspace import RELEASED

from formfactory.core.errors import InputError


def _install(path, name="shelxl"):
    path.mkdir(parents=True, exist_ok=True)
    (path / name).touch(mode=0o755)
    return str((path / name).resolve())


def _isolate(monkeypatch, tmp_path):
    import sys

    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    monkeypatch.setenv("USERPROFILE", str(tmp_path / "home"))
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(
        "formfactory._cli.configure._install_folders",
        lambda: [tmp_path / "home" / "shelx", tmp_path / "home" / "bin"],
    )


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_find_shelxl_prefers_the_path_then_the_shelxle_folder_then_install_folders(
    tmp_path, monkeypatch
):
    from formfactory._cli.configure import find_shelxl

    _isolate(monkeypatch, tmp_path)
    assert find_shelxl() is None
    home_copy = _install(tmp_path / "home" / "shelx")
    assert find_shelxl() == home_copy
    beside = _install(tmp_path / "bin", "shelxl64")
    _install(tmp_path / "bin", "shelxle")
    monkeypatch.setenv("PATH", str(tmp_path / "bin"))
    assert find_shelxl() == beside
    on_path = _install(tmp_path / "other")
    monkeypatch.setenv("PATH", f"{tmp_path / 'other'}:{tmp_path / 'bin'}")
    assert find_shelxl() == on_path


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_bare_configure_records_shelxl_and_fetches_the_model(tmp_path, monkeypatch, capsys):
    import argparse

    from formfactory._cli.configure import add_configure_arguments, configure
    from formfactory.core.settings import read_config

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    for var in ("FORMFACTORY_MODEL", "FORMFACTORY_SHELXL"):
        monkeypatch.delenv(var, raising=False)
    found = _install(tmp_path / "home" / "shelx")
    fetched = []
    monkeypatch.setattr(
        "formfactory.model.fetch.model_file",
        lambda model: fetched.append(model) or f"/cache/{RELEASED}",
    )
    parser = argparse.ArgumentParser()
    add_configure_arguments(parser)
    configure(parser.parse_args([]))
    assert read_config() == {"shelxl": found}
    assert fetched == ["pet-rho-omol-l"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == f"found SHELXL: {found}"
    assert lines[-2] == f"density model pet-rho-omol-l: /cache/{RELEASED}"
    assert lines[-1].startswith("Set the SHELXL path in ShelXle to: ")


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_configure_prints_where_each_setting_comes_from(machine, tmp_path, capsys):
    import argparse

    from formfactory._cli.configure import add_configure_arguments, configure

    (tmp_path / "config.toml").write_text('device = "cuda:1"\n')
    machine.setenv("FORMFACTORY_DEVICE", "cpu")
    shelxl = _install(tmp_path / "bin")
    parser = argparse.ArgumentParser()
    add_configure_arguments(parser)
    configure(parser.parse_args(["--shelxl", shelxl]))
    lines = capsys.readouterr().out.splitlines()
    assert "model = pet-rho-omol-l (default)" in lines
    assert "device = cpu (FORMFACTORY_DEVICE)" in lines
    assert f"shelxl = {shelxl} (settings file)" in lines


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_configure_refuses_a_device_and_stores_nothing(machine, tmp_path):
    import argparse

    from formfactory._cli.configure import add_configure_arguments, configure

    (tmp_path / "config.toml").unlink()
    parser = argparse.ArgumentParser()
    add_configure_arguments(parser)
    with pytest.raises(InputError, match="^device=gpu: not auto, cpu, cuda, cuda:N or mps$"):
        configure(parser.parse_args(["--device", "gpu"]))
    assert not (tmp_path / "config.toml").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_configure_refuses_a_model_version_that_is_not_released_and_stores_nothing(
    machine, tmp_path
):
    import argparse

    from formfactory._cli.configure import add_configure_arguments, configure

    (tmp_path / "config.toml").unlink()
    parser = argparse.ArgumentParser()
    add_configure_arguments(parser)
    with pytest.raises(InputError, match="is not a released checkpoint"):
        configure(parser.parse_args(["--model", "pet-rho-omol-l:9.9"]))
    assert not (tmp_path / "config.toml").exists()


@pytest.mark.skipif(os.name == "nt", reason="POSIX executables")
def test_bare_configure_without_shelxl_says_how_to_give_it_and_not_where_shelxle_looks(
    tmp_path, monkeypatch, capsys
):
    import argparse

    from formfactory._cli.configure import add_configure_arguments, configure

    _isolate(monkeypatch, tmp_path)
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    for var in ("FORMFACTORY_MODEL", "FORMFACTORY_SHELXL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr("formfactory.model.fetch.model_file", lambda model: f"/cache/{RELEASED}")
    parser = argparse.ArgumentParser()
    add_configure_arguments(parser)
    configure(parser.parse_args([]))
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (
        "SHELXL not found on the path, beside ShelXle or in the usual install "
        "folders; give it with formfactory configure --shelxl PATH"
    )
    assert "shelxl = not set (default)" in lines
    assert not [line for line in lines if "ShelXle to" in line]
