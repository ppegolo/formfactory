"""``formfactory configure``: write the machine settings file and find SHELXL and the model."""

from __future__ import annotations

import argparse
import os
import shutil
import sys
from pathlib import Path

from formfactory.core.errors import InputError
from formfactory.core.settings import (
    KEYS,
    MODELS,
    config_path,
    machine_settings,
    read_config,
    write_config,
)

#: The machine settings: the machine keys of ``KEYS``, each also the name of its environment
#: variable (``FORMFACTORY_<KEY>``), its settings-file key and its option here.
_MACHINE = {name: key for name, key in KEYS.items() if key.kind == "machine"}


def _program_names() -> list[str]:
    """The file names SHELXL goes by on this platform."""
    return ["shelxl.exe", "shelxl64.exe"] if sys.platform == "win32" else ["shelxl", "shelxl64"]


def _install_folders() -> list[Path]:
    """The folders where SHELXL or ShelXle is usually installed on this platform."""
    home = Path.home()
    if sys.platform == "win32":
        roots = [
            Path(os.environ.get(var, default))
            for var, default in (
                ("ProgramFiles", r"C:\Program Files"),
                ("ProgramFiles(x86)", r"C:\Program Files (x86)"),
            )
        ]
        folders = [Path(r"C:\SHELX"), Path(r"C:\SAXI"), Path(r"C:\wingx\bin")]
        for root in roots:
            folders += [root / "SHELX", root / "ShelXle", root / "WinGX" / "bin"]
        return folders + [home / "SHELX"]
    if sys.platform == "darwin":
        return [
            Path("/Applications/ShelXle.app/Contents/MacOS"),
            Path("/Applications/shelx"),
            Path("/usr/local/bin"),
            Path("/opt/homebrew/bin"),
            home / "shelx",
            home / "bin",
        ]
    return [
        Path("/usr/local/bin"),
        Path("/usr/local/shelx"),
        Path("/opt/shelx"),
        Path("/opt/shelxle"),
        home / "shelx",
        home / "bin",
        home / ".local" / "bin",
    ]


def _shelxl_note() -> str:
    """The line that tells where to point ShelXle."""
    program = Path(os.path.abspath(sys.argv[0]))
    return (
        f"Set the SHELXL path in ShelXle to: "
        f"{program.with_name('formfactory-shelxl' + program.suffix)}"
    )


def find_shelxl() -> str | None:
    """Find the SHELXL executable.

    Checked in this order, the first hit wins: the path (``shelxl``, ``shelxl64``, with
    ``.exe`` on Windows); the folder of ``shelxle`` if that is on the path; then the install
    folders of ``_install_folders`` for this platform.

    Returns:
        The path of the executable, or ``None``.
    """
    names = _program_names()
    for name in names:
        hit = shutil.which(name)
        if hit:
            return str(Path(hit).resolve())
    shelxle = shutil.which("shelxle")
    beside = [Path(shelxle).resolve().parent] if shelxle else []
    for folder in [*beside, *_install_folders()]:
        for name in names:
            candidate = folder / name
            if candidate.is_file() and os.access(candidate, os.X_OK):
                return str(candidate.resolve())
    return None


def add_configure_arguments(
    parser: argparse.ArgumentParser,
    title: str = "this machine's settings (stored in the settings file)",
) -> None:
    """Add the options of ``configure``: one per machine setting.

    Args:
        parser: ``formfactory configure``, or ``formfactory-shelxl``.
        title: The title of their group in ``--help``.
    """
    machine = parser.add_argument_group(title)
    for name, key in _MACHINE.items():
        machine.add_argument(f"--{name}", help=key.help)


def configure(args: argparse.Namespace) -> None:
    """Merge the machine settings into the settings file, show it, and say where ShelXle looks.

    The line on ShelXle comes last, once the setup has succeeded with a SHELXL set.

    Every machine setting is printed with the value in effect and where it comes from: the
    default, the settings file or its ``FORMFACTORY_<KEY>`` environment variable.

    With no setting given at all (``formfactory configure``), this is the whole setup: SHELXL
    is looked up with ``find_shelxl`` unless one is already set, and the
    density model is downloaded into the Hugging Face cache unless it is there. A model given by
    name is downloaded the same way, before anything is stored, so that a model that cannot be
    downloaded (``formfactory.model.fetch.model_file`` refuses it) leaves the settings file as it
    was.

    Args:
        args: One attribute per machine setting (``add_configure_arguments``), ``None``
            where not given.

    Raises:
        InputError: A value is refused as the setting's flag refuses it, a model or SHELXL file
            does not exist, or the model cannot be downloaded.
    """
    given = {key: getattr(args, key) for key in _MACHINE if getattr(args, key) is not None}
    bare = not given
    for key, value in given.items():
        _MACHINE[key].check(key, value)
        locate = _MACHINE[key].locate
        if locate:
            located = locate(value)
            if located is None:
                raise InputError(f"--{key} {value}: no such file")
            given[key] = located
    if bare and not machine_settings({})["shelxl"][0]:
        found = find_shelxl()
        if found:
            given["shelxl"] = found
            print(f"found SHELXL: {found}")
        else:
            print(
                "SHELXL not found on the path, beside ShelXle or in the usual install "
                "folders; give it with formfactory configure --shelxl PATH"
            )
    model = given["model"] if "model" in given else machine_settings({})["model"][0]
    fetched = None
    if (bare or "model" in given) and model.lower().partition(":")[0] in MODELS:
        from formfactory.model.fetch import model_file

        fetched = model_file(model)
    if given or not read_config():
        write_config(given)
    else:
        print(
            f"settings in {config_path()}: "
            + ", ".join(f"{k} = {v}" for k, v in read_config().items())
        )
    resolved = machine_settings({})
    for key in _MACHINE:
        value, origin = resolved[key]
        where = {"config": "settings file", "environment": f"FORMFACTORY_{key.upper()}"}
        print(f"{key} = {'not set' if value is None else value} ({where.get(origin, origin)})")
    if fetched:
        print(f"density model {model}: {fetched}")
    if resolved["shelxl"][0]:
        print(_shelxl_note())
