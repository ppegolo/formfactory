"""What produced a result: package versions, git commits, model file hash, device."""

from __future__ import annotations

import hashlib
import importlib.metadata
import os
import platform
import subprocess
from collections.abc import Iterable, Mapping
from functools import lru_cache
from pathlib import Path
from typing import Any

from formfactory.core import native
from formfactory.core.settings import Settings

#: The version of formfactory.
VERSION = importlib.metadata.version("formfactory")

#: The distributions whose versions a run records, those not installed left out.
DEPENDENCIES = ("gemmi", "numpy", "scipy", "metatomic-torch", "metatrain", "vesin")

#: The distributions that export a metatrain checkpoint into the model that is run.
EXPORTERS = ("metatrain", "torch", "metatomic-torch")


def versions(names: Iterable[str]) -> dict[str, str]:
    """The installed version of each distribution of ``names``.

    Args:
        names: Names of distributions.

    Returns:
        ``{name: version}``, those not installed left out.
    """
    out = {}
    for name in names:
        try:
            out[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            pass
    return out


def _git(path: Path) -> dict | None:
    """The HEAD commit of the git repo at ``path`` and its uncommitted changes, or None if not one.

    ``diff`` is the SHA-256 of the changes to ``src`` since the commit, the files git does not
    track included, and empty for a clean tree.
    """

    def git(*args: str) -> bytes:
        return subprocess.run(
            ["git", "-C", str(path), *args], capture_output=True, timeout=10, check=True
        ).stdout

    try:
        head = git("rev-parse", "HEAD").decode().strip()
        diff = git("diff", "HEAD", "--binary", "--", "src")
        untracked = git("ls-files", "--others", "--exclude-standard", "-z", "--", "src")
    except (OSError, subprocess.SubprocessError):
        return None
    digest = hashlib.sha256(diff)
    for name in filter(None, untracked.split(b"\0")):
        digest.update(name + b"\0" + (path / name.decode()).read_bytes())
    dirty = bool(diff or untracked)
    return {"commit": head, "dirty": dirty, "diff": digest.hexdigest() if dirty else ""}


def package_info() -> dict:
    """The version of formfactory and, for a git checkout, its commit.

    Returns:
        ``{"version": ...}``, with ``"git"`` for a git checkout: the ``commit``, whether the
        source has uncommitted changes (``dirty``) and the SHA-256 of those changes (``diff``,
        empty for none).
    """
    out: dict[str, Any] = {"version": VERSION}
    repo = Path(__file__).resolve().parents[3]  # src/formfactory/core/provenance.py -> repo root
    if (repo / ".git").exists():
        out["git"] = _git(repo)
    return out


def code_change(recorded: Mapping[str, Any]) -> str | None:
    """What differs between the formfactory code a result records and the code that runs now.

    Args:
        recorded: The ``formfactory`` entry of the result's provenance, as :func:`package_info`
            gave it.

    Returns:
        ``None`` for the same code: the same version and, for a git checkout, the same commit
        and the same uncommitted changes to the source. Else the first of the three that
        differs, in words.
    """
    info = package_info()
    was_git, git = recorded.get("git") or {}, info.get("git") or {}
    if recorded.get("version") != info["version"]:
        return f"formfactory (was {recorded.get('version')})"
    if was_git.get("commit") != git.get("commit"):
        return f"the formfactory commit (was {was_git.get('commit')})"
    if was_git.get("diff") != git.get("diff"):
        return "the uncommitted changes to the formfactory source"
    return None


@lru_cache(maxsize=8)
def file_sha256(path: str) -> str | None:
    """The SHA-256 hex digest of a file (cached by path), or None if ``path`` is not a file.

    Args:
        path: File to hash.

    Returns:
        The hex digest, or ``None``.
    """
    p = Path(path)
    if not p.is_file():
        return None
    digest = hashlib.sha256()
    with p.open("rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def model_record(checkpoint: str) -> dict[str, Any]:
    """What identifies the density model that a checkpoint gives.

    Args:
        checkpoint: The density model's checkpoint file.

    Returns:
        The ``sha256`` of the file and, for a metatrain checkpoint (``.ckpt``), the versions of
        the ``EXPORTERS`` (``exported_with``), which make the model that is run out of it. Any
        other file is an exported model, run as it is.
    """
    record: dict[str, Any] = {"sha256": file_sha256(checkpoint)}
    if Path(checkpoint).suffix == ".ckpt":
        record["exported_with"] = versions(EXPORTERS)
    return record


def model_change(recorded: Mapping[str, Any], now: Mapping[str, Any]) -> str | None:
    """What differs between the density model a result records and the one that runs now.

    Args:
        recorded: The ``model`` entry of the result, with the keys of :func:`model_record`.
        now: The :func:`model_record` of the checkpoint that runs now.

    Returns:
        ``None`` for the same model: the same checkpoint, exported with the same versions. Else
        what differs, in words.
    """
    if recorded.get("sha256") is None:
        return "the result records no hash of it"
    if recorded["sha256"] != now["sha256"]:
        return "content"
    if recorded.get("exported_with") != now.get("exported_with"):
        was = ", ".join(f"{k} {v}" for k, v in (recorded.get("exported_with") or {}).items())
        return f"the packages that export it (was {was or 'an exported model'})"
    return None


def describe(checkpoint: str, settings: Settings) -> dict[str, Any]:
    """What produced a table: the version, the density model and the settings of the prediction.

    Args:
        checkpoint: The density model's checkpoint file.
        settings: The settings of the run, with the radiation resolved.

    Returns:
        A dict with the ``formfactory`` version, the ``model`` (the ``name`` of its file and its
        :func:`model_record`) and the ``settings`` (``radiation``, then
        :meth:`~formfactory.core.settings.Settings.prediction`).
    """
    return {
        "formfactory": VERSION,
        "model": {"name": Path(checkpoint).name, **model_record(checkpoint)},
        "settings": {"radiation": settings.radiation, **settings.prediction()},
    }


def table_title(stem: str, description: dict[str, Any]) -> str:
    """The title line of a ``.tsc`` table: what ``describe`` says, in one line.

    An electron table also says that its form factors are electron scattering factors, in Angstrom.

    Args:
        stem: Name of the structure.
        description: The result of ``describe``.

    Returns:
        The title.
    """
    model, settings = description["model"], description["settings"]
    title = (
        f"{stem}, formfactory {description['formfactory']}, {model['name']} sha256 "
        f"{model['sha256']}, "
        + ", ".join(
            [
                settings["radiation"],
                *(
                    f"{k}={item}"
                    for k, v in settings.items()
                    if k != "radiation"
                    for item in (v if isinstance(v, list) else [v])
                ),
            ]
        )
    )
    if settings["radiation"] == "electron":
        title += " (electron scattering factors, Angstrom)"
    return title


def provenance(
    *,
    model: str | None = None,
    settings: Settings | None = None,
    device: str | None = None,
) -> dict:
    """Collect provenance info for a run: versions, commits, model hash, host.

    Args:
        model: Path of the density model's checkpoint to hash and record.
        settings: The settings of the run, recorded with the model
            (:meth:`~formfactory.core.settings.Settings.resolve` if omitted).
        device: Torch device string; when it names a CUDA device, the GPU name is recorded too.

    Returns:
        Per-package version/git info (``formfactory``, ``torch``), the version of each of the
        ``DEPENDENCIES`` installed (``packages``), ``gpu``, whether the compiled kernels are in use
        (``kernels``), the model's path and :func:`model_record` and the ``settings`` of the
        prediction (``describe``), the host, the working directory (``cwd``), which the relative
        paths of the run are relative to, and the Python version.

    Raises:
        FileNotFoundError: ``model`` is not a file.
    """
    out: dict[str, Any] = {"formfactory": package_info()}
    try:
        import torch

        out["torch"] = {"version": torch.__version__, "cuda": torch.version.cuda}
        if device and device.startswith("cuda") and torch.cuda.is_available():
            out["gpu"] = torch.cuda.get_device_name(torch.device(device))
    except ImportError:
        pass
    out["packages"] = versions(DEPENDENCIES)
    if model:
        if not Path(model).is_file():
            raise FileNotFoundError(f"the density model checkpoint {model} is not a file")
        described = describe(
            str(Path(model).resolve()), Settings.resolve() if settings is None else settings
        )
        out["model"] = {"path": str(model), **described["model"]}
        del out["model"]["name"]
        out["settings"] = described["settings"]

    out["kernels"] = native.kernels is not None
    out["host"] = platform.node()
    out["cwd"] = os.getcwd()
    out["python"] = platform.python_version()
    return out
