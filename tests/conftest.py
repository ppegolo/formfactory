"""Fixtures shared by the test modules: a tiny density model, a stand-in for SHELXL and the
models and engines the engine tests start from."""

import hashlib
import logging
import os
import re
import shutil
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import pytest
from _alanine import INS
from _workspace import L_MODEL, NO_MODEL, RELEASED
from helpers import DATA, cache_in

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.shelx import read_hkl, read_shelx

FAKE_SHELXL = """\
import os
import sys
from pathlib import Path

name = next(a for a in sys.argv[1:] if not a.startswith("-"))
ins = Path(name + ".ins").read_text()
print(" +  fake SHELXL", " ".join(sys.argv[1:]))
if "ABIN" in ins.split() and not Path(name + ".fab").exists():
    sys.exit(print(" ** Cannot open file " + name + ".fab **") or 1)
calls = Path(name + ".fake_calls")
call = int(calls.read_text()) if calls.exists() else 0
calls.write_text(str(call + 1))
shifts = [float(s) for s in os.environ.get("FAKE_SHELXL_SHIFTS", "0").split(",")]
shift = shifts[min(call, len(shifts) - 1)]
lines = [l for l in ins.split("\\n") if not l.startswith("    created by SHELXL")]
lines.insert(1, f"    created by SHELXL-fake at 00:00:{call:02d} on 01-Jan-2026")
a = next(float(l.split()[2]) for l in lines if l.startswith("CELL"))
unit = next(i for i, l in enumerate(lines) if l.startswith("UNIT"))
atom = next(i for i in range(unit + 1, len(lines)) if len(lines[i].split()) > 4
            and lines[i].split()[1].isdigit() and "." in lines[i].split()[2])
parts = lines[atom].split()
lines[atom] = lines[atom].replace(parts[2], f"{float(parts[2]) + shift / a:.8f}", 1)
lines = [l for l in lines if not l.startswith("REM R1 =")]
lines.insert(len(lines) - (lines[-1] == ""),
             "REM R1 =  0.0500 for    100 Fo > 4sig(Fo)  and  0.0600 for all    120 data")
Path(name + ".res").write_text("\\n".join(lines))
Path(name + ".lst").write_text(
    " R1 =  0.0500 for    100 Fo > 4sig(Fo)  and  0.0600 for all    120 data\\n"
    " wR2 =  0.1200,  GooF = S =   1.000,  Restrained GooF =   1.000  for all data\\n")
"""


def pytest_configure(config):
    """Point the settings file at a file that does not exist before the tests are collected, so
    that nothing the suite resolves, at collection or in a fixture of any scope, reads the user's.
    """
    os.environ["FORMFACTORY_CONFIG"] = str(
        Path(tempfile.gettempdir()) / f"formfactory-tests-{os.getpid()}" / "none.toml"
    )


def pytest_runtest_setup(item):
    """Skip a ``model`` test without the checkpoint; fail it when ``-m`` selects the model tests."""
    if item.get_closest_marker("model") and not L_MODEL.exists():
        expression = item.config.option.markexpr
        if re.search(r"\bmodel\b", expression) and not re.search(r"\bnot\s+model\b", expression):
            pytest.fail(NO_MODEL, pytrace=False)
        pytest.skip(NO_MODEL)


@pytest.fixture(autouse=True)
def fresh_experimental_notices():
    """Let every test see the experimental notices, which a process logs once."""
    from formfactory.core import experimental

    experimental._announced.clear()


@pytest.fixture(autouse=True)
def torch_threads():
    """Put torch's thread count and deterministic mode back after a test: ``compare_one`` of
    ``tools/compare_shelxl.py`` sets one thread, and a ``--deterministic`` run the mode."""
    import torch

    threads, deterministic = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    yield
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(deterministic)


@pytest.fixture(autouse=True)
def no_settings_file(tmp_path, monkeypatch):
    """Point the settings file at ``tmp_path / "none.toml"``, so that no test reads the user's."""
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "none.toml"))


@pytest.fixture
def machine(tmp_path, monkeypatch):
    """A settings file with every machine key, and the environment cleared of them."""
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    for var in ("FORMFACTORY_MODEL", "FORMFACTORY_SHELXL", "FORMFACTORY_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    (tmp_path / "config.toml").write_text(
        'model = "config.pt"\nshelxl = "/opt/shelxl"\ndevice = "cuda:1"\n'
    )
    return monkeypatch


@pytest.fixture(autouse=True)
def no_exec(monkeypatch):
    """Make ``os.execv*`` raise, so that an unmocked drop-in call cannot replace the test process
    and end the run with exit status 0."""

    def refuse(*args, **kwargs):
        raise AssertionError("os.exec* would replace the test process; mock it")

    for name in ("execv", "execve", "execvp", "execvpe"):
        monkeypatch.setattr(os, name, refuse)


@pytest.fixture(scope="session")
def tiny_model(tmp_path_factory):
    """A random-weight density model with the real checkpoint's interface (``_tiny_model.py``)."""
    from _tiny_model import write_tiny_model

    return write_tiny_model(tmp_path_factory.mktemp("model") / "tiny.pt")


@pytest.fixture(scope="session")
def tiny_pet(tmp_path_factory):
    """The exported model of ``data/tiny-pet.ckpt``: a random-weight PET in the layout of the
    released density model (``tools/make_tiny_pet.py``), exported as any checkpoint is."""
    from formfactory.model.export import exported

    with pytest.MonkeyPatch.context() as patch:
        cache_in(patch, tmp_path_factory.mktemp("cache"))
        return exported(str(DATA.parent / "tiny-pet.ckpt"))


@pytest.fixture
def loads(tmp_path, monkeypatch, tiny_model):
    """The paths metatrain was asked to load. Its loader is replaced by one that exports the tiny
    model, logs on the root logger as metatrain does, and refuses a file that starts with
    ``junk``; the cache of the exported models is ``tmp_path / "cache"``."""
    import metatrain.utils.io

    calls = []

    def load_model(path):
        calls.append(path)
        logging.info("using the best model")
        if Path(path).read_bytes().startswith(b"junk"):
            raise ValueError("no checkpoint\nwith a second line")
        return SimpleNamespace(
            export=lambda: SimpleNamespace(save=lambda to: shutil.copy(tiny_model, to))
        )

    monkeypatch.setattr(metatrain.utils.io, "load_model", load_model)
    cache_in(monkeypatch, tmp_path / "cache")
    return calls


@pytest.fixture
def fake_shelxl(tmp_path_factory):
    """An executable in place of SHELXL: it writes ``<name>.res`` and a ``<name>.lst`` with fixed
    statistics, and stops like SHELXL when ``ABIN`` has no ``.fab``. The ``.res`` is the ``.ins``
    with a time stamp of its own under ``TITL``, as SHELXL writes one, and with the first atom
    moved along ``a`` by the next entry (Å, one per call, the last one repeating) of the
    comma-separated ``FAKE_SHELXL_SHIFTS``; without it nothing moves."""
    directory = tmp_path_factory.mktemp("shelxl")
    script = directory / "shelxl.py"
    script.write_text(FAKE_SHELXL)
    if os.name == "nt":
        binary = directory / "shelxl.cmd"
        binary.write_text(f'@"{sys.executable}" "{script}" %*\n')
    else:
        binary = directory / "shelxl"
        binary.write_text(f"#!{sys.executable}\n{FAKE_SHELXL}")
        binary.chmod(0o755)
    return str(binary)


class Hub:
    """A stand-in for the Hugging Face hub: a cache directory and a switch for the network.

    Attributes:
        cache: The hub cache directory.
        cached: Where the density model ``pet-rho-omol-l`` lives in the cache.
        online: Whether a request reaches the hub.
        calls: ``local_files_only`` of each download request.
        local_dirs: ``local_dir`` of each download request.
        model: The file a download copies, or ``None`` for placeholder bytes.
        sha256: The released SHA-256 by file name, that of what a download copies.
    """

    def __init__(self, cache, model=None):
        self.cache, self.online, self.calls, self.local_dirs = cache, True, [], []
        self.cached = cache / "models" / RELEASED
        self.sha256 = {}
        self.model = model

    @property
    def model(self):
        """The file a download copies, or ``None`` for placeholder bytes."""
        return self._model

    @model.setter
    def model(self, path):
        self._model = path
        content = Path(path).read_bytes() if path else b"weights"
        self.sha256[self.cached.name] = hashlib.sha256(content).hexdigest()

    @property
    def downloads(self):
        """The number of requests that went to the network."""
        return self.calls.count(False)

    def install(self):
        """Put the model in the cache, as an earlier download would have."""
        self.cached.parent.mkdir(parents=True, exist_ok=True)
        if self.model:
            shutil.copy(self.model, self.cached)
        else:
            self.cached.write_bytes(b"weights")

    def metadata(self, url):
        """The file metadata the hub returns: a size of 2.5 MB."""
        if not self.online:
            raise ConnectionError("offline")
        return SimpleNamespace(size=2_500_000)

    def download(self, repo, name, subfolder, revision, local_dir, local_files_only):
        """``hf_hub_download``: the cached file, downloaded first unless only the cache is asked."""
        from huggingface_hub.errors import LocalEntryNotFoundError

        from formfactory.model.fetch import MODEL_REVISION

        assert revision == MODEL_REVISION
        self.calls.append(local_files_only)
        self.local_dirs.append(local_dir)
        if local_files_only and not self.cached.exists():
            raise LocalEntryNotFoundError("not in the cache")
        if not local_files_only:
            if not self.online:
                raise ConnectionError("offline")
            self.install()
        return str(self.cached)


@pytest.fixture
def hub(tmp_path, monkeypatch):
    """A :class:`Hub` in place of the Hugging Face hub, with its cache in ``tmp_path / "hf"``."""
    import huggingface_hub
    from huggingface_hub import constants

    from formfactory.model import fetch

    stand_in = Hub(tmp_path / "hf")
    monkeypatch.setattr(constants, "HF_HUB_CACHE", str(stand_in.cache))
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", stand_in.download)
    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", stand_in.metadata)
    monkeypatch.setattr(fetch, "MODEL_SHA256", stand_in.sha256)
    return stand_in


@pytest.fixture
def structure(tmp_path):
    """The alanine-like toy model of ``_alanine.py``."""
    path = tmp_path / "s.ins"
    path.write_text(INS)
    return read_shelx(path)


@pytest.fixture
def glycine_engine():
    """An engine on the CPU for the glycine fixture with spherical atoms."""
    structure = read_shelx(DATA / "m.ins")
    return Engine(
        RefinementProblem.of(structure),
        read_hkl(DATA / "m08.hkl"),
        iam_form_factors(structure),
        device="cpu",
    )


@pytest.fixture
def torch_determinism():
    """Put torch's deterministic mode and the cuBLAS environment back after a test."""
    import torch

    before = torch.are_deterministic_algorithms_enabled()
    with mock.patch.dict(os.environ):
        yield
    torch.use_deterministic_algorithms(before)
