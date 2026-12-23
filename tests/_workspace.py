"""Location of the density checkpoint and data sets that the gated tests need.

``FORMFACTORY_TEST_WORKSPACE`` points to a directory with ``models/``, ``runs/`` and ``data/``;
without it there is no workspace. The density checkpoint is the released file (``RELEASED``) in
``models/`` of the workspace if it has one, else the copy that ``formfactory fetch-model`` left in
the download cache; nothing is downloaded. Tests whose inputs are missing are skipped with a reason
that names the variable; the tests marked ``model`` fail instead when ``pytest -m model`` asks for
them (``conftest.py``). Tests of the model's plumbing use the ``tiny_model`` fixture
(``conftest.py``) instead of the checkpoint.
"""

import os
import shutil
from pathlib import Path

import pytest

from formfactory.core.errors import InputError
from formfactory.model.fetch import model_file

#: File name of the released checkpoint of model L
RELEASED = "pet-rho-omol-nospin-l-v1.0.0.ckpt"
WORKSPACE = Path(os.environ.get("FORMFACTORY_TEST_WORKSPACE") or "/nonexistent-test-workspace")


def _find_model() -> Path:
    """The workspace checkpoint, else the cached download; a path that does not exist if neither."""
    in_workspace = WORKSPACE / "models" / RELEASED
    if in_workspace.exists():
        return in_workspace
    try:
        return Path(model_file("pet-rho-omol-l:1.0.0", download=False))
    except InputError:
        return in_workspace


L_MODEL = _find_model()
HINT = "set FORMFACTORY_TEST_WORKSPACE"
SHELXL_BIN = os.environ.get("FORMFACTORY_SHELXL") or shutil.which("shelxl")
NO_SHELXL = "no SHELXL binary (set FORMFACTORY_SHELXL)"
NO_MODEL = (
    f"no density checkpoint: put models/{RELEASED} in the directory that "
    "FORMFACTORY_TEST_WORKSPACE names, or run `formfactory fetch-model pet-rho-omol-l`"
)


def model_gated(test):
    """Mark ``test`` as ``model`` and ``full``: it needs the checkpoint (``conftest.py`` skips or
    fails it)."""
    return pytest.mark.full(pytest.mark.model(test))


def shelxl_gated(test):
    """Mark ``test`` as ``full`` and skip it without a SHELXL binary."""
    return pytest.mark.full(pytest.mark.skipif(not SHELXL_BIN, reason=NO_SHELXL)(test))
