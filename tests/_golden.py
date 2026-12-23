"""Stored outputs that later code must reproduce, in ``data/density_arrays.npz``.

A deliberate change of the numerics regenerates them with
``FORMFACTORY_REGENERATE_GOLDEN=1 python -m pytest tests``; say so in the pull request.
"""

import os
from pathlib import Path

import numpy as np

STORE = Path(__file__).parent / "data" / "density_arrays.npz"


def check(key: str, got: np.ndarray, rtol: float = 1e-10) -> None:
    """Compare ``got`` with the stored array ``key``, or store it when regenerating."""
    got = np.asarray(got)
    if os.environ.get("FORMFACTORY_REGENERATE_GOLDEN") == "1":
        stored = dict(np.load(STORE)) if STORE.exists() else {}
        stored[key] = got
        np.savez_compressed(STORE, **stored)
        return
    want = np.load(STORE)[key]
    np.testing.assert_allclose(got, want, rtol=rtol, atol=rtol * np.abs(want).max())
