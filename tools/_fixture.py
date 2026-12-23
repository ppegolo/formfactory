"""SHELXL runs, synthetic reflections and ``DISP`` cards for the scripts that build fixtures."""

import itertools
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np

from formfactory.structure.structure import Structure


def run_shelxl(shelxl: str, ins: str, hkl: Path, name: str, work: Path) -> None:
    """Run SHELXL in ``work`` on ``ins`` as ``<name>.ins``, with a copy of ``hkl``."""
    (work / f"{name}.ins").write_text(ins)
    shutil.copy(hkl, work / f"{name}.hkl")
    subprocess.run([shelxl, name], cwd=work, check=True, capture_output=True)


def reflections(structure: Structure, d_min: float) -> np.ndarray:
    """The indices with h, k, l >= 0 and d >= ``d_min`` that the space group does not extinguish."""
    inverse_metric = np.linalg.inv(structure.cell.matrix @ structure.cell.matrix.T)
    limit = int(np.ceil(max(structure.cell.lengths) / d_min))
    hkl = np.array(
        [
            h
            for h in itertools.product(range(limit + 1), repeat=3)
            if any(h) and np.array(h) @ inverse_metric @ np.array(h) <= 1 / d_min**2
        ]
    )
    return hkl[~structure.operations.absent(hkl)]


def noisy_fc2(fcf: Path, seed: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The observed reflections of a ``LIST 4`` ``.fcf``: indices, F_c^2 with noise, sigma.

    The noise is Gaussian with standard deviation ``0.03 F_c^2 + 1``, which is also the sigma.
    """
    rows = [line.split() for line in fcf.read_text().splitlines()]
    rows = [r for r in rows if len(r) == 7 and r[6] == "o"]
    indices = np.array([[int(v) for v in r[:3]] for r in rows])
    fc2 = np.array([float(r[3]) for r in rows])
    sigma = 0.03 * fc2 + 1.0
    return indices, fc2 + np.random.default_rng(seed).normal(size=len(fc2)) * sigma, sigma


def dispersion(cif: str) -> list[str]:
    """``DISP`` cards from the ``_atom_type_scat_source`` loop of a SHELXL ``.cif``."""
    rows = re.findall(r"^ '(\w+)'\s+'\w+'\s+(-?\d+\.\d+)\s+(-?\d+\.\d+)\s*$", cif, re.MULTILINE)
    return [f"DISP ${el} {f1} {f2} 0" for el, f1, f2 in rows]
