"""Build the goldens of the table route from stored density coefficients, on the glycine fixture.

``rho_coeffs.npy`` holds the coefficients the L model predicts for the glycine cell of ``m.ins``.
Every other golden below is computed from them with ``tests/helpers.StoredDensity`` standing in
for the model, so ``tests/test_golden_table.py`` needs no checkpoint and runs on every platform.

    CUDA_VISIBLE_DEVICES="" python tools/make_glycine_stored_density.py [--coefficients]

Without ``--coefficients`` the goldens are rebuilt from the stored coefficients, which is what a
deliberate change of the numerics needs. ``--coefficients`` first predicts them again with the L
model's checkpoint (``models/pet-rho-omol-nospin-l-v1.0.0.ckpt``).

Written files, all in ``tests/data/glycine``:

* ``rho_coeffs.npy``: the charge-normalised RI coefficients of the cell, ``(nao,)``.
* ``rho_table.npz``: :func:`formfactory.formfactors.scattering.ml.expansion_form_factors` at the
  first 100 ``q`` of ``m08.hkl``, asymmetric-unit columns.
* ``rho_abin.npy``: :func:`formfactory.tables.fab.aspherical_term` on the first 100
  reflections of ``m08.hkl``.
* ``rho.fab``: the ``.fab`` file :func:`formfactory.shelxl.abin.make_fab` writes for
  ``m.ins`` with those 100 reflections.
* ``rho.tsc``: :func:`formfactory.tables.tsc.write_ml_tsc` on the first 20 reflections of
  ``m08.hkl``, titled ``glycine``.
"""

from __future__ import annotations

import shutil
import sys
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "glycine"
sys.path.insert(0, str(DATA.parents[1]))
from _workspace import L_MODEL as MODEL  # noqa: E402
from helpers import StoredDensity  # noqa: E402

from formfactory.core.settings import Settings  # noqa: E402

SETTINGS = Settings.resolve(radiation="xray", device="cpu")


def _structure() -> Structure:
    from formfactory.structure.shelx import read_shelx

    return read_shelx(DATA / "m.ins")


def _hkl_subset(n: int) -> np.ndarray:
    from formfactory.structure.shelx import read_hkl

    return read_hkl(DATA / "m08.hkl").hkl[:n]


def make_coefficients() -> None:
    """Write ``rho_coeffs.npy``."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    model = load_density_model(str(MODEL), "cpu")
    predict, predicted = model.predict_systems, []

    def recording(system: Any, **kwargs: Any) -> Any:
        density = predict(system, **kwargs)
        predicted.append(density[0])
        return density

    model.predict_systems = recording
    expansion_form_factors(_structure(), model, 1.0, settings=SETTINGS)
    coeffs = np.asarray(predicted[-1].coeffs, dtype=np.float64)
    np.save(DATA / "rho_coeffs.npy", coeffs)
    print(f"coefficients: {coeffs.shape}")


def make_table() -> None:
    """Write ``rho_table.npz``."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors

    structure = _structure()
    q = structure.cell.q(_hkl_subset(100))
    provider = expansion_form_factors(
        structure, StoredDensity(), float(np.linalg.norm(q, axis=1).max()), settings=SETTINGS
    )
    values = provider(q)
    np.savez(DATA / "rho_table.npz", q=q, values=values)
    print(f"table: {values.shape}")


def make_abin() -> None:
    """Write ``rho_abin.npy``."""
    from formfactory.tables.fab import aspherical_term

    delta = aspherical_term(_structure(), _hkl_subset(100), StoredDensity(), settings=SETTINGS)
    np.save(DATA / "rho_abin.npy", delta)
    print(f"abin: {delta.shape}, max |delta| {np.abs(delta).max():.6g}")


def make_fab() -> None:
    """Write ``rho.fab``."""
    from formfactory.shelxl.abin import make_fab as write

    with tempfile.TemporaryDirectory() as tmp:
        ins = Path(tmp) / "g.ins"
        shutil.copy(DATA / "m.ins", ins)
        lines = (DATA / "m08.hkl").read_text().splitlines()[:100]
        ins.with_suffix(".hkl").write_text("\n".join(lines) + "\n")
        write(ins, SETTINGS, model=StoredDensity())
        shutil.copy(ins.with_suffix(".fab"), DATA / "rho.fab")
    print("fab: written")


def make_tsc() -> None:
    """Write ``rho.tsc``."""
    from formfactory.tables.tsc import write_ml_tsc

    write_ml_tsc(
        DATA / "rho.tsc",
        _structure(),
        _hkl_subset(20),
        StoredDensity(),
        settings=SETTINGS,
        title="glycine",
        olex2_labels=False,
    )
    print("tsc: written")


def main() -> None:
    """Write every golden (the coefficients only with ``--coefficients``)."""
    if "--coefficients" in sys.argv[1:]:
        make_coefficients()
    make_table()
    make_abin()
    make_fab()
    make_tsc()


if __name__ == "__main__":
    main()
