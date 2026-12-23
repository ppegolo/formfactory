"""CPU benchmark of the Hirshfeld path with and without the ``formfactory._kernels`` extension.

Builds a synthetic periodic cell (random H/H/C/N/O atoms at 0.02 atoms/Å^3) with random
coefficients and times ``hirshfeld_expansion(density, 2.0, cell=cell)`` on CPU.

Usage: ``python tools/benchmark_kernels.py 50 150`` (one or more atom counts).
"""

from __future__ import annotations

import os
import sys
import time
from collections.abc import Callable

import numpy as np


def _synthetic_cell(n_atoms: int, seed: int = 1) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    length = (n_atoms / 0.02) ** (1.0 / 3.0)
    cell = np.eye(3) * length
    numbers = rng.choice([1, 1, 6, 7, 8], n_atoms)
    positions = rng.random((n_atoms, 3)) * length
    return numbers, positions, cell


def _time(fn: Callable[[], object], repeats: int = 3) -> float:
    """Best of ``repeats`` wall-clock timings of ``fn``, after one untimed warm-up call."""
    fn()
    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        fn()
        best = min(best, time.perf_counter() - start)
    return best


def _bench_formfactory(n_atoms: int, use_kernels: bool) -> float:
    os.environ["FORMFACTORY_NO_KERNELS"] = "" if use_kernels else "1"
    for name in list(sys.modules):
        if name == "formfactory" or name.startswith("formfactory."):
            del sys.modules[name]
    from formfactory.formfactors.partition.hirshfeld import hirshfeld_expansion
    from formfactory.model.basis import AuxBasis
    from formfactory.model.density import RIDensity

    numbers, positions, cell = _synthetic_cell(n_atoms)
    basis = AuxBasis.build(numbers)
    coeffs = np.random.default_rng(2).normal(size=basis.nao) * 0.05
    density = RIDensity(basis, positions, coeffs)
    return _time(lambda: hirshfeld_expansion(density, 2.0, cell=cell))


def main() -> None:
    """Run the benchmark for the atom counts given on the command line (default 50, 150)."""
    sizes = [int(n) for n in sys.argv[1:]] or [50, 150]
    print(f"{'N':>5} {'formfactory+kernels':>15} {'formfactory fallback':>16}")
    for n in sizes:
        t_kernel = _bench_formfactory(n, use_kernels=True)
        t_fallback = _bench_formfactory(n, use_kernels=False)
        print(f"{n:5d} {t_kernel:15.3f} {t_fallback:16.3f}")


if __name__ == "__main__":
    main()
