"""Refinement statistics from a per-reflection table.

The table comes from
``formfactory.refine.engine.refinement.objective.Objective.reflection_table`` or a saved
``reflections.npz``: statistics in resolution shells and the most disagreeable reflections,
SHELXL's analysis of variance, a weighting-scheme suggestion and the data completeness.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.structure.symmetry import hkl_from_code

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure


def _r1(fo2: np.ndarray, fc2: np.ndarray, extinction: np.ndarray) -> float | None:
    """Unweighted R1 with the extinction taken out of F_o^2 and F_c^2, as SHELXL reports it."""
    fo = np.sqrt(np.clip(fo2 / extinction, 0, None))
    fc = np.sqrt(np.clip(fc2 / extinction, 0, None))
    return float(np.abs(fo - fc).sum() / fo.sum()) if fo.sum() else None


def shells(table: dict, n_shells: int = 10) -> list[dict]:
    """Reflection statistics binned into resolution shells.

    R1 (observed and all, with the extinction taken out as in
    ``formfactory.refine.engine.refinement.objective.Objective.fit``), wR2, ``<F_o^2/sigma>``
    and the scale ratio ``sum F_o^2 / sum F_c^2`` in ``n_shells`` resolution shells of equal
    reciprocal volume (equal counts for complete data), work reflections only, lowest resolution
    first.

    Args:
        table: Per-reflection table
            (``formfactory.refine.engine.refinement.objective.Objective.reflection_table`` or a
            saved ``reflections.npz``).
        n_shells: Number of resolution shells.

    Returns:
        One row per non-empty shell.
    """
    work, fo2, fc2, sig, d = _work(table)
    w, obs = np.asarray(table["weight"])[work], np.asarray(table["observed"])[work]
    eps = np.asarray(table["extinction"])[work]
    s3 = d**-3.0  # uniform in reciprocal volume
    edges = np.linspace(s3.min(), s3.max(), n_shells + 1)
    which = np.clip(np.searchsorted(edges, s3, side="right") - 1, 0, n_shells - 1)
    rows = []
    for k in range(n_shells):
        m = which == k
        if not m.any():
            continue
        o = m & obs
        rows.append(
            {
                "d_max": float(d[m].max()),
                "d_min": float(d[m].min()),
                "n": int(m.sum()),
                "n_obs": int(o.sum()),
                "R1": _r1(fo2[o], fc2[o], eps[o]),
                "R1_all": _r1(fo2[m], fc2[m], eps[m]),
                "wR2": float(
                    np.sqrt((w[m] * (fo2[m] - fc2[m]) ** 2).sum() / (w[m] * fo2[m] ** 2).sum())
                ),
                "I_sigma": float(np.mean(fo2[m] / np.where(sig[m] > 0, sig[m], np.inf))),
                "Fo2_Fc2": float(fo2[m].sum() / fc2[m].sum()) if fc2[m].sum() else None,
            }
        )
    return rows


def disagreeable(table: dict, n: int = 20) -> list[dict]:
    """The ``n`` most disagreeable reflections as in SHELXL's output, worst first.

    Largest ``|F_o^2 - F_c^2| / sigma`` (a flag for outliers, beam-stop shadow, twinning).

    Args:
        table: Per-reflection table, as for ``shells``.
        n: Number of reflections returned.

    Returns:
        One row per reflection (``h k l``, ``Fo2``, ``Fc2``, ``delta_sigma``, ``d``, ``free``).
    """
    order = np.argsort(-np.abs(np.asarray(table["delta"])))[:n]
    return [
        {
            "h": int(table["hkl"][i][0]),
            "k": int(table["hkl"][i][1]),
            "l": int(table["hkl"][i][2]),
            "Fo2": float(table["fo2"][i]),
            "Fc2": float(table["fc2"][i]),
            "delta_sigma": float(table["delta"][i]),
            "d": float(table["d"][i]),
            "free": not bool(table["work"][i]),
        }
        for i in order
    ]


def _goof(w: np.ndarray, delta2: np.ndarray, n_total: int, n_parameters: int) -> float:
    """Group goodness of fit sqrt(<w delta^2> N / (N - p)), as SHELXL tabulates it."""
    return float(np.sqrt(np.mean(w * delta2) * n_total / max(n_total - n_parameters, 1)))


def _work(table: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Work-reflection mask, F_o^2, F_c^2, sigma and d, in one pass."""
    work = np.asarray(table["work"], dtype=bool)
    fo2, fc2 = np.asarray(table["fo2"])[work], np.asarray(table["fc2"])[work]
    return work, fo2, fc2, np.asarray(table["sigma"])[work], np.asarray(table["d"])[work]


def analysis_of_variance(table: dict, n_groups: int = 10) -> dict[str, list[dict]]:
    """SHELXL's analysis of variance over the work reflections.

    GooF and ``K = <F_o^2> / <F_c^2>`` in groups of equal count by ``F_c / F_c(max)`` and by
    resolution (lowest first). A good weighting scheme leaves GooF flat near 1 across the
    ``F_c`` groups; ``K`` drifting with resolution points at ADP or form-factor problems.

    Args:
        table: Per-reflection table, as for ``shells``.
        n_groups: Number of groups in each grouping.

    Returns:
        ``{"fc": [...], "resolution": [...]}``, one row per group in each grouping.
    """
    work, fo2, fc2, _, d = _work(table)
    w = np.asarray(table["weight"])[work]
    delta2 = (fo2 - fc2) ** 2
    n, p = len(fo2), int(table["n_parameters"])
    fc = np.sqrt(np.clip(fc2, 0, None))
    out = {}
    for key, value in (("fc", fc / fc.max()), ("resolution", -d)):
        order = np.argsort(value, kind="stable")
        rows = []
        for idx in np.array_split(order, n_groups):
            if not len(idx):
                continue
            row: dict[str, Any] = (
                {"Fc/Fc(max)": float(value[idx].min())}
                if key == "fc"
                else {"d_max": float(d[idx].max()), "d_min": float(d[idx].min())}
            )
            row.update(
                {
                    "n": int(len(idx)),
                    "GooF": _goof(w[idx], delta2[idx], n, p),
                    "K": float(fo2[idx].mean() / fc2[idx].mean()) if fc2[idx].mean() > 0 else None,
                }
            )
            rows.append(row)
        out[key] = rows
    return out


def suggest_weights(
    table: dict, n_groups: int = 10, a_max: float = 0.3, a_step: float = 0.002
) -> dict:
    """The weighting scheme that flattens the GooF across ``F_c`` groups.

    The SHELX weighting scheme ``w = 1 / (sigma^2 + (aP)^2 + b k e P)`` (engine convention,
    data units, ``P = (max(F_o^2, 0) + 2 F_c^2) / 3``, ``e`` the extinction factor) that
    makes the overall GooF 1 with the flattest GooF across ``F_c / F_c(max)`` groups, as
    SHELXL's recommended WGHT: ``a`` on a grid, ``b >= 0`` solved for the overall GooF.

    The criterion is this module's, not SHELXL's: SHELXL's recommended WGHT, iterated to
    self-consistency, neither targets GooF 1 nor the flattest groups.

    Args:
        table: Per-reflection table.
        n_groups: Number of ``F_c`` groups scoring the flatness of the GooF.
        a_max: Upper bound of the grid searched for ``a``.
        a_step: Grid step for ``a``.

    Returns:
        ``{"a", "b", "spread"}`` for the suggested scheme (``spread`` the rms deviation of the
        group GooF values from 1), plus ``{"a_current", "b_current", "spread_current"}`` for
        the scheme already in ``table``.
    """
    work, fo2, fc2, sig, _ = _work(table)
    ke = float(table["scale"]) * np.asarray(table["extinction"])[work]
    n, p = len(fo2), int(table["n_parameters"])
    big_p = (np.clip(fo2, 0, None) + 2 * fc2) / 3
    delta2 = (fo2 - fc2) ** 2
    fc = np.sqrt(np.clip(fc2, 0, None))
    groups = np.array_split(np.argsort(fc, kind="stable"), n_groups)
    sig2 = sig**2

    def overall(a: float, b: float) -> float:
        return np.sum(delta2 / (sig2 + (a * big_p) ** 2 + b * ke * big_p)) / max(n - p, 1)

    def spread(a: float, b: float) -> float:
        w = 1 / (sig2 + (a * big_p) ** 2 + b * ke * big_p)
        g = np.array([_goof(w[i], delta2[i], n, p) for i in groups if len(i)])
        return float(np.sqrt(np.mean((g - 1) ** 2)))

    def solve_b(a: float) -> float:  # the b of overall GooF 1 with a; 0 if a alone gives <= 1
        if overall(a, 0.0) <= 1:
            return 0.0
        lo, hi = 0.0, 1.0
        while overall(a, hi) > 1:
            hi *= 4
            if hi > 1e8:
                break
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            lo, hi = (mid, hi) if overall(a, mid) > 1 else (lo, mid)
        return hi

    best = min(
        ((float(a), solve_b(a)) for a in np.arange(0.0, a_max + 1e-12, a_step)),
        key=lambda ab: spread(*ab),
    )
    a0, b0 = np.asarray(table["weight_ab"], dtype=float)
    return {
        "a": best[0],
        "b": best[1],
        "spread": spread(*best),
        "a_current": float(a0),
        "b_current": float(b0),
        "spread_current": spread(float(a0), float(b0)),
    }


def completeness(
    structure: Structure,
    hkl: np.ndarray,
    n_shells: int = 10,
    d_range: tuple[float, float] | None = None,
) -> dict:
    """Completeness of a reflection list against the possible reflections.

    Measured unique reflections against those possible (Laue group, systematic absences
    removed) in the ``n_shells`` equal-volume resolution shells of ``shells``, and overall.

    Args:
        structure: Structure providing the cell and space-group symmetry.
        hkl: Measured Miller indices.
        n_shells: Number of resolution shells.
        d_range: ``(d_min, d_max)``; defaults to the range spanned by ``hkl``.

    Returns:
        ``{"shells": [...], "measured", "possible", "completeness", "d_min", "d_max"}``.
    """
    laue = structure.operations.laue
    cell = structure.cell
    hkl = np.asarray(hkl, dtype=np.int64)

    def d_of(h: np.ndarray) -> np.ndarray:
        return 2 * np.pi / np.linalg.norm(cell.q(h), axis=1)

    hkl = hkl[np.any(hkl != 0, axis=1)]
    d = d_of(hkl)
    d_min, d_max = d_range if d_range is not None else (d.min(), d.max())
    lim = np.floor(cell.lengths / d_min).astype(int)
    kk, ll = np.meshgrid(
        np.arange(-lim[1], lim[1] + 1), np.arange(-lim[2], lim[2] + 1), indexing="ij"
    )
    possible, possible_d = [], []
    for h in range(0, lim[0] + 1):  # h >= 0: the Laue group holds the inversion
        block = np.stack([np.full(kk.size, h), kk.ravel(), ll.ravel()], axis=1)
        block = block[np.any(block != 0, axis=1)]
        db = d_of(block)
        keep = (db >= d_min - 1e-9) & (db <= d_max + 1e-9)
        block, db = block[keep], db[keep]
        block_keys = laue.orbit_key(block)
        _, first = np.unique(block_keys, return_index=True)
        possible.append(block_keys[first])
        possible_d.append(db[first])
    keys = np.concatenate(possible)
    keys, first = np.unique(keys, return_index=True)  # orbits crossing h slices
    pd = np.concatenate(possible_d)[first]
    allowed = ~structure.operations.absent(hkl_from_code(keys))
    keys, pd = keys[allowed], pd[allowed]
    in_range = (d >= d_min - 1e-9) & (d <= d_max + 1e-9)
    measured = np.intersect1d(np.unique(laue.orbit_key(hkl[in_range])), keys)
    s3, s3_measured = pd**-3.0, d_of(hkl_from_code(measured)) ** -3.0
    edges = np.linspace(d_max**-3.0, d_min**-3.0, n_shells + 1)
    rows = []
    for k in range(n_shells):
        lo, hi = edges[k], edges[k + 1]
        n_possible = int(((s3 >= lo) & ((s3 < hi) | (k == n_shells - 1))).sum())
        n_measured = int(((s3_measured >= lo) & ((s3_measured < hi) | (k == n_shells - 1))).sum())
        rows.append(
            {
                "d_max": float(lo ** (-1 / 3)),
                "d_min": float(hi ** (-1 / 3)),
                "measured": n_measured,
                "possible": n_possible,
                "completeness": n_measured / n_possible if n_possible else None,
            }
        )
    return {
        "shells": rows,
        "measured": int(len(measured)),
        "possible": int(len(keys)),
        "completeness": len(measured) / len(keys) if len(keys) else None,
        "d_min": float(d_min),
        "d_max": float(d_max),
    }
