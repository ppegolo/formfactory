"""Refinement statistics: shells, analysis of variance, suggested weights and completeness."""

import numpy as np
import pytest
from helpers import DATA

from formfactory.structure.shelx import read_hkl, read_shelx


def test_reflection_table_reproduces_the_fit_statistics(glycine_engine):
    from formfactory.refine.engine.outputs.statistics import shells

    glycine_engine.loss.refresh_weights()
    fit = glycine_engine.loss.fit()
    table = glycine_engine.loss.reflection_table()
    w = table["weight"]
    wr2 = np.sqrt((w * (table["fo2"] - table["fc2"]) ** 2).sum() / (w * table["fo2"] ** 2).sum())
    assert abs(wr2 - fit.wR2) < 1e-10
    rows = shells(table, 5)
    assert sum(r["n"] for r in rows) == len(table["fo2"])


def test_one_shell_has_the_r1_of_the_fit_with_extinction(glycine_engine):
    from formfactory.refine.engine.outputs.statistics import shells

    assert glycine_engine.parameters.has_exti
    glycine_engine.loss.refresh_weights()
    fit = glycine_engine.loss.fit()
    (row,) = shells(glycine_engine.loss.reflection_table(), 1)
    assert row["R1"] == pytest.approx(fit.R1, rel=1e-12)
    assert row["R1_all"] == pytest.approx(fit.R1_all, rel=1e-12)


def test_analysis_of_variance_and_suggested_weights(glycine_engine):
    from formfactory.refine.engine.outputs.statistics import analysis_of_variance, suggest_weights

    engine = glycine_engine
    engine.loss.refresh_weights()
    fit = engine.loss.fit()
    table = engine.loss.reflection_table()
    assert int(table["n_parameters"]) == engine.parameters.n_parameters
    assert float(table["scale"]) > 0
    groups = analysis_of_variance(table, 8)
    for rows in groups.values():
        n = np.array([r["n"] for r in rows])
        goof2 = np.array([r["GooF"] ** 2 for r in rows])
        assert n.sum() == fit.n_refl
        assert abs(np.sqrt((n * goof2).sum() / n.sum()) - fit.goof) < 1e-8  # groups average up
    w = suggest_weights(table)
    fo2, fc2, s = table["fo2"], table["fc2"], table["sigma"]
    p = (np.clip(fo2, 0, None) + 2 * fc2) / 3
    ke = float(table["scale"]) * table["extinction"]
    weight = 1 / (s**2 + (w["a"] * p) ** 2 + w["b"] * ke * p)
    n_par = engine.parameters.n_parameters
    goof = np.sqrt((weight * (fo2 - fc2) ** 2).sum() / (len(fo2) - n_par))
    assert abs(goof - 1) < 1e-3 and w["spread"] < w["spread_current"]


def test_completeness_counts_as_shelxl():
    """SHELXL-2025 on m.ins + m08.hkl: 617 unique reflections possible (Laue group) for
    d > 0.800 A; all of them are in the file (SHELXL then rejects one by OMIT)."""
    from formfactory.refine.engine.outputs.statistics import completeness

    hkl = read_hkl(DATA / "m08.hkl").hkl
    c = completeness(read_shelx(DATA / "m.ins"), hkl, 5)
    assert c["possible"] == 617 and c["measured"] == 617
    assert sum(r["possible"] for r in c["shells"]) == 617
    half = completeness(read_shelx(DATA / "m.ins"), hkl[::2], 5, (c["d_min"], c["d_max"]))
    assert half["measured"] == 309 and half["possible"] == 617


@pytest.mark.full
@pytest.mark.parametrize("name, possible, found", [("DLASP", 11326, 7138), ("ACET23K", 379, 379)])
def test_completeness_on_centred_lattices_as_shelxl(name, possible, found):
    """SHELXL-2025 counts (Laue group) on the Set A preparations: C-centred DLASP, rhombohedral
    ACET23K. DLASP has one reflection at the resolution limit that SHELXL counts as possible."""
    from _workspace import HINT, WORKSPACE

    from formfactory.refine.engine.outputs.statistics import completeness

    prep = WORKSPACE / "runs" / "diffraction" / "setA_engine2" / name / "prep_nh"
    if not (prep / "m.ins").exists():
        pytest.skip(f"needs the workspace Set A preparations ({HINT})")
    hkl = read_hkl(prep / "m.hkl").hkl
    c = completeness(read_shelx(prep / "m.ins"), hkl)
    assert c["measured"] == found and abs(c["possible"] - possible) <= 1
