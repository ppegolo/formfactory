"""The engine's merge of equivalent reflections against SHELXL's, and its R(int) and R(sigma)."""

import logging
from types import SimpleNamespace

import gemmi
import numpy as np
import pytest
from _workspace import WORKSPACE, shelxl_gated
from helpers import DATA, engine_refine

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.refine.engine.outputs.cif_writer import _merge_items
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.shelxl.merge import shelxl_merge
from formfactory.structure.reflections import merge_reflections
from formfactory.structure.shelx import read_hkl, read_shelx, write_hkl
from formfactory.structure.symmetry import hkl_from_code

#: the merging group of the glycine fixture and of its variants below
_GLYCINE = RefinementProblem.of(read_shelx(DATA / "m.ins")).merge_group
ACET23K = WORKSPACE / "runs" / "formfactory_paper" / "data" / "01_setA_small" / "engine" / "ACET23K"


def _ratio_to_shelxl(ins, hkl):
    """Engine and SHELXL merged lists on their common reflections: scale, F^2 and sigma ratios."""
    structure, raw = read_shelx(ins), read_hkl(hkl)
    problem = RefinementProblem.of(structure)
    engine = problem.select(merge_reflections(raw.hkl, raw.fo2, raw.sigma, problem.merge_group))
    shelxl = problem.select(shelxl_merge(ins, hkl, problem.merge_group))
    laue = structure.operations.laue
    _, i, j = np.intersect1d(
        laue.orbit_key(engine.hkl), laue.orbit_key(shelxl.hkl), return_indices=True
    )
    fe, fs, se, ss = engine.fo2[i], shelxl.fo2[j], engine.sigma[i], shelxl.sigma[j]
    k = np.sum(fs * fe / se**2) / np.sum(fe**2 / se**2)
    return k, fs / k, fe, ss / k, se, i


def _redundant_hkl(path):
    """The first 60 reflections of ``m08.hkl`` with an inversion mate of different intensity for
    each, and a third observation for every second one (the two-fold axis along b)."""
    raw = read_hkl(DATA / "m08.hkl")
    rng = np.random.default_rng(1)
    hkl, fo2, sigma = [], [], []
    for n, (h, i, s) in enumerate(zip(raw.hkl[:60], raw.fo2[:60], raw.sigma[:60], strict=True)):
        copies = [(h, i, s), (-h, i + rng.normal(0, 2 * s), s)]
        if n % 2:
            copies.append((h * [-1, 1, -1], i + rng.normal(0, 2 * s), s))
        for hh, ii, ss in copies:
            hkl.append(hh)
            fo2.append(round(float(ii), 2))
            sigma.append(float(ss))
    write_hkl(path, np.array(hkl), np.array(fo2), np.array(sigma))


@shelxl_gated
def test_the_merged_intensity_is_shelxl_s_and_sigma_is_exact_for_two_observations(tmp_path):
    _redundant_hkl(tmp_path / "r.hkl")
    ins = DATA / "m.ins"
    k, fs, fe, ss, se, i = _ratio_to_shelxl(ins, tmp_path / "r.hkl")
    np.testing.assert_allclose(fs, fe, rtol=2e-3, atol=2e-3 * np.abs(fe).max() / 100)
    structure, raw = read_shelx(ins), read_hkl(tmp_path / "r.hkl")
    problem = RefinementProblem.of(structure)
    engine = problem.select(merge_reflections(raw.hkl, raw.fo2, raw.sigma, problem.merge_group))
    keys = structure.operations.laue.orbit_key(raw.hkl)
    pair = np.isin(
        structure.operations.laue.orbit_key(engine.hkl)[i],
        [key for key, n in zip(*np.unique(keys, return_counts=True), strict=True) if n == 2],
    )
    assert pair.any()
    np.testing.assert_allclose(ss[pair], se[pair], rtol=2e-3, atol=0.01 / k)  # F10.2 listing


@shelxl_gated
def test_the_engine_merge_lists_the_indices_shelxl_lists(tmp_path):
    from formfactory._cli.cli import main
    from formfactory.shelxl.program import read_fcf_list

    ins = DATA / "m.ins"
    raw = read_hkl(DATA / "m08.hkl")
    images = read_shelx(ins).operations.laue.point_group
    pick = np.random.default_rng(2).integers(len(images), size=len(raw.hkl))
    write_hkl(
        tmp_path / "r.hkl", np.einsum("ni,nij->nj", raw.hkl, images[pick]), raw.fo2, raw.sigma
    )
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(ins),
            str(tmp_path / "r.hkl"),
            str(out),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "0",
            "--ff",
            "iam",
            "--merge",
            "engine",
        ]
    )
    structure = read_shelx(ins)
    problem = RefinementProblem.of(structure)
    shelxl = problem.select(shelxl_merge(ins, tmp_path / "r.hkl", problem.merge_group))
    listed = read_fcf_list(out / "refined.fcf")[:, :3].astype(int)
    assert sorted(map(tuple, listed)) == sorted(map(tuple, shelxl.hkl))
    assert (listed != hkl_from_code(structure.operations.orbit_key(listed))).any()


@shelxl_gated
@pytest.mark.parametrize("deterministic", [False, True])
def test_the_shelxl_merge_runs_on_one_thread_with_or_without_deterministic(
    tmp_path, monkeypatch, deterministic
):
    import formfactory.shelxl.program as program

    commands = []
    run = program._run
    monkeypatch.setattr(
        program, "_run", lambda command, *args: commands.append(command) or run(command, *args)
    )
    flags = ["--deterministic"] if deterministic else []
    engine_refine(tmp_path, "--ff", "iam", "--merge", "shelxl", *flags)
    assert [c[1] for c in commands] == ["-t1"]


@shelxl_gated
def test_the_shelxl_merge_is_on_the_scale_of_the_hkl_file(tmp_path):
    structure, raw = read_shelx(DATA / "m.ins"), read_hkl(DATA / "m08.hkl")
    write_hkl(tmp_path / "x50.hkl", raw.hkl, raw.fo2 * 50, raw.sigma * 50)
    merged = shelxl_merge(DATA / "m.ins", tmp_path / "x50.hkl", _GLYCINE)
    laue = structure.operations.laue
    keys = laue.orbit_key(raw.hkl)
    _, i, j = np.intersect1d(keys, laue.orbit_key(merged.hkl), return_indices=True)
    assert len(np.unique(keys)) == len(keys) and len(i) > 500
    strong = raw.fo2[i] > 20 * raw.sigma[i]
    np.testing.assert_allclose(merged.fo2[j][strong], 50 * raw.fo2[i][strong], rtol=5e-3)
    np.testing.assert_allclose(merged.sigma[j][strong], 50 * raw.sigma[i][strong], rtol=5e-3)


@shelxl_gated
def test_the_shelxl_merge_of_a_model_with_abin_needs_no_fab_file(tmp_path):
    ins = (DATA / "abin.ins").read_text()
    assert "\nABIN\n" in ins
    (tmp_path / "abin.ins").write_text(ins)
    (tmp_path / "bare.ins").write_text(ins.replace("\nABIN\n", "\n"))
    merged = shelxl_merge(tmp_path / "abin.ins", DATA / "m08.hkl", _GLYCINE)
    reference = shelxl_merge(tmp_path / "bare.ins", DATA / "m08.hkl", _GLYCINE)
    assert len(merged.hkl) > 500
    np.testing.assert_array_equal(merged.hkl, reference.hkl)
    np.testing.assert_allclose(merged.fo2, reference.fo2, rtol=1e-3)


@shelxl_gated
def test_the_shelxl_merge_of_a_model_with_an_included_card_is_that_of_the_model(tmp_path):
    lines = (DATA / "m.ins").read_text().splitlines(keepends=True)
    k = next(i for i, line in enumerate(lines) if line.startswith("UNIT"))
    (tmp_path / "unit.inc").write_text(lines[k])
    (tmp_path / "m.ins").write_text("".join([*lines[:k], "+unit.inc\n", *lines[k + 1 :]]))
    merged = shelxl_merge(tmp_path / "m.ins", DATA / "m08.hkl", _GLYCINE)
    reference = shelxl_merge(DATA / "m.ins", DATA / "m08.hkl", _GLYCINE)
    np.testing.assert_array_equal(merged.hkl, reference.hkl)
    np.testing.assert_array_equal(merged.fo2, reference.fo2)
    (tmp_path / "unit.inc").unlink()
    with pytest.raises(InputError, match="unit.inc"):
        shelxl_merge(tmp_path / "m.ins", DATA / "m08.hkl", _GLYCINE)


@shelxl_gated
def test_the_shelxl_merge_of_a_model_that_gets_disp_from_shelxl_reads_its_includes(tmp_path):
    from formfactory._cli.cli import main

    lines = [
        line
        for line in (DATA / "m.ins").read_text().splitlines(keepends=True)
        if not line.startswith("DISP")
    ]
    k = next(i for i, line in enumerate(lines) if line.startswith("UNIT"))
    (tmp_path / "unit.inc").write_text(lines[k])
    (tmp_path / "m.ins").write_text("".join([*lines[:k], "+unit.inc\n", *lines[k + 1 :]]))
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "m.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--ff",
            "iam",
            "--merge",
            "shelxl",
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
        ]
    )
    written = (out / "input.ins").read_text().splitlines(keepends=True)
    assert lines[k] in written and "+unit.inc\n" not in written
    assert sum(line.startswith("DISP") for line in written) == 4
    assert (out / "result.json").is_file()


@shelxl_gated
def test_the_shelxl_merge_refuses_a_listing_without_reflections(monkeypatch):
    monkeypatch.setattr("formfactory.shelxl.merge.read_fcf_list", lambda path: np.empty((0, 6)))
    with pytest.raises(FormfactoryError, match="^SHELXL listed no reflections"):
        shelxl_merge(DATA / "m.ins", DATA / "m08.hkl", _GLYCINE)


@shelxl_gated
def test_the_shelxl_merge_drops_a_reflection_without_uncertainty(tmp_path, caplog):
    raw = read_hkl(DATA / "m08.hkl")
    write_hkl(
        tmp_path / "zero.hkl",
        np.vstack([raw.hkl, [[20, 0, 0]]]),
        np.append(raw.fo2, 0.0),
        np.append(raw.sigma, 0.0),
    )
    reference = shelxl_merge(DATA / "m.ins", DATA / "m08.hkl", _GLYCINE)
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        merged = shelxl_merge(DATA / "m.ins", tmp_path / "zero.hkl", _GLYCINE)
    assert "1 reflection(s) with sigma <= 0 dropped" in caplog.text
    assert merged.r_int == reference.r_int
    np.testing.assert_array_equal(merged.hkl, reference.hkl)
    np.testing.assert_allclose(merged.sigma, reference.sigma)


@pytest.mark.skipif(
    not (ACET23K / "m.hkl").exists(), reason="no campaign data (set FORMFACTORY_TEST_WORKSPACE)"
)
@shelxl_gated
def test_the_sigma_of_the_engine_merge_is_close_to_shelxl_s_on_redundant_data():
    _, _, _, ss, se, _ = _ratio_to_shelxl(ACET23K / "xray.ins", ACET23K / "m.hkl")
    assert 0.7 < np.median(se / ss) < 1.3


@pytest.mark.skipif(
    not (ACET23K / "m.hkl").exists(), reason="no campaign data (set FORMFACTORY_TEST_WORKSPACE)"
)
@shelxl_gated
def test_the_shelxl_merge_is_on_the_scale_of_the_hkl_file_with_friedel_mates_apart():
    ins = ACET23K / "xray.ins"
    structure, raw = read_shelx(ins), read_hkl(ACET23K / "m.hkl")
    problem = RefinementProblem.of(structure)
    engine = problem.select(merge_reflections(raw.hkl, raw.fo2, raw.sigma, problem.merge_group))
    shelxl = problem.select(shelxl_merge(ins, ACET23K / "m.hkl", problem.merge_group))
    group = problem.merge_group
    _, i, j = np.intersect1d(
        group.orbit_key(engine.hkl), group.orbit_key(shelxl.hkl), return_indices=True
    )
    strong = engine.fo2[i] > 20 * engine.sigma[i]
    assert len(i) == len(shelxl.hkl) and strong.sum() > 100
    np.testing.assert_allclose(shelxl.fo2[j][strong], engine.fo2[i][strong], rtol=5e-3)


def test_the_run_reports_r_int_and_r_sigma_and_the_cif_has_them(tmp_path):
    out, result = engine_refine(tmp_path, "--ff", "iam")
    merge = result["merge"]
    assert merge["rule"] == "engine" and merge["R_int"] is None and merge["R_sigma"] > 0
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert block.find_value("_diffrn_reflns_av_R_equivalents") == "."
    assert float(block.find_value("_diffrn_reflns_av_unetI/netI")) == pytest.approx(
        merge["R_sigma"], abs=5e-5
    )


def test_the_cif_items_of_a_merge_with_equivalents():
    merge = SimpleNamespace(r_int=0.0512, r_sigma=0.0334)
    assert _merge_items(merge) == [
        "_diffrn_reflns_av_R_equivalents 0.0512",
        "_diffrn_reflns_av_unetI/netI    0.0334",
    ]
