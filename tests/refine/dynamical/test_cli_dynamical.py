"""``formfactory refine dynamical``: run directory, library agreement, held-out reflections."""

import json
import re
from dataclasses import replace

import numpy as np
import pytest
from _dynamical_fixtures import CLI_FLAGS, CLI_SETTINGS, write_cli_inputs
from helpers import run_distributed

from formfactory._cli.cli import main
from formfactory.core.errors import InputError
from formfactory.refine.dynamical.bloch import r_factors
from formfactory.refine.dynamical.data import read_pets_dyn
from formfactory.refine.dynamical.model import DynamicalModel
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.options import COMMANDS, D, resolve
from formfactory.structure.shelx import read_shelx


@pytest.fixture(scope="module")
def inputs(tmp_path_factory):
    return write_cli_inputs(tmp_path_factory.mktemp("dynamical"))


def _run(tmp_path, inputs, *extra, name="run"):
    out = tmp_path / name
    main(["refine", "dynamical", str(inputs[0]), str(inputs[1]), str(out), *CLI_FLAGS, *extra])
    return out, json.loads((out / "result.json").read_text())


def _library(inputs):
    model = DynamicalModel(
        read_shelx(inputs[0]),
        read_pets_dyn(inputs[1]),
        settings=DynamicalSettings(**CLI_SETTINGS),
        device="cpu",
        thickness=300.0,
    )
    return model


def test_a_result_of_other_input_content_is_refused_without_force(tmp_path, inputs):
    root = tmp_path / "in"
    root.mkdir()
    ins, data = root / "m.ins", root / "d.cif_pets"
    ins.write_text(inputs[0].read_text())
    data.write_text(inputs[1].read_text())
    out = tmp_path / "run"
    command = ["refine", "dynamical", str(ins), str(data), str(out), *CLI_FLAGS, "--ff", "iam"]
    main(command)
    stamp = (out / "result.json").stat().st_mtime_ns
    main(command)
    assert (out / "result.json").stat().st_mtime_ns == stamp
    ins.write_text(ins.read_text() + "\n")
    message = rf"differs in: {re.escape(str(ins))} \(content\).*--force"
    with pytest.raises(SystemExit, match=message):
        main(command)
    main([*command, "--force"])
    assert (out / "result.json").stat().st_mtime_ns != stamp


@pytest.fixture(scope="module")
def default_run(tmp_path_factory, inputs):
    return _run(tmp_path_factory.mktemp("default"), inputs, "--ff", "iam")


def test_refinement_matches_the_library(inputs, default_run):
    out, result = default_run
    model = _library(inputs)
    forward = model.report()
    model.refine(thickness=False, iterations=5)
    refined = model.report()
    assert result["forward"]["Robs"] == pytest.approx(forward["Robs"], rel=1e-9)
    assert result["refined"]["Robs"] == pytest.approx(refined["Robs"], rel=1e-9)
    assert result["refined"]["Rall"] == pytest.approx(refined["Rall"], rel=1e-9)
    assert result["refined"]["Robs"] < result["forward"]["Robs"]
    assert result["R1"] == result["refined"]["Robs"]
    assert result["refined_thickness"] == [300.0]
    written = read_shelx(out / "refined.res").atoms
    expected = model.snapshot().structure.atoms
    assert [a.label for a in written] == [a.label for a in expected]
    for atom, stored in zip(expected, written, strict=True):
        assert np.allclose(stored.frac, atom.frac, atol=1e-5)


def test_folds_hold_out_whole_orbits_and_pool(tmp_path, inputs):
    out, result = _run(tmp_path, inputs, "--ff", "iam", "--folds", "2")
    held = np.load(out / "holdout.npz")
    per_fold = result["folds"]["per_fold"]
    assert sum(f["n_held"] for f in per_fold.values()) == result["n_refl"]
    assert len(held["obs"]) == result["n_refl"]
    pooled = r_factors(held["obs"], held["sig"], held["calc"])
    assert result["free"] == pooled and result["R1_free"] == pooled["Robs"]

    from formfactory.refine.dynamical.workflow import asu_key, fold_of

    model = _library(inputs)
    fold = fold_of(model, 2)
    keys = asu_key(model.data.hkl[model.used_index], model.structure.operations)
    for key in np.unique(keys):
        assert len(set(fold[keys == key])) == 1
    assert [int((fold == k).sum()) for k in (0, 1)] == [per_fold[k]["n_held"] for k in ("0", "1")]


def test_folds_start_from_the_input_model(tmp_path, inputs):
    common = ("--ff", "iam", "--folds", "2", "--fold-cycles", "1")
    _, short = _run(tmp_path, inputs, *common, name="short")
    _, long = _run(tmp_path, inputs, *common, "--cycles", "2", name="long")
    assert long["R1"] < short["R1"]
    for k in ("0", "1"):
        free = short["folds"]["per_fold"][k]["free"]["Robs"]
        assert long["folds"]["per_fold"][k]["free"]["Robs"] == pytest.approx(free, rel=1e-9)


@pytest.mark.full
def test_fold_cycles_default_to_the_macrocycles(tmp_path, inputs):
    common = ("--ff", "iam", "--folds", "2", "--cycles", "2")
    _, default = _run(tmp_path, inputs, *common, name="default")
    _, explicit = _run(tmp_path, inputs, *common, "--fold-cycles", "2", name="explicit")
    _, one = _run(tmp_path, inputs, *common, "--fold-cycles", "1", name="one")
    assert default["free"] == explicit["free"]
    assert default["free"]["Robs"] != pytest.approx(one["free"]["Robs"], rel=1e-6)


def test_har_iterations_rebuild_the_table_at_the_refined_geometry(
    tmp_path, inputs, tiny_model, monkeypatch
):
    import formfactory.refine.dynamical.workflow as workflow
    from formfactory.formfactors.scattering.iam import iam_form_factors

    tabulated, folds = [], []

    def table_stub(model, opts, run, structure, density, name="table.tsc", stem=""):
        tabulated.append((name, [a.frac.tolist() for a in structure.atoms]))
        model.scattering = iam_form_factors(structure, anomalous=False)
        return name

    cross_validate = workflow._FoldRunner.cross_validate
    monkeypatch.setattr(workflow, "set_form_factors", table_stub)
    monkeypatch.setattr(
        workflow._FoldRunner, "cross_validate", lambda self: folds.append(1) or cross_validate(self)
    )
    _, result = _run(
        tmp_path,
        inputs,
        "--ff",
        "ml",
        "--model",
        str(tiny_model),
        "--har-iterations",
        "2",
        "--folds",
        "2",
    )
    first, second = result["har_iterations"]
    assert [name for name, _ in tabulated] == ["table.tsc", "table_1.tsc"]
    assert np.allclose(tabulated[1][1], first["frac"], rtol=1e-12)
    assert not np.allclose(tabulated[1][1], tabulated[0][1], rtol=1e-6)
    assert second["heavy_max"] > 0
    assert second["Robs"] == result["R1"]
    assert folds == [1] and len(result["folds"]["per_fold"]) == 2
    assert result["R1_free"] == result["free"]["Robs"]
    assert not {"R1_free", "R1_free_all", "fold_free"} & (first.keys() | second.keys())


def _m42(used):
    zones = [((0.0, 0.0, 1.0), -1.0), ((0.03, 0.0, 1.0), 1.0), ((0.0, 0.03, 1.0), 3.0)]
    text = ""
    for i, (((u, v, w), alpha), flag) in enumerate(zip(zones, used, strict=True), start=1):
        text += (
            f"# Zone {i} 5.0000\n"
            f"{u:9.6f}{v:9.6f}{w:9.6f}{alpha:9.5f}{0.0:9.6f}{1.0:9.6f}      "
            f"{'T' if flag else 'F'}   1\n"
            " 100.0000 300.0000 0.000000 0.000000                        1100\n"
            " 0.000000 0.000000                                          00\n"
        )
    return text


def test_jana_m42_unused_zones_are_left_out_of_the_least_squares(tmp_path, inputs):
    flagged, kept = tmp_path / "flagged.m42", tmp_path / "kept.m42"
    flagged.write_text(_m42((True, False, True)))
    kept.write_text(_m42((True, True, True)))
    common = ("--ff", "iam", "--solver", "matrix_exp")
    _, with_flag = _run(tmp_path, inputs, *common, "--jana-m42", str(flagged), name="flagged")
    _, by_hand = _run(
        tmp_path, inputs, *common, "--jana-m42", str(kept), "--exclude-frames", "1", name="by_hand"
    )
    assert with_flag["n_refl"] < _library(inputs).n_used
    assert with_flag["n_refl"] == by_hand["n_refl"]
    assert with_flag["refined"]["Robs"] == pytest.approx(by_hand["refined"]["Robs"], rel=1e-12)


def _electron_table(path, inputs):
    """A .tsc of the spherical atoms of the fixture on every index the route asks for."""
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.tables.tsc import write_tsc

    model = _library(inputs)
    structure = replace(
        model.structure, cell=model.data.cell, wavelength=float(model.data.wavelength)
    )
    hkl = model.grid_hkl
    values = np.asarray(
        iam_form_factors(structure, anomalous=False, radiation="electron")(structure.cell.q(hkl))
    )
    write_tsc(path, hkl, values, [a.label for a in structure.atoms])
    return path


@pytest.mark.parametrize("ff", ["iam", "table"])
def test_fixed_form_factors_take_one_round_whatever_har_iterations(tmp_path, inputs, caplog, ff):
    flags = ["--ff", ff]
    if ff == "table":
        flags += ["--table", str(_electron_table(tmp_path / "t.tsc", inputs))]
    _, one = _run(tmp_path, inputs, *flags, name="one")
    with caplog.at_level("INFO", logger="formfactory"):
        _, three = _run(tmp_path, inputs, *flags, "--har-iterations", "3", name="three")
    assert "har_iterations" not in one and "har_iterations" not in three
    assert three["refined"] == one["refined"]
    assert three["options"]["har_iterations"] == 3
    [line] = [r.message for r in caplog.records if "HAR round" in r.message]
    assert f"one HAR round of the 3 of --har-iterations: --ff {ff}" in line


@pytest.mark.parametrize(
    "flags, message",
    [
        (["--ff", "table"], "formfactory refine dynamical: --ff table needs --table"),
        (
            ["--ff", "iam", "--jana-m90", "x.m90"],
            "formfactory refine dynamical: --jana-m90 needs --jana-m42",
        ),
        (
            [],
            "formfactory refine dynamical: --ff is required: iam (spherical atoms), ml (ML "
            "Hirshfeld, --model) or table (an electron .tsc, --table)",
        ),
    ],
)
def test_inconsistent_options_exit(tmp_path, inputs, flags, message):
    with pytest.raises(SystemExit, match=f"^{re.escape(message)}$"):
        _run(tmp_path, inputs, *flags)


@pytest.mark.parametrize("option", [None, "--jana-m42"])
def test_a_missing_data_file_exits_in_one_line(tmp_path, inputs, option):
    missing = tmp_path / "nope"
    if option is None:
        args = [str(inputs[0]), str(missing), str(tmp_path / "run"), *CLI_FLAGS, "--ff", "iam"]
    else:
        args = [
            str(inputs[0]),
            str(inputs[1]),
            str(tmp_path / "run"),
            *CLI_FLAGS,
            "--ff",
            "iam",
            option,
            str(missing),
        ]
    with pytest.raises(
        SystemExit, match=f"^formfactory refine dynamical: {re.escape(str(missing))} not found$"
    ):
        main(["refine", "dynamical", *args])


def test_cards_the_dynamical_route_cannot_honour_are_refused_in_one_line(tmp_path, inputs):
    ins = tmp_path / "m.ins"
    ins.write_text(
        inputs[0]
        .read_text()
        .replace("HKLF 4", "DFIX 1.4 C1 O1\nEXTI 0.1\nWGHT 0.1\nMERG 2\nHKLF 4")
    )
    message = (
        "formfactory refine dynamical: the dynamical route does not implement: DFIX (1x), EXTI (1x)"
    )
    with pytest.raises(SystemExit, match=f"^{re.escape(message)}$"):
        _run(tmp_path, (ins, inputs[1]), "--ff", "iam")


def _failing_run(monkeypatch, message):
    import formfactory.refine.dynamical.workflow as workflow

    def fail(*args, **kwargs):
        raise RuntimeError(message)

    monkeypatch.setattr(workflow, "run_dynamical", fail)


def test_the_result_records_the_solver_the_refinement_switched_to(tmp_path, inputs, monkeypatch):
    refine = DynamicalModel.refine

    def degenerate(self, *args, **kwargs):
        self.settings = replace(self.settings, solver="matrix_exp")
        return refine(self, *args, **kwargs)

    monkeypatch.setattr(DynamicalModel, "refine", degenerate)
    _, result = _run(tmp_path, inputs, "--ff", "iam", "--cycles", "1")
    assert result["settings"]["solver"] == "eigh"
    assert result["solver"] == "matrix_exp"


def test_the_solver_named_by_the_eigh_failure_is_a_listed_option(capsys):
    with pytest.raises(SystemExit):
        main(["refine", "dynamical", "--help"])
    assert "--solver" in capsys.readouterr().out


def test_eigh_gradient_failure_names_the_other_solver(tmp_path, inputs, monkeypatch):
    _failing_run(
        monkeypatch,
        "linalg_eigh_backward: The eigenvectors in the complex case are "
        "specified up to multiplication by e^{i phi}. The specified loss function "
        "depends on this quantity, so it is ill-defined.",
    )
    message = (
        "formfactory refine dynamical: torch's eigh gradient is ill-defined for this "
        "beam set; use --solver matrix_exp, or a larger --g-max"
    )
    with pytest.raises(SystemExit, match=f"^{re.escape(message)}$"):
        _run(tmp_path, inputs)


def test_other_runtime_errors_are_one_line_unless_debugging(tmp_path, inputs, monkeypatch):
    _failing_run(monkeypatch, "CUDA out of memory")
    with pytest.raises(
        SystemExit,
        match=r"^formfactory refine dynamical: RuntimeError: CUDA out "
        r"of memory \(FORMFACTORY_DEBUG=1 for the traceback\)$",
    ):
        _run(tmp_path, inputs)
    monkeypatch.setenv("FORMFACTORY_DEBUG", "1")
    with pytest.raises(RuntimeError, match="^CUDA out of memory$"):
        _run(tmp_path, inputs)


def test_the_seed_of_the_folds_is_free_seed():
    from formfactory._cli.cli import build_parser

    parser = build_parser()
    args = parser.parse_args(
        ["refine", "dynamical", "m.ins", "d.cif_pets", "run", "--free-seed", "3"]
    )
    assert resolve(D, {n: getattr(args, n) for n in COMMANDS[D]})["free_seed"] == 3


def test_a_precision_the_route_does_not_take_is_refused_with_those_it_does(capsys):
    from formfactory._cli.cli import build_parser

    with pytest.raises(SystemExit):
        build_parser().parse_args(
            ["refine", "dynamical", "m.ins", "d.cif_pets", "run", "--precision", "mixed"]
        )
    # the choices are quoted or not with the version of Python
    assert re.search(
        r"invalid choice: 'mixed' \(choose from '?single'?, '?double'?\)", capsys.readouterr().err
    )


def test_the_flags_and_the_library_defaults_are_one_set(inputs):
    from formfactory._cli.cli import build_parser

    args = build_parser().parse_args(["refine", "dynamical", "m.ins", "d.cif_pets", "run"])
    given = {n: getattr(args, n) for n in COMMANDS[D]}
    assert DynamicalSettings.of(resolve(D, given)) == DynamicalSettings()


def test_the_ml_table_is_kept_in_memory_unless_it_is_saved(tmp_path, inputs, tiny_model):
    model = ("--model", str(tiny_model))
    out, memory = _run(tmp_path, inputs, "--ff", "ml", *model, name="memory")
    assert not list(out.glob("*.tsc")) and memory["form_factors"] == "ml (table in memory)"
    saved_out, saved = _run(tmp_path, inputs, "--ff", "ml", *model, "--save-table", name="saved")
    assert (saved_out / "table.tsc").exists()
    assert saved["form_factors"] == str(saved_out / "table.tsc")
    assert saved["R1"] == pytest.approx(memory["R1"], rel=1e-9)


def test_iam_form_factors_are_electron_whatever_the_cell_wavelength():
    from dataclasses import replace

    from _dynamical_fixtures import toy_data, toy_model, toy_structure

    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.dynamical.workflow import (
        build_model,
        set_form_factors,
    )

    data = toy_data()
    q = np.array([0.1, 0.4, 0.8])
    expected = iam_form_factors(
        replace(toy_structure(), wavelength=data.wavelength), anomalous=False
    )(q)
    plain = replace(toy_structure(), wavelength=1.5418, sfac=(), sfac_cards=())
    assert not np.allclose(iam_form_factors(plain, anomalous=False)(q), expected)
    with pytest.raises(InputError, match="^electron data need the scattering-factor coefficients"):
        build_model(plain, data, DynamicalSettings(**CLI_SETTINGS), 300.0, device="cpu")

    xray = replace(toy_structure(), wavelength=1.5418)
    model = build_model(xray, data, DynamicalSettings(**CLI_SETTINGS), 300.0, device="cpu")
    np.testing.assert_allclose(model.scattering(q), expected)

    model = toy_model(300.0, structure=xray)
    set_form_factors(model, resolve(D, {"ff": "iam"}), None, xray)
    np.testing.assert_allclose(model.scattering(q), expected)


def test_every_ignored_card_is_named_in_one_warning(tmp_path, inputs, caplog):
    ins = tmp_path / "m.ins"
    ins.write_text(
        inputs[0]
        .read_text()
        .replace("HKLF 4", "OMIT 1 0 0\nSHEL 99 0.8\nOMIT 0 1 0\nWGHT 0.1\nDEFS 0.02\nHKLF 4")
    )
    main(
        [
            "refine",
            "dynamical",
            str(ins),
            str(inputs[1]),
            str(tmp_path / "run"),
            *CLI_FLAGS,
            "--ff",
            "iam",
        ]
    )
    assert [r.message for r in caplog.records if "ignored" in r.message] == [
        "DEFS, OMIT, SHEL, WGHT ignored: the dynamical refinement takes its reflections from the "
        "data files, weights them by Jana's 1/(sigma(F)^2 + (0.01 F)^2) and has no restraints"
    ]


def test_occupancies_and_free_variables_held_at_the_input_are_named(tmp_path, inputs, caplog):
    ins = tmp_path / "m.ins"
    ins.write_text(
        inputs[0]
        .read_text()
        .replace("C1 1 0.1 0.2 0.3 11.0", "FVAR 1.0 0.9\nC1 1 0.1 0.2 0.3 1.0")
        .replace("O1 2 0.6 0.4 0.8 11.0", "O1 2 0.6 0.4 0.8 21.0")
    )
    out, result = _run(tmp_path, [ins, inputs[1]], "--ff", "iam")
    held = ["the occupancy of C1", "free variable 2"]
    assert result["held"] == held
    assert [r.message for r in caplog.records if "held at the input" in r.message] == [
        f"{', '.join(held)} held at the input values: the dynamical refinement refines "
        "positions and displacement parameters"
    ]


@pytest.mark.full
def test_the_ml_table_is_built_in_the_cell_of_the_data(tmp_path, tiny_model):
    from dataclasses import replace

    from _dynamical_fixtures import toy_data, toy_model, toy_structure

    from formfactory.model.model import load_density_model
    from formfactory.refine.dynamical.workflow import set_form_factors
    from formfactory.refine.run import Run
    from formfactory.structure.cell import Cell

    opts = resolve(D, {"ff": "ml", "model": str(tiny_model), "device": "cpu"})
    run = Run(tmp_path, "cpu", False)
    hkl = np.array([[1, 0, 0], [2, 1, -1], [3, -2, 4]])
    factors = []
    for cell in (Cell.from_parameters(10.3, 10.8, 12.2, 90.0, 93.0, 90.0), toy_data().cell):
        structure = replace(toy_structure(), cell=cell)
        model = toy_model(300.0, structure=structure)
        set_form_factors(model, opts, run, structure, load_density_model(str(tiny_model), "cpu"))
        factors.append(model.electron_structure_factors(hkl).detach().numpy())
    np.testing.assert_allclose(factors[0], factors[1], rtol=1e-6)


@pytest.mark.full
def test_distributed_dynamical_equals_the_single_process_run(tmp_path):
    inputs = write_cli_inputs(tmp_path)
    commands = [
        [
            "refine",
            "dynamical",
            str(inputs[0]),
            str(inputs[1]),
            str(tmp_path / mode),
            "--ff",
            "iam",
            *CLI_FLAGS,
            *flags,
        ]
        for mode, flags in (("single", []), ("sharded", ["--distributed"]))
    ]
    main(commands[0])
    run_distributed(commands[1:])
    results = [
        json.loads((tmp_path / mode / "result.json").read_text()) for mode in ("single", "sharded")
    ]
    assert results[1]["R1"] == pytest.approx(results[0]["R1"], rel=1e-8)
    assert results[1]["frame_scales"] == pytest.approx(results[0]["frame_scales"], rel=1e-8)


@pytest.mark.full
def test_distributed_folds_give_the_numbers_and_files_of_the_single_process_run(tmp_path):
    inputs = write_cli_inputs(tmp_path)
    commands = [
        [
            "refine",
            "dynamical",
            str(inputs[0]),
            str(inputs[1]),
            str(tmp_path / mode),
            "--ff",
            "iam",
            *CLI_FLAGS,
            "--folds",
            "3",
            *flags,
        ]
        for mode, flags in (("single", []), ("shared", ["--distributed"]))
    ]
    main(commands[0])
    run_distributed(commands[1:])
    run_specific = ("argv", "options", "seconds", "provenance", "cycle_seconds")
    results = [
        {
            key: value
            for key, value in json.loads((tmp_path / mode / "result.json").read_text()).items()
            if key not in run_specific
        }
        for mode in ("single", "shared")
    ]
    assert results[1] == results[0]
    holdout = [np.load(tmp_path / mode / "holdout.npz") for mode in ("single", "shared")]
    for name in ("obs", "sig", "calc"):
        np.testing.assert_array_equal(holdout[1][name], holdout[0][name])
    assert (tmp_path / "shared" / "refined.res").read_text() == (
        tmp_path / "single" / "refined.res"
    ).read_text()


def test_folds_use_the_table_at_the_input_geometry(tmp_path, inputs, tiny_model, monkeypatch):
    import formfactory.refine.dynamical.workflow as workflow
    from formfactory.formfactors.scattering.iam import iam_form_factors

    def table_stub(model, opts, run, structure, density, name="table.tsc", stem=""):
        model.scattering = iam_form_factors(structure, anomalous=False)
        return name

    seen = []
    refine_cycles = workflow._FoldRunner.refine_cycles

    def spy(self, work, cycles):
        seen.append((work is self.keep, self.model.scattering))
        return refine_cycles(self, work, cycles)

    monkeypatch.setattr(workflow, "set_form_factors", table_stub)
    monkeypatch.setattr(workflow._FoldRunner, "refine_cycles", spy)
    _run(
        tmp_path,
        inputs,
        "--ff",
        "ml",
        "--model",
        str(tiny_model),
        "--har-iterations",
        "2",
        "--folds",
        "2",
    )
    rounds = [s for is_round, s in seen if is_round]
    folds = [s for is_round, s in seen if not is_round]
    assert len(rounds) == 2 and len(folds) == 2
    assert rounds[0] is not rounds[1]
    assert all(s is rounds[0] for s in folds)


def test_the_work_set_fit_does_not_see_the_held_out_reflections(inputs):
    from dataclasses import replace

    from formfactory.core.device import Comm
    from formfactory.refine.dynamical.workflow import _FoldRunner, fold_of

    data = read_pets_dyn(inputs[1])
    structure = read_shelx(inputs[0])
    settings = DynamicalSettings(**CLI_SETTINGS)
    opts = resolve(D, {"cycles": 1, "iterations": 3})

    def fit(held_scale):
        model = DynamicalModel(structure, data, settings=settings, device="cpu", thickness=300.0)
        held = fold_of(model, 2) == 0
        intensity, sigma = data.intensity.copy(), data.sigma.copy()
        rows = model.used_index[held]
        intensity[rows] *= held_scale
        sigma[rows] *= held_scale
        model = DynamicalModel(
            structure,
            replace(data, intensity=intensity, sigma=sigma),
            settings=settings,
            device="cpu",
            thickness=300.0,
        )
        runner = _FoldRunner(model, opts, Comm())
        runner.set_work(~held)
        work, _ = runner.refine_cycles(~held, 1)
        return work, [a.frac for a in model.snapshot().structure.atoms], runner.report(held)

    work, frac, free = fit(1.0)
    work_other, frac_other, free_other = fit(5.0)
    assert work_other == work
    np.testing.assert_array_equal(frac_other, frac)
    assert free_other["Robs"] != pytest.approx(free["Robs"], rel=1e-3)


def test_a_fold_whose_work_reflections_of_a_frame_are_all_negative_is_refused(tmp_path):
    ins, dyn = write_cli_inputs(tmp_path)
    lines = dyn.read_text().splitlines()
    for j in range(-14, -10):
        values = lines[j].split()
        values[3] = "-1"
        lines[j] = " ".join(values)
    dyn.write_text("\n".join(lines) + "\n")
    with pytest.raises(
        SystemExit, match=r": fold 0 of --folds 2 .* 1 frame scale\(s\) \(frames 0\)"
    ):
        _run(tmp_path, (ins, dyn), "--ff", "iam", "--folds", "2")


@pytest.mark.parametrize("folds", ["1", "-2"])
def test_one_fold_exits(tmp_path, inputs, folds, capsys):
    with pytest.raises(SystemExit) as stop:
        _run(tmp_path, inputs, "--ff", "iam", "--folds", folds)
    assert stop.value.code == 2
    assert (
        f"argument --folds: folds={folds}: needs 0 (no cross-validation) or at least 2"
        in capsys.readouterr().err
    )


@pytest.mark.parametrize("rounds", ["0", "-1"])
def test_fewer_than_one_har_iteration_is_refused(tmp_path, inputs, rounds, capsys):
    with pytest.raises(SystemExit) as stop:
        _run(tmp_path, inputs, "--ff", "iam", "--har-iterations", rounds)
    assert stop.value.code == 2
    assert (
        f"argument --har-iterations: har_iterations={rounds}: must be at least 1"
        in capsys.readouterr().err
    )


def test_more_folds_than_orbits_exit_before_the_refinement(tmp_path, inputs, monkeypatch):
    def refine(*args, **kwargs):
        raise AssertionError("the refinement started")

    monkeypatch.setattr(DynamicalModel, "refine", refine)
    n = len(np.unique(_orbits(inputs)))
    with pytest.raises(SystemExit, match=f"--folds {n + 1} exceeds the {n} symmetry-unique"):
        _run(tmp_path, inputs, "--ff", "iam", "--folds", str(n + 1))


def test_a_selection_that_leaves_no_reflection_exits_before_the_refinement(tmp_path, inputs):
    message = "no reflection with I > 3 sigma(I) of the 15 in the data is left to refine"
    with pytest.raises(SystemExit, match=re.escape(message)):
        _run(tmp_path, inputs, "--ff", "iam", "--g-max", "0.01")
    assert not (tmp_path / "run" / "result.json").exists()


def test_non_finite_final_r_factors_exit_without_a_result(tmp_path, inputs, monkeypatch):
    import formfactory.refine.dynamical.workflow as workflow

    monkeypatch.setattr(
        workflow._FoldRunner, "scaled_intensities", lambda self: np.full(len(self.obs), np.nan)
    )
    with pytest.raises(
        SystemExit, match="the refinement ended with R\\(obs\\) nan and R\\(all\\) nan"
    ):
        _run(tmp_path, inputs, "--ff", "iam")
    assert not (tmp_path / "run" / "result.json").exists()


def _orbits(inputs):
    from formfactory.refine.dynamical.workflow import asu_key

    model = _library(inputs)
    return asu_key(model.data.hkl[model.used_index], model.structure.operations)


def test_sfac_coefficients_with_an_xray_cell_wavelength_are_warned_about(tmp_path, caplog):
    from _dynamical_fixtures import CLI_INS, toy_model

    from formfactory.refine.dynamical.workflow import set_form_factors

    coefficients = "SFAC {} 2.31 20.8 1.02 10.2 1.59 0.569 0.865 51.65 0.2156\n"
    ins = CLI_INS.replace(
        "SFAC C O\n", "".join(coefficients.format(e) for e in "CO") + "SFAC C O\n"
    )
    for wavelength, warned in (("0.0251", False), ("1.5418", True)):
        (tmp_path / "m.ins").write_text(ins.replace("CELL 0.0251", f"CELL {wavelength}"))
        structure = read_shelx(tmp_path / "m.ins")
        caplog.clear()
        set_form_factors(
            toy_model(300.0, structure=structure), resolve(D, {"ff": "iam"}), None, structure
        )
        assert any("SFAC" in r.message for r in caplog.records) is warned


def test_the_sfac_warning_is_given_once_over_the_har_rounds(tmp_path, caplog):
    from _dynamical_fixtures import CLI_INS, toy_model

    from formfactory.refine.dynamical.workflow import set_form_factors

    coefficients = "SFAC {} 2.31 20.8 1.02 10.2 1.59 0.569 0.865 51.65 0.2156\n"
    ins = CLI_INS.replace(
        "SFAC C O\n", "".join(coefficients.format(e) for e in "CO") + "SFAC C O\n"
    )
    (tmp_path / "m.ins").write_text(ins.replace("CELL 0.0251", "CELL 1.5418"))
    structure = read_shelx(tmp_path / "m.ins")
    model = toy_model(300.0, structure=structure)
    for _ in range(3):
        set_form_factors(model, resolve(D, {"ff": "iam"}), None, structure)
    assert sum("SFAC" in r.message for r in caplog.records) == 1


@pytest.mark.parametrize("a", ["10.0", "10.05"])
def test_refined_res_gives_the_cell_of_the_data_its_coordinates_are_refined_in(
    tmp_path, inputs, caplog, a
):
    ins = tmp_path / "m.ins"
    ins.write_text(inputs[0].read_text().replace("CELL 0.0251 10.0 ", f"CELL 0.0251 {a} ", 1))
    with caplog.at_level("WARNING", logger="formfactory"):
        out, _ = _run(tmp_path, (ins, inputs[1]), "--ff", "iam")
    text = (out / "refined.res").read_text()
    warned = [r.message for r in caplog.records if "is not the CELL of m.ins" in r.message]
    if a == "10.0":
        assert "CELL 0.0251 10.0 11.0 12.0 90 90 90\n" in text and not warned
        return
    assert "CELL 0.0251 10.00000 11.00000 12.00000 90.00000 90.00000 90.00000\n" in text
    assert warned == [
        "the cell of the data, 10.00000 11.00000 12.00000 90.00000 90.00000 "
        "90.00000, is not the CELL of m.ins, 10.05000 11.00000 12.00000 90.00000 "
        "90.00000 90.00000, within 3 esd (ZERR): the coordinates are refined in the "
        "cell of the data, which refined.res gives"
    ]
