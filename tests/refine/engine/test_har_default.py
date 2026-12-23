"""``formfactory refine kinematical`` without ``--ff`` and ``--har-iterations``: ML form factors,
rebuilt until the model stops moving."""

import json
import re
import weakref

import numpy as np
import pytest
import torch
from helpers import DATA, engine_refine

from formfactory._cli.cli import main
from formfactory.refine.engine import workflow
from formfactory.refine.minimise import har_loop
from formfactory.refine.options import SHIFT_TOLERANCE, K, resolve
from formfactory.shelxl import convergence


@pytest.mark.parametrize(
    ("ff", "har", "rounds"),
    [
        ("ml", None, workflow.HAR_MAX_ITERATIONS),
        ("iam", None, 1),
        ("table", None, 1),
        ("ml", 1, 1),
        ("ml", 3, 3),
        ("iam", 2, 1),
        ("table", 3, 1),
    ],
)
def test_the_largest_number_of_rounds(ff, har, rounds):
    assert workflow.har_rounds(resolve(K, {"ff": ff, "har_iterations": har})) == rounds


def test_the_loop_ends_after_the_first_round_that_converged():
    shifts = [0.05, 0.008, 0.0005, 0.0001]
    advanced = []
    rounds = har_loop(
        6,
        lambda k: shifts[k],
        lambda k, shift: advanced.append(k),
        lambda shift: shift < SHIFT_TOLERANCE,
    )
    assert rounds == [0.05, 0.008, 0.0005] and advanced == [0, 1]
    assert har_loop(2, lambda k: 1.0, lambda k, shift: None, lambda shift: False) == [1.0, 1.0]
    assert har_loop(3, lambda k: k, lambda k, shift: None) == [0, 1, 2]


@pytest.mark.full
def test_a_default_run_ends_as_an_explicit_run_of_its_rounds(tmp_path, tiny_model, monkeypatch):
    monkeypatch.setattr(workflow, "HAR_MAX_ITERATIONS", 2)
    flags = ["--model", str(tiny_model), "--lmax", "4"]
    out, result = engine_refine(tmp_path / "default", *flags)
    records = result["har_iterations"]
    assert result["ff"] == "ml" and result["options"]["har_iterations"] is None
    assert len(records) == 2 and records[0]["shift"] >= SHIFT_TOLERANCE
    assert result["har_converged"] == (records[1]["shift"] < SHIFT_TOLERANCE)
    explicit, again = engine_refine(
        tmp_path / "explicit", *flags, "--har-iterations", "2", "--convergence", "none"
    )
    assert [r["R1"] for r in again["har_iterations"]] == [r["R1"] for r in records]
    assert again["har_converged"] is None and "shift" not in again["har_iterations"][0]
    for name in ("frac", "u"):
        assert np.array_equal(
            np.load(out / "refined.npz")[name], np.load(explicit / "refined.npz")[name]
        )


def test_spherical_form_factors_take_one_round(tmp_path):
    _, result = engine_refine(tmp_path, "--ff", "iam")
    assert len(result["har_iterations"]) == 1 and result["har_converged"] is None
    assert "shift" not in result["har_iterations"][0]


@pytest.mark.parametrize(
    ("precision", "dtype"), [("double", torch.float64), ("single", torch.float32)]
)
def test_the_first_round_refines_on_a_table_of_the_requested_precision(
    tmp_path, monkeypatch, precision, dtype
):
    from formfactory.refine.engine.refinement.core import Engine

    dtypes = []
    refine = Engine.refine

    def record(self, *args, **kwargs):
        dtypes.append(self.kernel.table.re.dtype)
        return refine(self, *args, **kwargs)

    monkeypatch.setattr(Engine, "refine", record)
    engine_refine(
        tmp_path, "--ff", "table", "--table", str(DATA / "ml08.tscb"), "--precision", precision
    )
    assert dtypes == [dtype]


def test_the_first_round_of_a_table_run_refines_with_the_table_whatever_the_start_statistics(
    tmp_path, monkeypatch
):
    from formfactory.refine.engine.refinement.core import Engine

    table = ("--ff", "table", "--table", str(DATA / "ml08.tscb"))
    _, reference = engine_refine(tmp_path / "reference", *table)
    _, iam = engine_refine(tmp_path / "iam", "--ff", "iam")
    statistics = Engine.statistics
    monkeypatch.setattr(Engine, "statistics", lambda self, form_factors=None: statistics(self))
    _, result = engine_refine(tmp_path / "patched", *table)
    assert result["R1"] == reference["R1"] != iam["R1"]


@pytest.mark.full
def test_a_round_does_not_outlive_the_next_one_it_starts_from(tmp_path, tiny_model, monkeypatch):
    from formfactory.refine.engine.refinement.core import Engine

    engines, alive = [], []
    init = Engine.__init__

    def register(self, *args, **kwargs):
        init(self, *args, **kwargs)
        engines.append(weakref.ref(self))

    refine = workflow._HarRefinement.refine

    def count_then_refine(self, iteration):
        alive.append(sum(ref() is not None for ref in engines))
        return refine(self, iteration)

    monkeypatch.setattr(Engine, "__init__", register)
    monkeypatch.setattr(workflow._HarRefinement, "refine", count_then_refine)
    engine_refine(
        tmp_path,
        "--model",
        str(tiny_model),
        "--lmax",
        "4",
        "--har-iterations",
        "3",
        "--convergence",
        "none",
    )
    assert alive == [0, 0, 0]


@pytest.mark.full
def test_the_default_loop_follows_the_change_of_f_c_and_the_shift_option_the_shift(
    tmp_path, tiny_model, monkeypatch
):
    monkeypatch.setattr(workflow, "HAR_MAX_ITERATIONS", 2)
    flags = ["--model", str(tiny_model), "--lmax", "4"]
    _, fc = engine_refine(tmp_path / "fc", *flags)
    first, second = fc["har_iterations"]
    assert fc["options"]["convergence"] == "fc" and first["term_change"] is None
    assert second["term_change"] > 0
    _, shift = engine_refine(tmp_path / "shift", *flags, "--convergence", "shift", "--tol", "1e9")
    assert len(shift["har_iterations"]) == 1 and shift["har_converged"] is True
    assert "term_change" not in shift["har_iterations"][0]


@pytest.fixture
def term_always_met(monkeypatch):
    monkeypatch.setattr(convergence, "TERM_TOLERANCE", 1e9)
    monkeypatch.setattr(convergence, "R1_TOLERANCE", 1e9)
    monkeypatch.setattr(workflow, "HAR_MAX_ITERATIONS", 3)


@pytest.mark.full
def test_the_loop_goes_on_while_a_parameter_moves_by_the_tolerance_in_standard_uncertainties(
    tmp_path, tiny_model, term_always_met
):
    _, result = engine_refine(tmp_path, "--model", str(tiny_model), "--lmax", "4")
    first, second, third = result["har_iterations"]
    assert first["shift_su"] is None and first["term_change"] is None
    assert second["shift_su"] >= workflow.SHIFT_SU_TOLERANCE
    assert third["shift_su"] >= workflow.SHIFT_SU_TOLERANCE
    assert result["har_converged"] is False


@pytest.mark.full
def test_the_loop_stops_when_the_term_and_the_shift_over_the_standard_uncertainty_hold(
    tmp_path, tiny_model, term_always_met, monkeypatch
):
    monkeypatch.setattr(workflow, "SHIFT_SU_TOLERANCE", 1e9)
    _, result = engine_refine(tmp_path, "--model", str(tiny_model), "--lmax", "4")
    assert len(result["har_iterations"]) == 2 and result["har_converged"] is True
    last = result["har_iterations"][-1]
    assert result["har_shift_su"] == last["shift_su"] > 0
    assert result["har_shift_su_parameter"] == last["shift_su_parameter"]
    assert re.fullmatch(r"[A-Z]\w* (x|y|z|U\d\d|Uiso)", result["har_shift_su_parameter"])


@pytest.mark.full
def test_har_iterations_is_the_most_rounds_and_convergence_none_runs_them_all(
    tmp_path, tiny_model, term_always_met, monkeypatch
):
    monkeypatch.setattr(workflow, "SHIFT_SU_TOLERANCE", 1e9)
    flags = ["--model", str(tiny_model), "--lmax", "4", "--har-iterations", "3"]
    _, capped = engine_refine(tmp_path / "capped", *flags)
    assert len(capped["har_iterations"]) == 2 and capped["har_converged"] is True
    _, every = engine_refine(tmp_path / "every", *flags, "--convergence", "none")
    assert len(every["har_iterations"]) == 3 and every["har_converged"] is None
    assert [r["R1"] for r in every["har_iterations"][:2]] == [
        r["R1"] for r in capped["har_iterations"]
    ]


@pytest.mark.parametrize("convergence", ["fc", "none"])
def test_fixed_form_factors_take_one_round_whatever_har_iterations(tmp_path, caplog, convergence):
    _, one = engine_refine(tmp_path / "one", "--ff", "iam")
    with caplog.at_level("INFO", logger="formfactory"):
        out, three = engine_refine(
            tmp_path / "three", "--ff", "iam", "--har-iterations", "3", "--convergence", convergence
        )
    assert [r["R1"] for r in three["har_iterations"]] == [r["R1"] for r in one["har_iterations"]]
    assert three["har_converged"] is None and not (out / "iteration_0.res").exists()
    assert np.array_equal(
        np.load(out / "refined.npz")["frac"],
        np.load(tmp_path / "one" / "run" / "refined.npz")["frac"],
    )
    [line] = [r.message for r in caplog.records if "HAR round" in r.message]
    assert "one HAR round of the 3" in line and "do not change between rounds" in line


def test_without_standard_uncertainties_the_term_decides(
    tmp_path, tiny_model, term_always_met, caplog
):
    caplog.set_level("INFO")
    _, result = engine_refine(
        tmp_path, "--model", str(tiny_model), "--lmax", "4", "--su-parameters", "0"
    )
    assert len(result["har_iterations"]) == 2 and result["har_converged"] is True
    assert result["har_shift_su"] is None and result["har_shift_su_parameter"] is None
    assert "shift/s.u. not measured" in caplog.text


@pytest.mark.full
def test_a_loop_that_hits_its_cap_names_the_criteria_it_missed(
    tmp_path, tiny_model, caplog, monkeypatch
):
    monkeypatch.setattr(workflow, "HAR_MAX_ITERATIONS", 2)
    caplog.set_level("INFO")
    _, result = engine_refine(tmp_path, "--model", str(tiny_model), "--lmax", "4")
    (line,) = [r.message for r in caplog.records if r.message.startswith("HAR not converged")]
    last = result["har_iterations"][-1]
    assert "F_c changed by" in line and "(not met, limits 0.01 and 0.0001)" in line
    assert f"largest shift/s.u. {last['shift_su']:.2g} for {last['shift_su_parameter']}" in line
    assert result["har_shift_su"] == last["shift_su"]


def test_exact_runs_get_more_rounds():
    exact = resolve(K, {"exact": True})
    assert workflow.har_rounds(exact) == workflow.HAR_MAX_ITERATIONS_EXACT
    assert workflow.HAR_MAX_ITERATIONS_EXACT > workflow.HAR_MAX_ITERATIONS
    assert workflow.har_rounds(exact.with_values(har_iterations=3)) == 3
    assert workflow.har_rounds(exact.with_values(ff="iam")) == 1


@pytest.mark.full
def test_the_covariance_of_the_last_round_is_computed_once_and_written_to_the_cif(
    tmp_path, tiny_model, term_always_met, monkeypatch
):
    from formfactory.refine.engine.refinement.uncertainties import Uncertainties

    monkeypatch.setattr(workflow, "SHIFT_SU_TOLERANCE", 1e9)
    flags = ["--model", str(tiny_model), "--lmax", "4"]
    calls = []
    covariance = Uncertainties.parameter_covariance

    def count(self, *args, **kwargs):
        calls.append(1)
        return covariance(self, *args, **kwargs)

    monkeypatch.setattr(Uncertainties, "parameter_covariance", count)
    out, result = engine_refine(tmp_path / "reused", *flags)
    assert result["har_converged"] is True and len(calls) == 1

    converged = workflow._HarRefinement.converged

    def forget(self, done):
        verdict = converged(self, done)
        self.covariance = None
        return verdict

    monkeypatch.setattr(workflow._HarRefinement, "converged", forget)
    calls.clear()
    again, _ = engine_refine(tmp_path / "recomputed", *flags)
    assert len(calls) == 2
    assert (out / "refined.cif").read_text() == (again / "refined.cif").read_text()


RESTRAINTS = """DFIX 1.25 0.01 O1 C10
SADI 0.02 O1 C10 O2 C10
RIGU 0.004 0.004
SIMU 0.04 0.08 2.0
"""


@pytest.mark.parametrize(("included", "disp"), [(False, True), (True, True), (True, False)])
@pytest.mark.full
def test_restraints_of_an_included_file_hold_in_every_round(
    tmp_path, tiny_model, monkeypatch, included, disp
):
    text = (DATA / "m.ins").read_text()
    if not disp:  # the run directory gets an input.ins with SHELXL's DISP
        text = "".join(
            line for line in text.splitlines(keepends=True) if not line.startswith("DISP")
        )
    cards = "+gly.rests\n" if included else RESTRAINTS
    (tmp_path / "m.ins").write_text(text.replace("FVAR", cards + "FVAR", 1))
    (tmp_path / "gly.rests").write_text(RESTRAINTS)
    terms = []
    refine = workflow._HarRefinement.refine

    def record(self, iteration):
        done = refine(self, iteration)
        terms.append([(t.kind, len(t.atoms)) for t in done.engine.loss.terms])
        return done

    monkeypatch.setattr(workflow._HarRefinement, "refine", record)
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
            "--model",
            str(tiny_model),
            "--lmax",
            "4",
            "--har-iterations",
            "2",
            "--convergence",
            "none",
        ]
    )
    assert terms[0] == terms[1] == [("DFIX", 1), ("SADI", 1), ("RIGU", 8), ("SIMU", 4)]


@pytest.mark.full
def test_release_ordered_releases_the_atoms_ordered_in_the_input_in_every_round(
    tmp_path, tiny_model, monkeypatch, caplog
):
    from formfactory.refine.engine.refinement.objective import Objective
    from formfactory.structure.shelx import parse_shelx

    text = (
        (DATA / "m.ins")
        .read_text()
        .replace("FVAR", RESTRAINTS + "FVAR", 1)
        .replace(
            "11.00000    0.00373    0.00741 =\n            0.00614",
            "11.00000    0.05000    0.05000 =\n            0.05000",
        )
    )
    (tmp_path / "m.ins").write_text(text)
    released = []
    release = Objective.release_restraints

    def record(self, atoms):
        released.append(atoms.tolist())
        return release(self, atoms)

    monkeypatch.setattr(Objective, "release_restraints", record)
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "run"),
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "2",
            "--iterations",
            "20",
            "--model",
            str(tiny_model),
            "--lmax",
            "4",
            "--har-iterations",
            "2",
            "--convergence",
            "none",
            "--release-ordered",
            "0.02",
        ]
    )
    refined = parse_shelx((tmp_path / "run" / "iteration_0.res").read_text())
    assert workflow.well_ordered(refined, 0.02)[0] == 0  # O1 has refined below the limit
    expected = [
        k for k, a in enumerate(parse_shelx(text).atoms) if a.atomic_number != 1 and a.label != "O1"
    ]
    assert released == [expected, expected]
    assert caplog.text.count("released") == 1


@pytest.mark.full
def test_a_warning_about_the_restraint_cards_is_given_once_and_not_in_every_round(
    tmp_path, tiny_model, caplog
):
    text = (DATA / "m.ins").read_text().replace("FVAR", "DFIX_GLY 1.48 0.02 C7 N3_-\nFVAR", 1)
    text = text.replace("\nO1 ", "\nRESI GLY 1\nO1 ", 1).replace("\nC7 ", "\nRESI GLY 2\nC7 ", 1)
    (tmp_path / "m.ins").write_text(text)
    with caplog.at_level("WARNING", logger="formfactory"):
        main(
            [
                "refine",
                "kinematical",
                str(tmp_path / "m.ins"),
                str(DATA / "m08.hkl"),
                str(tmp_path / "run"),
                "--device",
                "cpu",
                "--solvent",
                "none",
                "--cycles",
                "1",
                "--iterations",
                "5",
                "--model",
                str(tiny_model),
                "--lmax",
                "4",
                "--har-iterations",
                "2",
                "--convergence",
                "none",
            ]
        )
    messages = [r.getMessage() for r in caplog.records]
    assert len([m for m in messages if "residue numbered below 10" in m]) == 1
    assert len([m for m in messages if "match no atom" in m]) == 1


@pytest.mark.parametrize(("flags", "level"), [((), "INFO"), (("--disorder-steps", "2"), "WARNING")])
@pytest.mark.full
def test_a_twinned_model_with_disorder_is_refined_without_disorder_steps(
    tmp_path, caplog, flags, level
):
    from _pairs import model_text

    text, hkl = model_text(frozenset({"twin", "disorder"}))
    (tmp_path / "m.ins").write_text(text)

    def run(name, *extra):
        out = tmp_path / name
        main(
            [
                "refine",
                "kinematical",
                str(tmp_path / "m.ins"),
                str(hkl),
                str(out),
                "--device",
                "cpu",
                "--solvent",
                "none",
                "--ff",
                "iam",
                "--cycles",
                "2",
                "--iterations",
                "10",
                *extra,
            ]
        )
        return out, json.loads((out / "result.json").read_text())

    with caplog.at_level("INFO", logger="formfactory"):
        out, result = run("steps", *flags)
    [record] = [r for r in caplog.records if "skipped" in r.message]
    assert record.levelname == level and "no twin term" in record.message
    assert result["options"]["disorder_steps"] == 0
    none, _ = run("none", "--disorder-steps", "0")
    for name in ("frac", "u"):
        assert np.array_equal(
            np.load(out / "refined.npz")[name], np.load(none / "refined.npz")[name]
        )
