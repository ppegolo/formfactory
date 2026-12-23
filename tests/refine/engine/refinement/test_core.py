"""The ``Engine``: its start statistics, defaults, refused models and the ``.res`` it writes."""

import logging
import re
from dataclasses import replace

import numpy as np
import pytest
import torch
from _alanine import INS, unit
from _alanine import hkl as _hkl
from helpers import DATA, block, iam_engine, read_fcf

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.refined import write_res
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx, read_hkl, read_shelx
from formfactory.structure.source import Source, read_source


def test_statistics_give_the_start_of_a_refinement_without_a_step(structure):
    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = 3.0 * truth.fc2()
    data = Reflections(hkl, fo2, 0.01 * np.sqrt(fo2) + 1e-3)
    eng = Engine(RefinementProblem.of(structure), data, ff, device="cpu", weight=(0.0, 0.0))
    assert eng.statistics().R1 < 1e-4
    rng = np.random.default_rng(0)
    with torch.no_grad():
        px = block(eng.parameters, "x")
        px += torch.as_tensor(rng.normal(scale=3.0, size=px.shape))
        before = eng.parameters.positions().numpy().copy()
    start = eng.statistics()
    with torch.no_grad():
        np.testing.assert_array_equal(eng.parameters.positions().numpy(), before)
    assert start.R1 > 1e-2
    assert eng.statistics(ff).R1 == pytest.approx(start.R1)


def test_the_engine_logs_an_xray_model_without_dispersion_and_the_structure_parameters_do_not(
    structure, caplog
):
    from formfactory.refine.parameters import Constraints, StructureParameters

    with caplog.at_level(logging.WARNING, logger="formfactory"):
        StructureParameters(
            Constraints.of(structure, riding="translate"), device="cpu", precision="double"
        )
        assert not caplog.records
        Engine(
            RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
        )
    assert [r.getMessage() for r in caplog.records] == [
        "no dispersion for C H N O: SHELXL and Olex2 would apply International Tables f', f''"
    ]


def test_write_res_round_trips_the_refined_model(structure, tmp_path):
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    with torch.no_grad():
        block(eng.parameters, "x")[0] += 5.0
        block(eng.parameters, "u")[1] += 2.0
    frac, u = eng.parameters.refined()
    path = tmp_path / "r.res"
    path.write_text(write_res(eng.snapshot(), Source(INS)))
    again = read_shelx(path)
    from formfactory.structure.cell import adp_cif_to_cartesian

    np.testing.assert_allclose([a.frac for a in again.atoms], frac, atol=2e-6)
    np.testing.assert_allclose(
        adp_cif_to_cartesian(again.atoms[1].aniso, again.cell), u[1], atol=2e-5
    )


def test_write_res_records_the_weights_used_where_shelxl_reads_them(structure, tmp_path):
    """The written .res carries the refined weights before FVAR, not a WGHT after END."""
    from formfactory.refine.engine.refinement.instructions import shelx_weight

    hkl = _hkl()
    text = INS.replace("END", "END\nWGHT 0.2000 0.0000")
    structure = replace(structure, undecoded=parse_shelx(text).undecoded)
    assert shelx_weight(structure) == (0.1, 0.0)
    eng = Engine(
        RefinementProblem.of(structure),
        unit(hkl),
        iam_form_factors(structure),
        device="cpu",
        weight=(0.0512, 0.25),
    )
    path = tmp_path / "r.res"
    path.write_text(write_res(eng.snapshot(), Source(text)))
    text = path.read_text()
    assert text.index("WGHT 0.0512 0.2500") < text.index("FVAR")
    assert shelx_weight(read_shelx(path)) == (0.0512, 0.25)


def test_write_res_keeps_the_refined_extinction(tmp_path):
    """EXTI goes back into the .res at its refined value (HAR iterations restart from it)."""
    path = tmp_path / "e.ins"
    path.write_text(INS.replace("FVAR 1.0", "EXTI 0.01\nFVAR 1.0"))
    structure = read_shelx(path)
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    with torch.no_grad():
        block(eng.parameters, "ext")[0] += 1.0
    refined = float(eng.parameters.exti.detach())
    out = tmp_path / "e.res"
    out.write_text(write_res(eng.snapshot(), read_source(path)))
    cards = [ln.split() for ln in out.read_text().splitlines() if ln.upper().startswith("EXTI")]
    assert len(cards) == 1 and abs(float(cards[0][1]) - refined) < 1e-5 * max(1.0, refined)
    again = Engine(
        RefinementProblem.of(read_shelx(out)), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    assert abs(float(again.parameters.exti.detach()) - refined) < 1e-5 * max(1.0, refined)


def test_write_res_writes_a_small_extinction_in_fixed_notation(tmp_path):
    path = tmp_path / "e.ins"
    path.write_text(INS.replace("FVAR 1.0", "EXTI 0.00005\nFVAR 1.0"))
    structure = read_shelx(path)
    eng = Engine(
        RefinementProblem.of(structure), unit(_hkl()), iam_form_factors(structure), device="cpu"
    )
    assert "EXTI 0.00005" in write_res(eng.snapshot(), read_source(path)).splitlines()


def test_extinction_stops_at_zero_where_the_model_is_the_one_without_it(tmp_path):
    path = tmp_path / "e.ins"
    path.write_text(INS.replace("FVAR 1.0", "EXTI 0.01\nFVAR 1.0"))
    structure = read_shelx(path)
    hkl = _hkl()
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    with torch.no_grad():
        block(eng.parameters, "ext")[0] -= 1e6
    assert float(eng.parameters.exti.detach()) == 0
    plain = parse_shelx(INS)
    without = Engine(RefinementProblem.of(plain), unit(hkl), iam_form_factors(plain), device="cpu")
    np.testing.assert_array_equal(eng.fc2(), without.fc2())


def test_extinction_matches_shelxl():
    """``exti.fcf``: SHELXL-2025/1 ``LIST 4`` of ``exti.ins`` (``m.ins`` with ``LIST 4``,
    ``EXTI 1``, ``L.S. 0``) on ``m08.hkl``, written by ``tools/make_glycine_synthetic.py``
    (``shelxl s``).
    SHELXL lists F_o^2 divided by its extinction factor and put on the F_c^2 scale, so the listed
    F_o^2 over the measured one, times the engine's factor, is one constant."""
    hkl, (_, fo2, sig) = read_fcf(DATA / "exti.fcf", "_refln_observed_status")
    raw = read_hkl(DATA / "m08.hkl")
    laue = np.array([[1, 1, 1], [-1, -1, -1], [-1, 1, -1], [1, -1, 1]])  # 2/m of P2_1/n

    def orbit(h):
        return max(tuple(int(x) for x in h * s) for s in laue)

    measured = {orbit(h): (i, s) for h, i, s in zip(raw.hkl, raw.fo2, raw.sigma, strict=True)}
    fo2_measured, sig_measured = np.array([measured[orbit(h)] for h in hkl]).T
    eng = iam_engine(
        DATA / "exti.ins", Reflections(hkl, fo2, sig), precision="double", solvent=None
    )
    y = eng.loss.reflection_table()["extinction"]
    strong = fo2_measured > 20 * sig_measured
    assert y[strong].min() < 0.35
    product = fo2 / fo2_measured * y
    np.testing.assert_allclose(product[strong] / product[strong].mean(), 1, atol=2e-4)


def test_wavelength_too_long_for_the_data_is_refused(tmp_path):
    from formfactory.core.errors import InputError

    path = tmp_path / "m.ins"
    path.write_text(INS.replace("CELL 0.71073", "CELL 1.5418"))
    structure = read_shelx(path)
    hkl = _hkl(d_min=0.7)  # sin theta = 1.10 at 1.5418 A
    message = (
        "wavelength 1.5418 A on CELL is too long for these data "
        "(sin theta 1.097 > 1 at d = 0.703 A): check CELL"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        Engine(
            RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
        )


def test_a_snapshot_is_detached_from_the_engine_that_made_it(structure):
    engine = Engine(
        RefinementProblem.of(structure), unit(_hkl(0.9)), iam_form_factors(structure), device="cpu"
    )
    before, source = engine.snapshot(), Source(INS)
    text = write_res(before, source)
    assert text == write_res(engine.snapshot(), source)
    engine.refine(macrocycles=1, iterations=5)
    assert write_res(before, source) == text
    assert write_res(engine.snapshot(), source) != text
