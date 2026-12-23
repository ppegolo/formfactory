"""SHELXL's diffuse solvent ``SWAT g U``: F_c times 1 - g exp(-8 pi^2 U (sin(theta)/lambda)^2)."""

import json
import re

import numpy as np
import pytest
import torch
from helpers import DATA, block, read_list6_fcf

from formfactory._cli.cli import main
from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.compatibility import check
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.instructions import shelx_swat
from formfactory.refine.engine.refinement.parameters import RefinementParameters, swat_warning
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraint_cards import parse_restraints
from formfactory.refine.engine.refinement.specs import RestraintSpec, SolventSpec
from formfactory.refine.options import K, resolve
from formfactory.refine.refined import write_res
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx
from formfactory.structure.source import read_source


def _engine(ins, data, swat=True, **kwargs):
    st = read_shelx(ins)
    return Engine(
        RefinementProblem.of(st, swat=swat),
        data,
        iam_form_factors(st),
        device="cpu",
        restraints=RestraintSpec(geometry=parse_restraints(st)),
        precision="double",
        **kwargs,
    )


def test_fc_and_r1_match_shelxl_with_swat(tmp_path):
    """``swat.fcf``: SHELXL-2025/1 ``LIST 6`` of ``swat.ins`` (``m.ins`` with ``EXTI`` replaced
    by ``SWAT 0.5 0.3``, cut at ``END``, ``L.S. 0``) on ``m08.hkl``; F_c on SHELXL's scale and
    R1 from it, without the bounds (SHELXL has none)."""
    hkl, fo2, sig, fs = read_list6_fcf(DATA / "swat.fcf")
    eng = _engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec(bounds=False))
    assert eng.swat == pytest.approx((0.5, 0.3))
    fe = eng.fc()
    assert np.abs(np.abs(fs) - np.abs(fe)).sum() / np.abs(fs).sum() < 2e-3
    strong = np.abs(fs) > 5
    assert np.abs(np.angle(fe[strong] / fs[strong])).max() < 0.01
    fo = np.sqrt(np.clip(fo2, 0, None))
    obs = fo2 > 2 * sig
    r1 = np.abs(fo - np.abs(fe))[obs].sum() / fo[obs].sum()
    r1_shelxl = np.abs(fo - np.abs(fs))[obs].sum() / fo[obs].sum()
    assert r1 == pytest.approx(r1_shelxl, abs=2e-4)
    bare = tmp_path / "bare.ins"
    bare.write_text(re.sub(r"(?m)^SWAT.*\n", "", (DATA / "swat.ins").read_text()))
    plain = _engine(bare, Reflections(hkl, fo2, sig), swat=False)
    assert np.abs(np.abs(plain.fc()) - np.abs(fs)).max() > 1.0  # the factor matters here


def test_swat_term_is_constant_below_6_5_angstrom():
    """``swat_lowq.fcf``: SHELXL-2025/1 ``L.S. 0``, ``SWAT 0.5 2.0``, glycine coordinates in a
    20 x 25 x 22 A cell (no riding groups), every reflection with d >= 2.5 A. SHELXL evaluates
    the term at d = 6.5 A for all reflections below that resolution."""

    hkl, fo2, sig, fs = read_list6_fcf(DATA / "swat_lowq.fcf")
    eng = _engine(DATA / "swat_lowq.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec())
    fe = eng.fc()
    d = 2 * np.pi / np.linalg.norm(eng.structure.cell.q(hkl), axis=1)
    assert (d > 6.5).sum() > 20
    strong = np.abs(fs) > 5
    np.testing.assert_allclose(np.abs(fe)[strong], np.abs(fs)[strong], rtol=2e-3)
    assert np.abs(np.abs(fe) - np.abs(fs)).max() < 0.05


def test_swat_jacobians_follow_the_factor():
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    eng = _engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec())
    kern, p = eng.kernel, eng.parameters
    model = p.unpack()
    c = torch.as_tensor(np.random.default_rng(0).normal(size=kern.n_refl))
    fc2 = kern.fc2(model, slice(0, kern.n_refl))
    grad = block(p, "swat", torch.autograd.grad((c * fc2).sum(), p.p)[0])
    with torch.no_grad():
        jg, ju = kern.swat_jacobian(model.swat, fc2)
        assert float((c * jg).sum()) == pytest.approx(float(grad[0]), rel=1e-9)
        assert float((c * ju).sum()) == pytest.approx(float(grad[1]), rel=1e-9)
        # the per-atom terms of the Gauss-Newton Jacobians sum to the F_c with the factor
        _, _, re_c, im_c = kern.atom_terms(model, slice(0, kern.n_refl), None, torch.float64)
    np.testing.assert_allclose(
        re_c.sum((0, 2)).numpy() + 1j * im_c.sum((0, 2)).numpy(), eng.fc(), atol=1e-9
    )


@pytest.mark.parametrize(
    "g, u, held, slope",
    [
        (1.0, 1.0, (1.0, 1.0), (1.0, 1.0)),
        (0.0, 10.0, (0.0, 10.0), (1.0, 1.0)),
        (0.5, 3.0, (0.5, 3.0), (1.0, 1.0)),
        (1.5, 0.3, (1.0, 1.0), (0.0, 0.0)),
        (-0.5, 12.0, (0.0, 10.0), (0.0, 0.0)),
    ],
)
def test_the_bounds_pass_the_gradient_on_and_inside_them(g, u, held, slope):
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    p = _engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec()).parameters
    theta = p.p.detach().clone()
    p.layout.view(theta, "swat").copy_(torch.tensor([g, u], dtype=theta.dtype))
    theta.requires_grad_(True)
    swat = p._model(theta).swat
    assert swat.tolist() == list(held)
    grads = [
        p.layout.view(torch.autograd.grad(s, theta, retain_graph=True)[0], "swat").tolist()
        for s in swat
    ]
    assert grads == [[slope[0], 0.0], [0.0, slope[1]]]


def test_swat_refines_to_the_generating_g_and_u(tmp_path):
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    solvent = SolventSpec(bounds=False)
    truth = _engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), solvent=solvent)
    synthetic = np.abs(truth.fc()) ** 2
    data = Reflections(hkl, synthetic, 0.02 * synthetic + 0.05)
    start = tmp_path / "start.ins"
    start.write_text(re.sub(r"(?m)^SWAT.*$", "SWAT 0.3 0.6", (DATA / "swat.ins").read_text()))
    eng = _engine(start, data, solvent=solvent)
    fit = eng.refine(macrocycles=4, iterations=40, disorder_steps=1)
    assert eng.swat == pytest.approx((0.5, 0.3), abs=2e-3)
    assert fit.R1 < 5e-3
    esd_g, esd_u = eng.uncertainties.swat_esd(tol=1e-6, max_iter=300)
    assert 0 < esd_g < 0.1 and 0 < esd_u < 0.5


def test_write_res_carries_the_card(tmp_path):
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    eng = _engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec(bounds=False))
    res = tmp_path / "refined.res"
    res.write_text(write_res(eng.snapshot(), read_source(DATA / "swat.ins")))
    lines = res.read_text().splitlines()
    assert sum(line.startswith("SWAT") for line in lines) == 1
    assert [x.split()[0] for x in lines if x[:4] in ("WGHT", "SWAT", "FVAR")] == [
        "WGHT",
        "SWAT",
        "FVAR",
    ]
    assert shelx_swat(read_shelx(res)) == pytest.approx((0.5, 0.3), abs=1e-6)
    bare = tmp_path / "bare.ins"
    bare.write_text(re.sub(r"(?m)^SWAT.*\n", "", (DATA / "swat.ins").read_text()))
    assert shelx_swat(read_shelx(bare)) is None
    out = write_res(
        _engine(bare, Reflections(hkl, fo2, sig), solvent=SolventSpec()).snapshot(),
        read_source(bare),
    )
    assert re.search(r"(?m)^SWAT 0\.400000 2\.0000$", out)


def test_swat_is_refused_unless_requested():
    st = read_shelx(DATA / "swat.ins")
    with pytest.raises(
        UnsupportedModel, match=f"^{re.escape('the engine does not implement: SWAT (1x)')}$"
    ):
        RefinementProblem.of(st)
    RefinementProblem.of(st, swat=True)


@pytest.mark.parametrize(
    "cards, swat", [("EXTI 1.0\nSWAT 0.5 0.3\n", False), ("SWAT 0.5 0.3\nEXTI 1.0\n", True)]
)
def test_exti_and_swat_cards_are_refused_as_in_shelxl(tmp_path, cards, swat):
    ins = tmp_path / "b.ins"
    ins.write_text(re.sub(r"(?m)^SWAT.*\n", cards, (DATA / "swat.ins").read_text()))
    with pytest.raises(UnsupportedModel, match=r"^EXTI and SWAT may not be used together$"):
        check(resolve(K, {"solvent": "swat" if swat else "auto"}), read_shelx(ins))


@pytest.mark.parametrize("u", [0.01, 0.3])
def test_swat_u_of_the_input_is_evaluated_as_given(tmp_path, u):
    """Without the bounds, F_c at a ``SWAT`` U below the refinement guard is the spherical F_c
    times the factor of that U; the guard keeps U from falling below the input's value, not below
    0.05."""

    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    ins = tmp_path / "s.ins"
    ins.write_text((DATA / "swat.ins").read_text().replace("SWAT 0.5 0.3", f"SWAT 0.5 {u}"))
    data = Reflections(hkl, fo2, sig)
    eng = _engine(ins, data, solvent=SolventSpec(bounds=False))
    assert eng.swat == pytest.approx((0.5, u))
    bare = tmp_path / "bare.ins"
    bare.write_text(re.sub(r"(?m)^SWAT.*\n", "", ins.read_text()))
    plain = _engine(bare, data, swat=False)
    q = np.linalg.norm(eng.structure.cell.q(hkl), axis=1)
    factor = 1 - 0.5 * np.exp(-u * q**2 / 2)
    resolved = 2 * np.pi / q < 6.5
    np.testing.assert_allclose(
        eng.fc()[resolved], (plain.fc() * factor)[resolved], rtol=1e-6, atol=1e-8
    )
    theta = eng.parameters.p.detach().clone()
    eng.parameters.layout.view(theta, "swat")[1] = 0.0
    assert float(eng.parameters._model(theta).swat[1]) == pytest.approx(min(0.05, u))


@pytest.mark.parametrize(
    "card, warned", [("0.8 3.0", False), ("8.3 4.6", True), ("0.5 0.3", True), ("0.5 0.01", True)]
)
def test_a_swat_outside_its_physical_range_is_warned_about(tmp_path, caplog, card, warned):
    ins = tmp_path / "s.ins"
    ins.write_text(re.sub(r"(?m)^SWAT.*$", f"SWAT {card}", (DATA / "swat.ins").read_text()))
    out = tmp_path / "run"
    with caplog.at_level("WARNING"):
        main(
            [
                "refine",
                "kinematical",
                str(ins),
                str(DATA / "m08.hkl"),
                str(out),
                "--ff",
                "iam",
                "--device",
                "cpu",
                "--cycles",
                "0",
                "--swat-bounds",
                "off",
            ]
        )
    note = json.loads((out / "result.json").read_text()).get("swat_warning")
    assert (note is not None) == warned
    assert [r.message for r in caplog.records if "solvent layer" in r.message] == (
        [note] if warned else []
    )
    if warned:
        assert "--solvent none" in note


@pytest.mark.parametrize(
    "g, u, warned",
    [
        (0.82, 2.04, False),
        (0.0, 1.0, False),
        (1.0, 10.0, False),
        (1.05, 1.34, True),
        (0.24, 0.14, True),
        (8.28, 4.58, True),
        (245.72, 15.04, True),
        (0.5, 10.5, True),
        (-0.1, 2.0, True),
    ],
)
def test_swat_warning_thresholds(g, u, warned):
    assert (swat_warning(g, u) is not None) == warned


def _lowq(noise=0.02):
    """``hkl``, ``|F_c|^2`` of ``swat_lowq.ins`` with its ``SWAT 0.5 2.0``, sigmas and d (A)."""

    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat_lowq.fcf")
    truth = _engine(DATA / "swat_lowq.ins", Reflections(hkl, fo2, sig), solvent=SolventSpec())
    fc2 = np.abs(truth.fc()) ** 2
    d = 2 * np.pi / np.linalg.norm(truth.structure.cell.q(hkl), axis=1)
    return hkl, fc2, noise * fc2 + 0.05 * np.sqrt(fc2.mean()), d


@pytest.mark.full
def test_the_bounds_hold_g_and_u_where_missing_low_angle_data_run_away():
    """The reflections with d > 10 A at zero intensity, as missing low-angle data are deposited,
    and protein weights (``WGHT 0.2``): unbounded, g runs far above 1; bounded, g is held at 1,
    for a wR2 at most 1 % (in wR2^2) above the unbounded one, the rise of the objective along the
    g-U valley from its minimum to g = 1 on the protein entries 5JZQ (0.08 %) and 7YZ7 (0.8 %)."""
    hkl, fc2, sig, d = _lowq()
    data = Reflections(hkl, np.where(d > 10, 0.0, fc2), sig)
    bounded = _engine(DATA / "swat_lowq.ins", data, solvent=SolventSpec(), weight=(0.2, 0.0))
    fit = bounded.refine(macrocycles=5, iterations=40, disorder_steps=1)
    g, u = bounded.swat
    assert g == 1.0 and 1.0 <= u <= 10.0
    assert bounded.parameters.swat_at_bound() == [True, False]
    assert bounded.parameters.active_clamps() == ["SWAT g held at its upper bound, 1"]
    free = _engine(
        DATA / "swat_lowq.ins", data, solvent=SolventSpec(bounds=False), weight=(0.2, 0.0)
    )
    free_fit = free.refine(macrocycles=5, iterations=40, disorder_steps=1)
    assert free.swat[0] > 5
    assert fit.wR2**2 < 1.01 * free_fit.wR2**2


def test_the_bounds_leave_a_minimum_inside_them_unchanged():
    """The reflections with d > 6.5 A removed and 2 % noise: g and U refine inside the bounds,
    and the bounded and unbounded refinements agree bit for bit."""
    hkl, fc2, sig, d = _lowq()
    fo2 = fc2 + sig * np.random.default_rng(0).normal(size=len(fc2))
    data = Reflections(hkl[d < 6.5], fo2[d < 6.5], sig[d < 6.5])
    runs = []
    for bounds in (True, False):
        eng = _engine(DATA / "swat_lowq.ins", data, solvent=SolventSpec(bounds=bounds))
        fit = eng.refine(macrocycles=3, iterations=40, disorder_steps=1)
        runs.append((eng.swat, fit.R1, fit.wR2, eng.fc()))
    assert 0.0 < runs[0][0][0] < 1.0 and 1.0 < runs[0][0][1] < 10.0
    assert runs[0][:3] == runs[1][:3]
    np.testing.assert_array_equal(runs[0][3], runs[1][3])


@pytest.mark.parametrize(
    "card, start",
    [
        ("1.05 1.34", (1.0, 1.34)),
        ("0.5 0.3", (0.5, 1.0)),
        ("8.3 12", (1.0, 10.0)),
        ("0.8 3", (0.8, 3.0)),
    ],
)
def test_a_start_outside_the_bounds_is_moved_onto_them(tmp_path, caplog, card, start):
    ins = tmp_path / "s.ins"
    ins.write_text(re.sub(r"(?m)^SWAT.*$", f"SWAT {card}", (DATA / "swat.ins").read_text()))
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    with caplog.at_level("WARNING"):
        eng = _engine(ins, Reflections(hkl, fo2, sig), solvent=SolventSpec())
    assert eng.swat == start
    moved = [r.message for r in caplog.records if "of the input is outside" in r.message]
    g, u = (float(v) for v in card.split())
    assert moved == (
        []
        if (g, u) == start
        else [
            f"SWAT g {g:g} U {u:g} Å^2 of the input is outside 0 <= g <= 1, 1 <= U <= 10 Å^2; the "
            f"refinement starts from g {start[0]:g} U {start[1]:g} Å^2"
        ]
    )


def test_a_parameter_at_its_bound_is_reported_without_an_esd(tmp_path, caplog):
    ins = tmp_path / "s.ins"
    ins.write_text(re.sub(r"(?m)^SWAT.*$", "SWAT 8.3 4.6", (DATA / "swat.ins").read_text()))
    out = tmp_path / "run"
    with caplog.at_level("WARNING"):
        main(
            [
                "refine",
                "kinematical",
                str(ins),
                str(DATA / "m08.hkl"),
                str(out),
                "--ff",
                "iam",
                "--device",
                "cpu",
                "--cycles",
                "0",
            ]
        )
    result = json.loads((out / "result.json").read_text())
    swat = result["swat"]
    assert (swat["g"], swat["U"], swat["at_bound"]) == (1.0, 4.6, ["g"])
    assert swat["esd_g"] is None and swat["esd_U"] > 0
    assert "SWAT g held at its upper bound, 1" in [r.message for r in caplog.records]
    assert "swat_warning" not in result


@pytest.mark.full
def test_without_the_bounds_only_the_u_floor_holds_g_and_u(tmp_path, monkeypatch):
    """``bounds=False``: the same refinement, bit for bit, as a model that leaves g free and keeps
    U at or above the smaller of 0.05 A^2 and its start, with no projection of the vector."""
    hkl, fo2, sig, _ = read_list6_fcf(DATA / "swat.fcf")
    start = tmp_path / "start.ins"
    start.write_text(re.sub(r"(?m)^SWAT.*$", "SWAT 2.0 0.06", (DATA / "swat.ins").read_text()))
    runs = []
    for floor_only in (False, True):
        if floor_only:
            model = RefinementParameters._model

            def floor(self, theta, model=model):
                swat = self.layout.view(theta, "swat")
                return model(self, theta)._replace(
                    swat=torch.stack([swat[0], swat[1].clamp(min=0.05)])
                )

            monkeypatch.setattr(RefinementParameters, "_model", floor)
        eng = _engine(start, Reflections(hkl, fo2, sig), solvent=SolventSpec(bounds=False))
        fit = eng.refine(macrocycles=3, iterations=40, disorder_steps=1)
        runs.append((eng.swat, fit.R1, eng.fc()))
    assert runs[0][0][0] > 1.0
    assert runs[0][:2] == runs[1][:2]
    np.testing.assert_array_equal(runs[0][2], runs[1][2])
