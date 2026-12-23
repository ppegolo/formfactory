"""SHELX fixed codes (``10 + value``) on coordinates and displacement parameters."""

import re

import gemmi
import numpy as np
import pytest
import torch
from _alanine import INS, unit
from _alanine import hkl as _hkl
from helpers import block

from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.refined import write_res
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.source import Source

N1_XYZ = "0.647131  0.137532  0.183030"
N1_U = "0.01561  0.01603 =\n  0.01418 -0.00113  0.00048  0.00111"
HELD_XYZ = "10.647131 10.137532 10.183030"
HELD_U = "10.01561 10.01603 =\n  10.01418 9.99887 10.00048 10.00111"


def _held(xyz=False, u=False, c1_xyz=False):
    return parse_shelx(_held_text(xyz, u, c1_xyz))


def _held_text(xyz=False, u=False, c1_xyz=False):
    text = INS
    if xyz:
        text = text.replace(N1_XYZ, HELD_XYZ)
    if u:
        text = text.replace(N1_U, HELD_U)
    if c1_xyz:
        text = text.replace("0.570000  0.200000  0.380000", "10.570000 10.200000 10.380000")
    return text


def _engine(structure, noise=0.0, riding="idealised"):
    """An engine on data from ``structure``, started ``noise`` off."""
    hkl = _hkl(0.8)
    ff = iam_form_factors(structure)
    problem = RefinementProblem.of(structure, riding=riding)
    fo2 = 3.0 * Engine(problem, unit(hkl), ff, device="cpu").fc2()
    eng = Engine(
        problem,
        Reflections(hkl, fo2, 0.01 * np.sqrt(fo2) + 1e-3),
        ff,
        device="cpu",
        weight=(0.0, 0.0),
    )
    if noise:
        rng = np.random.default_rng(0)
        with torch.no_grad():
            for name in ("x", "u"):
                px = block(eng.parameters, name)
                px += torch.as_tensor(rng.normal(scale=noise, size=px.shape))
    return eng


def test_held_coordinates_are_not_parameters_and_stay_exactly():
    structure = _held(xyz=True)
    n1 = structure.atoms[1]
    assert n1.frac_code == (1, 1, 1)
    np.testing.assert_allclose(n1.frac, [0.647131, 0.137532, 0.183030])
    eng = _engine(structure, noise=3.0)
    p = eng.parameters
    assert block(p, "x").shape == (2, 3)  # O1 and C1; N1 is held, H1 rides
    assert list(p.fixed_x) == [1] and list(p.ride) == [3]
    start = p.positions().detach().numpy().copy()
    eng.refine(macrocycles=1, iterations=100)
    end = p.positions().detach().numpy()
    np.testing.assert_allclose(end[1], start[1], atol=1e-12)
    assert np.abs(end[[0, 2]] - start[[0, 2]]).max() > 1e-3
    frac, _ = p.refined()
    np.testing.assert_allclose(frac[1], n1.frac, atol=1e-12)


def test_the_neighbours_of_a_held_atom_converge_around_it():
    structure = _held(xyz=True)
    eng = _engine(structure, noise=3.0)
    truth = Engine(
        RefinementProblem.of(structure), unit(_hkl(0.8)), iam_form_factors(structure), device="cpu"
    )
    fit = eng.refine(macrocycles=1, iterations=100)
    assert fit.R1 < 1e-4
    np.testing.assert_allclose(
        eng.parameters.positions().detach().numpy(),
        truth.parameters.positions().detach().numpy(),
        atol=1e-4,
    )


def test_a_rider_on_a_held_pivot_still_rides():
    structure = _held(c1_xyz=True)
    for riding in ("translate", "idealised"):
        eng = _engine(structure, noise=3.0, riding=riding)
        p = eng.parameters
        assert list(p.fixed_x) == [2] and list(p.ride) == [3]
        start = p.positions().detach().numpy().copy()
        eng.refine(macrocycles=1, iterations=20)
        end = p.positions().detach().numpy()
        np.testing.assert_allclose(end[2], start[2], atol=1e-12)
        np.testing.assert_allclose(
            np.linalg.norm(end[3] - end[2]), np.linalg.norm(start[3] - start[2]), atol=1e-9
        )
        if riding == "translate":
            np.testing.assert_allclose(end[3], start[3], atol=1e-12)


def test_held_displacement_parameters_stay():
    structure = _held(u=True)
    assert structure.atoms[1].adp_code == (1,) * 6
    eng = _engine(structure, noise=3.0)
    p = eng.parameters
    assert block(p, "u").shape == (1, 6) and list(p.fixed_u) == [1]
    start = p.u6().detach().numpy().copy()
    eng.refine(macrocycles=1, iterations=100)
    end = p.u6().detach().numpy()
    np.testing.assert_allclose(end[1], start[1], atol=1e-12)
    assert np.abs(end[0] - start[0]).max() > 1e-6


def test_a_held_isotropic_displacement_parameter_stays():
    structure = parse_shelx(INS.replace("11.00000  0.02000", "11.00000  10.02000"))
    c1 = structure.atoms[2]
    assert c1.uiso == pytest.approx(0.02) and c1.adp_code == (1,)
    eng = _engine(structure, noise=3.0)
    assert list(eng.parameters.fixed_u) == [2] and block(eng.parameters, "iso").numel() == 0
    eng.refine(macrocycles=1, iterations=50)
    np.testing.assert_allclose(
        eng.parameters.u6().detach().numpy()[2], [0.02] * 3 + [0] * 3, atol=1e-12
    )


def test_res_round_trip_keeps_the_codes():
    source = Source(_held_text(xyz=True, u=True))
    structure = parse_shelx(source.text)
    eng = _engine(structure, noise=3.0)
    eng.refine(macrocycles=1, iterations=20)
    text = write_res(eng.snapshot(), source)
    assert "10.647131 10.137532 10.183030" in text
    back = parse_shelx(text)
    assert [a.frac_code for a in back.atoms] == [(0, 0, 0), (1, 1, 1), (0, 0, 0), (0, 0, 0)]
    assert [a.adp_code for a in back.atoms][1] == (1,) * 6
    np.testing.assert_allclose(back.atoms[1].frac, structure.atoms[1].frac, atol=1e-6)
    np.testing.assert_allclose(back.atoms[1].aniso, structure.atoms[1].aniso, atol=1e-5)
    restart = Engine(
        RefinementProblem.of(back), unit(_hkl(0.8)), iam_form_factors(back), device="cpu"
    )
    assert list(restart.parameters.fixed_x) == [1] and list(restart.parameters.fixed_u) == [1]


def test_held_parameters_have_no_uncertainty():
    structure = _held(xyz=True, u=True)
    eng = _engine(structure, noise=1.0)
    eng.refine(macrocycles=1, iterations=50)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    su = eng.uncertainties.site_uncertainties()
    assert (su["frac"][1] == 0).all() and (su["u_cif"][1] == 0).all() and su["u_eq"][1] == 0
    assert (su["frac"][[0, 2]] > 0).all() and (su["u_cif"][0] > 0).all()
    assert eng.parameters.n_parameters == eng.parameters.layout.n - eng.parameters.n_constrained


def test_held_coordinates_still_scatter():
    structure, free = _held(xyz=True), parse_shelx(INS)
    hkl = unit(_hkl(0.8))
    ff = iam_form_factors(structure)
    held = Engine(RefinementProblem.of(structure), hkl, ff, device="cpu").fc2()
    reference = Engine(RefinementProblem.of(free), hkl, iam_form_factors(free), device="cpu").fc2()
    np.testing.assert_allclose(held, reference, rtol=1e-12)


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        (
            "0.647131  0.137532",
            "20.647131 0.137532",
            "a free-variable code on the coordinates of N1 (only 10 + value, which holds a "
            "parameter, is implemented there)",
        ),
        (
            "0.647131  0.137532",
            "10.647131 0.137532",
            "coordinates held for some of N1 only (hold all of an atom's or none)",
        ),
        (
            "0.01561  0.01603 =",
            "10.01561 10.01603 =",
            "displacement parameters held for some of N1 only (hold all of an atom's or none)",
        ),
        (
            "0.01561  0.01603 =",
            "20.01561 0.01603 =",
            "a free-variable code on the displacement parameters of N1 (only 10 + value, which "
            "holds a parameter, is implemented there)",
        ),
    ],
)
def test_other_codes_on_coordinates_and_displacements_are_refused(old, new, message):
    structure = parse_shelx(INS.replace(old, new).replace("FVAR 1.0", "FVAR 1.0 0.5"))
    with pytest.raises(
        UnsupportedModel, match=f"^{re.escape('the engine does not implement: ' + message)}$"
    ):
        Engine(
            RefinementProblem.of(structure),
            unit(_hkl(0.8)),
            iam_form_factors(structure),
            device="cpu",
        )


def test_a_held_atom_of_a_run_is_written_without_su_and_with_its_code(tmp_path):
    from helpers import DATA

    from formfactory._cli.cli import main

    old = "-0.168980    0.146798    0.106638"
    ins = (DATA / "m.ins").read_text()
    assert old in ins
    (tmp_path / "m.ins").write_text(ins.replace(old, "9.831020   10.146798   10.106638"))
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
    block_ = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    columns = [list(block_.find_loop(f"_atom_site_fract_{axis}")) for axis in "xyz"]
    assert [c[0] for c in columns] == ["-0.16898", "0.146798", "0.106638"]
    assert all("(" in c[1] for c in columns)  # O2 is refined
    res = parse_shelx((out / "refined.res").read_text())
    assert res.atoms[0].frac_code == (1, 1, 1)
    np.testing.assert_allclose(res.atoms[0].frac, [-0.16898, 0.146798, 0.106638], atol=1e-6)


def _written(frac):
    """The ``.res`` of the toy model with the refined coordinates replaced by ``frac``."""
    from dataclasses import replace

    structure = parse_shelx(INS)
    snapshot = Engine(
        RefinementProblem.of(structure), unit(_hkl(0.8)), iam_form_factors(structure), device="cpu"
    ).snapshot()
    return write_res(replace(snapshot, frac=np.asarray(frac)), Source(INS))


def test_a_coordinate_of_5_or_more_is_written_translated_into_the_cell():
    structure = parse_shelx(INS)
    frac = structure.frac.copy()
    frac[1, 0] += 7.0  # N1 x = 7.647131
    frac[0, 1] -= 6.0  # O1 y = -5.916214
    text = _written(frac)
    back = parse_shelx(text)
    assert [a.frac_code for a in back.atoms] == [(0, 0, 0)] * 4
    np.testing.assert_allclose(back.frac[1], [0.647131, 0.137532, 0.183030], atol=1e-6)
    np.testing.assert_allclose(back.frac[0], [0.726744, 0.083786, 0.624365], atol=1e-6)
    np.testing.assert_allclose(back.frac[[2, 3]], structure.frac[[2, 3]], atol=1e-6)
    restart = Engine(
        RefinementProblem.of(back), unit(_hkl(0.8)), iam_form_factors(back), device="cpu"
    )
    assert list(restart.parameters.fixed_x) == []


def test_a_rider_is_translated_with_its_pivot():
    structure = parse_shelx(INS)
    frac = structure.frac.copy()
    frac[[2, 3], 0] += 4.5  # C1 x = 5.07, H1 x = 4.98: the pivot alone crosses 5
    back = parse_shelx(_written(frac))
    np.testing.assert_allclose(back.frac[[2, 3], 0], [0.07, -0.02], atol=1e-6)
    assert [a.frac_code for a in back.atoms[2:]] == [(0, 0, 0)] * 2
