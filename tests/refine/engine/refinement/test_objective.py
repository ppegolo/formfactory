"""The least-squares objective: the restraint terms (``RIGU``, ``ISOR``, ``SIMU``, ``FLAT``,
``SADI``) and their scaling."""

import re
from dataclasses import replace

import numpy as np
import pytest
import torch
from _alanine import INS, unit, with_atom
from _alanine import hkl as _hkl
from helpers import penalty, terms_of

from formfactory.core.errors import UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.restraint_cards import adp_restraint_cards
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx, read_shelx


def test_adp_restraints_false_skips_rigu_isor(tmp_path):
    path = tmp_path / "global.ins"
    path.write_text(INS.replace("HKLF 4", "RIGU\nISOR 0.1 0.2\nHKLF 4"))
    model = read_shelx(path)
    hkl = _hkl(0.7)
    engine = Engine(
        RefinementProblem.of(model),
        unit(hkl),
        iam_form_factors(model),
        device="cpu",
        restraints=RestraintSpec(adp=False),
    )
    assert engine.loss.adp_cards == {}
    assert engine.loss.terms == []


def test_the_problem_refuses_rigu_and_isor_on_named_atoms(tmp_path):
    path = tmp_path / "named.ins"
    path.write_text(INS.replace("HKLF 4", "RIGU O1 N1\nISOR_EOH O1 N1 C1\nHKLF 4"))
    message = "the engine does not implement: ISOR on named atoms (1x), RIGU on named atoms (1x)"
    with pytest.raises(UnsupportedModel, match=f"^{re.escape(message)}$"):
        RefinementProblem.of(read_shelx(path))


def test_the_engine_restrains_with_the_cards_of_its_problem_unless_told_otherwise(tmp_path):
    path = tmp_path / "dfix.ins"
    path.write_text(INS.replace("HKLF 4", "DFIX 1.4 O1 N1\nHKLF 4"))
    model = read_shelx(path)
    problem = RefinementProblem.of(model)
    assert len(problem.geometry) == 1
    engine = Engine(problem, unit(_hkl(0.7)), iam_form_factors(model), device="cpu")
    assert [t.kind for t in engine.loss.terms] == ["DFIX"]
    bare = Engine(
        problem,
        unit(_hkl(0.7)),
        iam_form_factors(model),
        device="cpu",
        restraints=RestraintSpec(geometry=[]),
    )
    assert bare.loss.terms == []


def test_the_adp_restraint_cards_skip_named_atoms_and_keep_the_global_cards(tmp_path):
    path = tmp_path / "named.ins"
    path.write_text(
        INS.replace("HKLF 4", "RIGU O1 N1\nISOR_EOH O1 N1 C1\nISOR 0.1 0.2\nDELU 0.01 0.01\nHKLF 4")
    )
    named = read_shelx(path)
    assert adp_restraint_cards(named) == {"ISOR": (0.1, 0.2), "DELU": (0.01, 0.01)}
    # the engine of the global cards alone, which the problem accepts, restrains with them
    path.write_text(INS.replace("HKLF 4", "ISOR 0.1 0.2\nDELU 0.01 0.01\nHKLF 4"))
    model = read_shelx(path)
    engine = Engine(
        RefinementProblem.of(model), unit(_hkl(0.7)), iam_form_factors(model), device="cpu"
    )
    assert engine.loss.adp_cards == {"ISOR": (0.1, 0.2), "DELU": (0.01, 0.01)}
    assert "ISOR" in {t.kind for t in engine.loss.terms}


def test_rigu_and_isor_vanish_for_a_rigid_isotropic_pair(structure):
    hkl = _hkl()
    # N1 1.42 A from O1 along c, so the two are bonded
    structure = with_atom(structure, 1, frac=np.array([0.726744, 0.083786, 0.380000]))
    structure = replace(
        structure,
        undecoded=parse_shelx(
            INS.replace("HKLF 4", "RIGU 0.004 0.004\nISOR 0.1 0.2\nHKLF 4")
        ).undecoded,
    )
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    with torch.no_grad():
        x = eng.parameters.positions()
        u = eng.parameters.u6().clone()
        u[:2] = torch.tensor([0.02, 0.02, 0.02, 0.0, 0.0, 0.0])
        assert float(penalty(eng, x, u)) == pytest.approx(0.0, abs=1e-20)
        # stretch O1 along the O1-N1 vector: RIGU sees (0.01 / sigma)^2 (isotropic U is a
        # rigid body) with the esd 0.004 d sqrt(1 + (U_eq,O1 + U_eq,N1) / 0.4^2)
        z = (x[1] - x[0]) / torch.linalg.norm(x[1] - x[0])
        m = 0.02 * torch.eye(3, dtype=u.dtype) + 0.01 * torch.outer(z, z)
        u[0] = torch.stack([m[0, 0], m[1, 1], m[2, 2], m[0, 1], m[0, 2], m[1, 2]])
        eng.loss.terms = [t for t in eng.loss.terms if t.kind != "ISOR"]
        d = float(torch.linalg.norm(x[1] - x[0]))
        sigma = 0.004 * d * np.sqrt(1 + ((0.02 + 0.01 / 3) + 0.02) / 0.4**2)
        assert float(penalty(eng, x, u)) == pytest.approx((0.01 / sigma) ** 2)


@pytest.mark.full
def test_goof_restraint_scaling_is_invariant_to_the_weight_scale(structure):
    """As in SHELXL, restraints are scaled by the mean weighted squared residual of the data; with
    scaling "none" the restraint wins."""
    from formfactory.refine.engine.refinement.restraints import DistanceRestraint

    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = truth.fc2()
    rng = np.random.default_rng(2)
    sig = 0.02 * fo2 + 1e-3
    fo2 = fo2 + rng.normal(size=len(fo2)) * sig
    rest = [DistanceRestraint(0, 1, 2.0, 0.02)]  # O1-N1 is 2.57 Å in the model

    def refined_distance(t, scaling):
        eng = Engine(
            RefinementProblem.of(structure),
            Reflections(hkl, fo2, t * sig),
            ff,
            device="cpu",
            weight=(0.0, 0.0),
            restraints=RestraintSpec(geometry=rest, scaling=scaling),
        )
        eng.refine(macrocycles=2, iterations=100)
        with torch.no_grad():
            x = eng.parameters.positions()
            return float(torch.linalg.norm(x[0] - x[1]))

    goof = [refined_distance(t, "goof") for t in (1.0, 4.0)]
    raw = [refined_distance(t, "none") for t in (1.0, 4.0)]
    assert goof[0] == pytest.approx(goof[1], abs=2e-4)
    assert abs(raw[1] - raw[0]) > 10 * abs(goof[1] - goof[0])


def test_flat_and_sadi_follow_the_shelxl_definitions(structure):
    """FLAT is the triple product (x2 - x1) x (x3 - x1) . (xk - x1); SADI every pairwise
    difference of the distances."""
    from formfactory.refine.engine.refinement.restraints import (
        EqualDistanceRestraint,
        PlanarityRestraint,
    )

    hkl = _hkl()
    data = unit(hkl)
    ff = iam_form_factors(structure)
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        ff,
        device="cpu",
        restraints=RestraintSpec(geometry=[PlanarityRestraint([0, 1, 2, 3], 0.1)]),
    )
    with torch.no_grad():
        x = eng.parameters.positions()
        e = x[1:4] - x[0]
        vol = float(torch.dot(torch.linalg.cross(e[0], e[1]), e[2]))
        u = eng.parameters.u6()
        assert float(penalty(eng, x, u)) == pytest.approx((vol / 0.1) ** 2, rel=1e-10)
    pairs = [(0, 1), (0, 2), (1, 2)]
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        ff,
        device="cpu",
        restraints=RestraintSpec(geometry=[EqualDistanceRestraint(pairs, 0.02)]),
    )
    with torch.no_grad():
        x = eng.parameters.positions()
        d = [float(torch.linalg.norm(x[i] - x[j])) for i, j in pairs]
        expected = sum(((a - b) / 0.02) ** 2 for k, a in enumerate(d) for b in d[k + 1 :])
        assert float(penalty(eng, x, eng.parameters.u6())) == pytest.approx(expected, rel=1e-10)


def test_simu_restrains_the_u_difference_of_close_pairs(structure):
    hkl = _hkl()
    # N1 1.42 A from O1 along c: one pair closer than dmax, both atoms terminal
    structure = with_atom(structure, 1, frac=np.array([0.726744, 0.083786, 0.380000]))
    structure = replace(
        structure,
        undecoded=parse_shelx(INS.replace("HKLF 4", "SIMU 0.01 0.02 1.5\nHKLF 4")).undecoded,
    )
    eng = Engine(
        RefinementProblem.of(structure), unit(hkl), iam_form_factors(structure), device="cpu"
    )
    (simu,) = terms_of(eng, "SIMU")
    assert simu.atoms.tolist() == [[0, 1]]
    with torch.no_grad():
        x = eng.parameters.positions()
        u = eng.parameters.u6().clone()
        u[0] = torch.tensor([0.02, 0.03, 0.01, 0.004, -0.002, 0.001])
        u[1] = torch.tensor([0.025, 0.02, 0.012, 0.0, 0.001, 0.003])
        expected = (0.005**2 + 0.01**2 + 0.002**2 + 0.004**2 + 0.003**2 + 0.002**2) / 0.02**2
        assert float(penalty(eng, x, u)) == pytest.approx(expected)
        u[1] = u[0]
        assert float(penalty(eng, x, u)) == pytest.approx(0.0, abs=1e-20)


def test_simu_dmax_and_atom_list(structure):
    hkl = _hkl()
    structure = with_atom(structure, 1, frac=np.array([0.726744, 0.083786, 0.380000]))
    data = unit(hkl)

    def pairs(card):
        variant = replace(
            structure, undecoded=parse_shelx(INS.replace("HKLF 4", card + "\nHKLF 4")).undecoded
        )
        eng = Engine(RefinementProblem.of(variant), data, iam_form_factors(variant), device="cpu")
        return sum(len(t.atoms) for t in terms_of(eng, "SIMU"))

    assert pairs("SIMU 0.04 0.08 1.3") == 0
    assert pairs("SIMU 0.04 0.08 1.5 O1 N1") == 1
    assert pairs("SIMU 0.04 0.08 1.5 O1") == 0
    assert pairs("SIMU 0.04 0.08 1.5 O1 > N1") == 1
