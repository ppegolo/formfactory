"""SHELXL's ``TWIN``/``BASF``: ``F_c^2 = (1 - BASF) |F(h)|^2 + BASF |F(M h)|^2``."""

import re
from dataclasses import replace

import numpy as np
import pytest
from helpers import DATA, iam_engine, read_fcf

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.compatibility import check
from formfactory.refine.engine.outputs.format import format_su
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import SolventSpec
from formfactory.refine.options import K, resolve
from formfactory.refine.refined import write_res
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx
from formfactory.structure.source import read_source


def test_fc2_matches_shelxl_for_a_twin_in_a_non_orthogonal_cell():
    """``twin.fcf``: SHELXL-2025/1 ``LIST 4`` of ``twin.ins`` (``swat.ins`` with ``TWIN -1 0 0 0
    -1 0 0 0 1`` and ``BASF 0.3``, ``L.S. 0``) on ``m08.hkl``; glycine has beta = 112 degrees, so
    the twin partner's index is not a symmetry image and SHELXL evaluates its form factors,
    diffuse solvent and isotropic displacement factors at the observed reflection's own s."""
    hkl, (fc2, fo2, sig) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    solvent = SolventSpec(bounds=False)  # SHELXL's SWAT 0.5 0.3, below the U bound
    eng = iam_engine(DATA / "twin.ins", Reflections(hkl, fo2, sig), swat=True, solvent=solvent)
    assert eng.basf == pytest.approx([0.3])
    mine = eng.fc2()
    assert np.abs(mine - fc2).sum() / fc2.sum() < 2e-4
    assert np.abs(mine - fc2).max() < 0.5
    first = iam_engine(DATA / "swat.ins", Reflections(hkl, fo2, sig), swat=True, solvent=solvent)
    assert np.abs(first.fc2() - fc2).max() > 100  # the twin matters here


def test_the_twin_fractions_have_the_su_of_basf_in_the_covariance():
    """No stored SHELXL listing has a refined ``BASF``: the su is checked against the covariance."""
    from formfactory.refine.engine.outputs.cif_writer import _twin_lines

    hkl, (fc2, *_) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    eng = iam_engine(
        DATA / "twin.ins",
        Reflections(hkl, fc2, np.maximum(0.02 * fc2, 0.1)),
        swat=True,
        solvent=SolventSpec(bounds=False),
        precision="double",
    )
    eng.refine(macrocycles=1, iterations=20)
    p = eng.parameters
    covariance = eng.uncertainties.parameter_covariance()
    j = p.layout["basf"].start
    expected = float(p.scale[j] * covariance[j, j].sqrt())
    su = eng.uncertainties.site_uncertainties(covariance=covariance)
    assert su["twin"] == pytest.approx([expected, expected], rel=1e-9)
    (basf,) = eng.basf
    assert _twin_lines(eng.snapshot(), su)[-2:] == [
        f"1 {format_su(1 - basf, expected)}",
        f"2 {format_su(basf, expected)}",
    ]


def test_a_twinned_run_records_basf_with_its_su(tmp_path):
    import json

    import gemmi

    from formfactory._cli.cli import main

    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(DATA / "twin.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--ff",
            "iam",
            "--device",
            "cpu",
            "--cycles",
            "1",
            "--iterations",
            "5",
        ]
    )
    result = json.loads((out / "result.json").read_text())
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    fractions = list(block.find_loop("_twin_individual_mass_fraction_refined"))
    assert fractions[1] == format_su(result["basf"][0], result["basf_esd"][0])


@pytest.mark.full
def test_basf_is_refined_and_written_back():
    hkl, (fc2, *_) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    sig = np.maximum(0.02 * fc2, 0.1)
    st = read_shelx(DATA / "twin.ins")
    st = replace(st, basf=(("BASF", "0.1"),))
    eng = Engine(
        RefinementProblem.of(st, riding="idealised", swat=True),
        Reflections(hkl, fc2, sig),
        iam_form_factors(st),
        device="cpu",
        solvent=SolventSpec(bounds=False),
    )
    eng.refine(macrocycles=4, iterations=100)
    assert eng.basf == pytest.approx([0.3], abs=0.01)
    lines = write_res(eng.snapshot(), read_source(DATA / "twin.ins")).splitlines()
    written = next(line for line in lines if line.startswith("BASF"))
    assert float(written.split()[1]) == pytest.approx(0.3, abs=1e-4)


def test_twin_cards_are_read_and_unsupported_ones_refused(tmp_path):
    st = read_shelx(DATA / "twin.ins")
    assert st.twin == (("TWIN", "-1", "0", "0", "0", "-1", "0", "0", "0", "1"),)
    assert st.basf == (("BASF", "0.3"),)
    problem = RefinementProblem.of(st, swat=True)
    assert [m.tolist() for m in problem.twin_laws] == [[[-1, 0, 0], [0, -1, 0], [0, 0, 1]]]
    assert problem.basf == (0.3,)
    text = (DATA / "twin.ins").read_text()
    card = "TWIN -1 0 0 0 -1 0 0 0 1"
    for name, edited, error, message in [
        (
            "three",
            text.replace(card, card + " 3"),
            UnsupportedModel,
            "TWIN with other than two components",
        ),
        ("nobasf", text.replace("BASF 0.3\n", ""), UnsupportedModel, "TWIN without BASF"),
        (
            "fraction",
            text.replace(card, "TWIN 1 0 0 0 -1 0 0.5 0 -1"),
            UnsupportedModel,
            "TWIN with a matrix that is not integer",
        ),
        ("one", text.replace(card, card + " 1"), UnsupportedModel, "TWIN with 1 components"),
        (
            "repeated",
            text.replace(card, f"{card}\n{card}"),
            UnsupportedModel,
            "TWIN is repeated, which SHELXL refuses",
        ),
        (
            "short",
            text.replace(card, "TWIN 1 0 0 0 -1"),
            UnsupportedModel,
            "TWIN needs a 3 x 3 matrix and optionally an integer number of components",
        ),
        (
            "letter",
            text.replace(card, "TWIN -1 0 0 0 -1 0 0 0 a"),
            InputError,
            "cannot read the instruction 'TWIN -1 0 0 0 -1 0 0 0 a'",
        ),
        (
            "basf",
            text.replace("BASF 0.3", "BASF x"),
            InputError,
            "cannot read the instruction 'BASF x'",
        ),
    ]:
        (tmp_path / f"{name}.ins").write_text(edited)
        with pytest.raises(error, match=f"^{re.escape(message)}$"):
            RefinementProblem.of(read_shelx(tmp_path / f"{name}.ins"), swat=True)


def test_extinction_with_a_twin_is_refused_for_refinement_only(tmp_path):
    from formfactory.refine.engine.refinement.instructions import shelx_exti
    from formfactory.refine.parameters import Constraints, StructureParameters
    from formfactory.tables.tsc import expand_hkl

    text = (DATA / "twin.ins").read_text().replace("SWAT 0.5 0.3", "EXTI 0.1")
    (tmp_path / "exti.ins").write_text(text)
    st = read_shelx(tmp_path / "exti.ins")
    with pytest.raises(UnsupportedModel, match="^EXTI with TWIN is not implemented$"):
        check(resolve(K, {}), st)
    assert shelx_exti(st) == 0.1
    params = StructureParameters(
        Constraints.of(st, riding="idealised"), device="cpu", precision="single"
    )
    assert params.unpack().x.shape == (len(st.atoms), 3)
    assert len(expand_hkl(st, np.array([[1, 2, 3]]))) > len(
        expand_hkl(read_shelx(DATA / "swat.ins"), np.array([[1, 2, 3]]))
    )
