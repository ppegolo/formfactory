"""``write_res``: the refined coordinates go to the atom they belong to."""

import re

import numpy as np
import pytest
from helpers import DATA, read_fcf

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.refined import RefinedModel, write_res
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.source import Source
from formfactory.structure.structure import occupancies

INS = """TITL x
CELL 0.71073 10 10 10 90 90 90
LATT -1
SFAC C N
UNIT 4 4
FVAR 1.0
C1 1 0.1 0.2 0.3
N2 2 0.4 0.5 0.6 11.0 0.05
C3 1 0.7 0.8 0.9 11.0 0.05
HKLF 4
END
"""


def test_an_atom_line_without_sof_does_not_shift_the_coordinates_of_the_next_atoms():
    structure = parse_shelx(INS)
    frac = structure.frac + 0.01
    u = np.stack([np.eye(3) * 0.05] * 3)
    res = write_res(
        RefinedModel(structure=structure, frac=frac, u_cart=u, occupancy=np.ones(3)), Source(INS)
    )
    written = parse_shelx(res)
    np.testing.assert_allclose(written.frac, frac, atol=1e-6)
    assert occupancies(written, {}).tolist() == [1.0, 1.0, 1.0]
    assert "C1 1 0.110000 0.210000 0.310000 11.0 0.05000" in res


def test_free_variables_on_several_fvar_cards_are_written_in_their_places():
    source = Source(INS.replace("FVAR 1.0", "FVAR 1.0 0.5 0.6\nFVAR 0.7 0.8\nFVAR 0.9"))
    structure = parse_shelx(source.text)
    model = RefinedModel(
        structure=structure,
        frac=structure.frac,
        u_cart=np.stack([np.eye(3) * 0.05] * 3),
        osf=2.0,
        occupancy=np.ones(3),
        weight_ab=(0.1, 0.2),
        free_variables={2: 0.25, 5: 0.75},
    )
    res = write_res(model, source)
    assert list(parse_shelx(res).fvar) == [2.0, 0.25, 0.6, 0.7, 0.75, 0.9]
    assert res.count("WGHT") == 1


GLYCINE = (DATA / "m.ins").read_text()
NO_EXTI = GLYCINE.replace("EXTI    1.000000\n", "")


@pytest.mark.parametrize(
    ("text", "swat", "written"),
    [
        (NO_EXTI, True, "SWAT "),
        (GLYCINE.replace("EXTI    1.000000", "EXTI 0.00002"), False, "EXTI "),
        ((DATA / "twin.ins").read_text(), True, "BASF 0."),
        (
            Source(re.sub(r"DISP .*\n", "", NO_EXTI))
            .with_disp(
                [
                    "DISP $O 0.0106 0.0060 0",
                    "DISP $N 0.0061 0.0033 0",
                    "DISP $C 0.0033 0.0016 0",
                    "DISP $H 0 0 0",
                ]
            )
            .text,
            False,
            "DISP $C",
        ),
        (
            NO_EXTI.replace(
                "FVAR       1.03880   0.24000   0.16000   0.44000",
                "FVAR 1.03880 0.24\nFVAR 0.16 0.44",
            ).replace(
                "C10 3     0.066560    0.120082    0.068848    11.00000",
                "C10 3    10.066560   10.120082   10.068848    21.00000",
            ),
            False,
            "FVAR ",
        ),
    ],
)
def test_a_written_res_is_accepted_by_the_problem_with_the_options_it_was_refined_with(
    text, swat, written
):
    hkl, (fc2, *_) = read_fcf(DATA / "twin.fcf", "_refln_observed_status")
    structure = parse_shelx(text)
    engine = Engine(
        RefinementProblem.of(structure, swat=swat),
        Reflections(hkl, fc2, np.maximum(0.02 * fc2, 0.1)),
        iam_form_factors(structure),
        device="cpu",
    )
    engine.refine(macrocycles=1, iterations=5)
    res = write_res(engine.snapshot(), Source(text))
    assert written in res
    assert not re.search(r"\d[eE][-+]?\d", res)
    RefinementProblem.of(parse_shelx(res), swat=swat)


def test_the_cell_card_gives_the_cell_the_coordinates_refer_to():
    from dataclasses import replace

    from formfactory.structure.cell import Cell

    text = (DATA / "m.ins").read_text()
    structure = parse_shelx(text)
    line = next(x for x in text.splitlines() if x.startswith("CELL"))
    for cell, card in (
        (structure.cell, line),
        (
            Cell.from_parameters(5.1, 11.8, 5.5, 90, 112, 90),
            f"CELL {line.split()[1]} 5.10000 11.80000 5.50000 90.00000 112.00000 90.00000",
        ),
    ):
        model = RefinedModel(
            structure=replace(structure, cell=cell),
            frac=structure.frac,
            u_cart=np.stack([np.eye(3) * 0.05] * len(structure.atoms)),
            occupancy=np.ones(len(structure.atoms)),
        )
        written = write_res(model, Source(text))
        assert next(x for x in written.splitlines() if x.startswith("CELL")) == card
