"""The engine's reading of the test inputs against SHELXL's, at zero cycles.

``tools/compare_shelxl.py`` compares them.

The glycine variants, the rigid group, the acentric alanine and the restraint model read their own
reflections; the rider models have none, and take SHELXL's ``F_c^2`` of the model with noise.
"""

import re
import shutil

import numpy as np
import pytest
import torch
from _workspace import shelxl_gated
from helpers import DATA, load_tool

from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.shelxl.program import read_fcf_list, run_shelxl
from formfactory.structure.reflections import merge_reflections
from formfactory.structure.shelx import read_hkl, read_shelx, write_hkl

compare = load_tool("compare_shelxl")

RIDERS = DATA.parent / "riders"

# the restraint model of test_shelxl_restraints.py with every restraint the engine reads
RESTRAINTS = """TITL restraint check, P1, beta 105
CELL 0.71073 12.0 13.0 14.0 90 105 90
ZERR 1 0.001 0.001 0.001 0 0 0
LATT 1
SFAC C H N O S
UNIT 4 8 4 4 4
DFIX 1.5 0.02 C4 C3
DFIX -3 C4 C1
DANG 2.5 0.04 C4 N1
SADI 0.02 C1 N1 N1 S1 S1 C5
SADI 0.02 O1 C1 C4 C3
FLAT 0.1 O1 C1 N1 S1 C5
RIGU 0.004 0.004
SIMU 0.04 0.08 1.7
DELU 0.01 0.01
ISOR 0.1 0.2
FVAR 1.0
C4 1 0.19585 0.43462 0.20706 11.0 0.03
C3 1 0.25925 0.35000 0.25142 11.0 0.045
O1 4 0.27532 0.15385 0.22184 11.0 0.02669 0.04380 =
  0.04450 -0.00210 0.01772 0.00102
C1 1 0.38314 0.19231 0.24773 11.0 0.02291 0.03053 =
  0.05000 0.01605 -0.00159 -0.00201
N1 3 0.36707 0.28846 0.27731 11.0 0.14967 0.04082 =
  0.09672 -0.00579 0.07810 0.01684
S1 5 0.47943 0.34231 0.37344 11.0 0.02713 0.06232 =
  0.04918 0.01825 0.01612 0.01326
C5 1 0.58956 0.40385 0.46218 11.0 0.06
H1 2 0.59283 0.47308 0.41781 11.0 -1.2
HKLF 4
END
"""

# a chloride and a nitrogen on the three-fold axes of P31c, the U12 of N1 not U11 / 2
TRIGONAL = """TITL three-fold axis, P31c
CELL 0.71073 8.2542 8.2542 6.9963 90 90 120
ZERR 2 0.001 0.001 0.001 0 0 0
LATT -1
SYMM -Y,X-Y,Z
SYMM -X+Y,-X,Z
SYMM Y,X,Z+1/2
SYMM X-Y,-Y,Z+1/2
SYMM -X,-X+Y,Z+1/2
SFAC Cl N C
UNIT 2 2 12
FVAR 1.0
CL1 1 0.000000 0.000000 0.250000 10.33333 0.01500 0.01500 0.01800 0 0 0.00750
N1 2 0.333300 0.666700 0.591300 10.33333 0.01630 0.01630 0.01670 0 0 0.00820
C1 3 0.180000 0.640000 0.480000 11.0 0.02000
HKLF 4
END
"""


def _shelxl_data(ins, d_min=1.0):
    """Write ``ins``'s ``.hkl``: SHELXL's ``F_c^2`` of the model for every unique reflection with
    ``d >= d_min``, with sigma ``0.02 F_c^2 + 0.5`` and Gaussian noise of that sigma."""
    structure = read_shelx(ins)
    n = np.ceil(structure.cell.lengths / d_min).astype(int)
    grid = np.stack(np.meshgrid(*(np.arange(-m, m + 1) for m in n), indexing="ij"), -1)
    hkl = grid.reshape(-1, 3)
    hkl = hkl[np.any(hkl != 0, axis=1)]
    hkl = hkl[2 * np.pi / np.linalg.norm(structure.cell.q(hkl), axis=1) >= d_min]
    hkl = np.unique(structure.operations.representative(hkl), axis=0)
    work = ins.parent / "fc"
    work.mkdir()
    text = re.sub(r"^(L\.S\.|LIST|CGLS).*\n", "", ins.read_text(), flags=re.M | re.I)
    (work / "fc.ins").write_text(
        re.sub(r"^FVAR", "L.S. 0\nLIST 4\nFVAR", text, count=1, flags=re.M)
    )
    write_hkl(work / "fc.hkl", hkl, np.ones(len(hkl)), np.ones(len(hkl)))
    run_shelxl(work / "fc.ins", work / "fc.log", threads=1)
    rows = read_fcf_list(work / "fc.fcf")
    sigma = 0.02 * rows[:, 3] + 0.5
    noise = np.random.default_rng(0).normal(size=len(rows))
    write_hkl(ins.with_suffix(".hkl"), rows[:, :3].astype(int), rows[:, 3] + sigma * noise, sigma)


def _input(tmp_path, ins, hkl=None, fab=None, text=None):
    """``ins`` (or ``text``) in ``tmp_path`` with its reflections, and its ``.fab`` beside it."""
    path = tmp_path / (ins if text is not None else ins.name)
    path.write_text(text if text is not None else ins.read_text())
    if fab is not None:
        shutil.copy(fab, path.with_suffix(".fab"))
    if hkl is None:
        _shelxl_data(path)
    else:
        shutil.copy(hkl, path.with_suffix(".hkl"))
    return path


def _compare(path):
    record = compare.compare_one(path, path.with_suffix(".hkl"), path.parent / "work")
    differs = [item["quantity"] for item in record["findings"] if item["status"] == "differs"]
    return record, differs


GLYCINE = [
    "m",
    "exti",
    "swat",
    "swat_lowq",
    "twin",
    "delu",
    "cycles",
    "electron",
    "abin",
    "abin_twin",
]


@shelxl_gated
@pytest.mark.parametrize("name", GLYCINE)
def test_a_glycine_variant_reads_as_in_shelxl(tmp_path, name):
    fab = DATA / "mask.fab" if name.startswith("abin") else None
    record, differs = _compare(_input(tmp_path, DATA / f"{name}.ins", DATA / "m08.hkl", fab))
    assert (record["verdict"], differs) == ("agrees", [])


@shelxl_gated
def test_a_twin_fraction_below_zero_gives_shelxl_s_r1_with_negative_f_c_squared_as_zero(tmp_path):
    (tmp_path / "twin.ins").write_text(
        (DATA / "twin.ins").read_text().replace("BASF 0.3", "BASF -0.2")
    )
    record, differs = _compare(_input(tmp_path, tmp_path / "twin.ins", DATA / "m08.hkl"))
    assert (record["verdict"], differs) == ("agrees", [])
    r1 = [f for f in record["findings"] if f["quantity"].startswith("R1")]
    assert len(r1) == 2 and all(np.isfinite(f["engine"]) for f in r1)


@shelxl_gated
@pytest.mark.parametrize(
    ("ins", "hkl"),
    [
        (DATA / "sump.ins", DATA / "sump.hkl"),
        (DATA.parent / "rigid" / "rigid.ins", DATA.parent / "rigid" / "rigid.hkl"),
        (DATA.parent / "acentric" / "acentric.ins", DATA.parent / "acentric" / "acentric.hkl"),
        (RIDERS / "ALA.ins", None),
        (RIDERS / "ALA_afix33.ins", None),
        (RIDERS / "DLASP.ins", None),
        (RIDERS / "MORPHINE.ins", None),
        (RIDERS / "GLY_olex2.res", None),
    ],
)
def test_a_test_model_reads_as_in_shelxl(tmp_path, ins, hkl):
    record, differs = _compare(_input(tmp_path, ins, hkl))
    assert (record["verdict"], differs) == ("agrees", [])


@shelxl_gated
def test_riding_hydrogens_that_shelxl_regenerates_are_a_documented_departure(tmp_path):
    record, _ = _compare(_input(tmp_path, RIDERS / "ALA_afix33.ins"))
    (item,) = [i for i in record["findings"] if i["quantity"].startswith("riding atoms")]
    assert item["status"] == "documented" and item["n"] > 0
    assert record["verdict"] == "agrees"


@shelxl_gated
def test_every_restraint_class_reads_as_in_shelxl(tmp_path):
    record, differs = _compare(_input(tmp_path, "r.ins", text=RESTRAINTS))
    assert (record["verdict"], differs) == ("agrees", [])
    each = {i["quantity"] for i in record["findings"] if i["quantity"].endswith(": each")}
    assert each == {f"{kind} restraints: each" for kind in ("DFIX", "RIGU", "SIMU", "DELU", "ISOR")}


@shelxl_gated
def test_merg_4_is_refused_by_the_engine(tmp_path):
    text = (DATA / "m.ins").read_text().replace("OMIT 1 0 1", "OMIT 1 0 1\nMERG 4")
    record, _ = _compare(_input(tmp_path, "merg4.ins", DATA / "m08.hkl", text=text))
    assert record["verdict"] == "engine refuses"
    assert "MERG" in record["message"]


def test_a_single_observation_keeps_its_sigma():
    raw = read_hkl(DATA / "m08.hkl")
    group = RefinementProblem.of(read_shelx(DATA / "m.ins")).merge_group
    merged = merge_reflections(raw.hkl, raw.fo2, raw.sigma, group)
    assert np.array_equal(np.sort(merged.sigma), np.sort(raw.sigma[raw.sigma > 0]))


@shelxl_gated
def test_the_weights_with_extinction_are_shelxl_s(tmp_path):
    text = (DATA / "m.ins").read_text().replace("WGHT    0.030000    0.020000", "WGHT 0.03 2")
    _, differs = _compare(_input(tmp_path, "exti.ins", DATA / "m08.hkl", text=text))
    assert differs == []


@shelxl_gated
def test_sadi_cards_that_share_a_distance_are_one_set(tmp_path):
    text = RESTRAINTS.replace("SADI 0.02 O1 C1 C4 C3", "SADI 0.02 O1 C1 C1 N1")
    _, differs = _compare(_input(tmp_path, "r.ins", text=text))
    assert differs == []


@shelxl_gated
def test_u_on_a_three_fold_axis_is_constrained_as_in_shelxl(tmp_path):
    _, differs = _compare(_input(tmp_path, "trigonal.ins", text=TRIGONAL))
    assert differs == []


@shelxl_gated
def test_a_number_in_exponent_notation_is_refused_by_the_engine(tmp_path):
    """SHELXL reads ``EXTI 5.8e-05`` as ``EXTI 5.8`` (and warns of an unusual EXTI)."""
    text = (DATA / "m.ins").read_text().replace("EXTI    1.000000", "EXTI 5.8e-05")
    record, _ = _compare(_input(tmp_path, "exti.ins", DATA / "m08.hkl", text=text))
    assert record["verdict"] == "engine refuses"
    assert "exponent notation" in record["message"]


@shelxl_gated
def test_the_comparison_leaves_torch_s_threads_and_deterministic_mode_as_they_were(tmp_path):
    path = _input(tmp_path, DATA / "m.ins", DATA / "m08.hkl")
    torch.set_num_threads(3)
    torch.use_deterministic_algorithms(True)
    assert compare.main([str(tmp_path / "out"), str(path)]) == 0
    assert (torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()) == (3, True)


@pytest.fixture
def stub_comparison(tmp_path, monkeypatch):
    """An input with an include and a ``.fab``, and a comparison that returns ``verdicts`` in turn.

    The programs are ``programs``, so that a test can change them.
    """
    work = tmp_path / "in"
    work.mkdir()
    (work / "m.ins").write_text("TITL\n+r\nHKLF 4\nEND\n")
    (work / "r.rests").write_text("DFIX 1.5 C1 C2\n")
    (work / "m.hkl").write_text("   1   0   0  10.0   1.0\n")
    (work / "m.fab").write_text("   1   0   0   0.5   0.0\n")
    state = {"verdicts": ["agrees", "DIFFERS"], "calls": 0, "programs": {"engine": "1"}}

    def compare_one(ins, hkl, work, threads):
        state["calls"] += 1
        verdict = state["verdicts"][state["calls"] - 1]
        return {"ins": str(ins), "hkl": str(hkl), "verdict": verdict, "findings": []}

    monkeypatch.setattr(compare, "compare_one", compare_one)
    monkeypatch.setattr(compare, "programs", lambda: dict(state["programs"]), raising=False)
    state["run"] = lambda *args: compare.main([str(tmp_path / "out"), str(work / "m.ins"), *args])
    state["work"] = work
    return state


@pytest.mark.parametrize("change", ["m.ins", "r.rests", "m.hkl", "m.fab", "programs"])
def test_a_record_is_compared_again_when_its_input_or_the_programs_change(stub_comparison, change):
    state = stub_comparison
    assert (state["run"](), state["run"](), state["calls"]) == (0, 0, 1)
    if change == "programs":
        state["programs"]["engine"] = "2"
    else:
        with open(state["work"] / change, "a") as handle:
            handle.write("REM\n")
    assert (state["run"](), state["calls"]) == (1, 2)


def test_strict_mode_fails_unless_every_input_agrees(stub_comparison):
    stub_comparison["verdicts"] = ["SHELXL refuses"]
    assert stub_comparison["run"]() == 0
    assert stub_comparison["run"]("--strict") == 1
    assert stub_comparison["calls"] == 1
