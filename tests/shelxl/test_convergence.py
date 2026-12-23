"""The convergence line of an update: shift, term change and R1 since the recorded instructions."""

from __future__ import annotations

import numpy as np
import pytest
from helpers import DATA

from formfactory.shelxl.convergence import compare, r1_from_instructions, term_change
from formfactory.structure.source import Source

INS = (DATA / "m.ins").read_text()
A_ANGSTROM = 5.0870  # CELL a of m.ins; a shift along x alone is a fraction of it


def _refined(text: str, at: str = "12:00:01") -> str:
    """``text`` as SHELXL writes a ``.res``: with its time stamp under ``TITL``."""
    first, rest = text.split("\n", 1)
    return f"{first}\n    created by SHELXL-2025/1 at {at} on 23-Nov-2026\n{rest}"


def _moved(**shifts: float) -> str:
    """``m.ins`` with ``O1`` and ``O2`` moved by the given fractional ``x1``, ``y2``... amounts."""
    text = INS.replace("-0.168980", f"{-0.168980 + shifts.get('x1', 0):.6f}")
    return text.replace("0.089784", f"{0.089784 + shifts.get('y2', 0):.6f}")


def test_the_largest_shift_is_cartesian_and_names_its_atom():
    change = compare(Source(INS), Source(_refined(_moved(x1=0.004, y2=0.0002))))
    assert change.atom == "O1"
    assert change.shift_A == pytest.approx(0.004 * A_ANGSTROM, abs=1e-9)
    assert (change.n_shared, change.n_left_out) == (10, 0)
    assert change.verdict == "no term"
    assert change.line() == (
        "since the last update: largest shift 0.0203 Å (O1); convergence not "
        "judged: there is no earlier aspherical term to compare with"
    )


def test_a_shift_across_the_cell_boundary_is_the_short_way():
    change = compare(
        Source(_moved(x1=0.0)), Source(_moved(x1=0.0003).replace("-0.168680", "0.831320"))
    )
    assert change.shift_A == pytest.approx(0.0003 * A_ANGSTROM, abs=1e-9)


def test_term_change_is_the_relative_rms_over_the_shared_reflections():
    hkl_before = np.array([[1, 0, 0], [0, 2, 0], [0, 0, -3], [4, 4, 4]])
    before = np.array([3 + 4j, 1.0, -2j, 100.0])
    hkl_after = np.array([[0, 0, -3], [0, 2, 0], [1, 0, 0]])
    after = np.array([-2.2j, 1.1, 9.0])
    # shared: (3+4j, 1, -2j) -> (9, 1.1, -2.2j): |difference|^2 = 52, 0.01, 0.04 and
    # |after|^2 = 81, 1.21, 4.84
    assert term_change(hkl_before, before, hkl_after, after) == pytest.approx(
        np.sqrt(52.05 / 87.05), rel=1e-12
    )
    assert term_change(hkl_before, before, hkl_before, before) == 0.0


def test_the_term_change_leaves_out_the_mask_both_terms_hold():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    mask, before = np.array([30.0, -20j]), np.array([1 + 1j, -0.5])
    assert term_change(hkl, mask + before, hkl, mask + 1.1 * before, mask) == pytest.approx(
        0.1 / 1.1, rel=1e-12
    )
    assert term_change(hkl, mask, hkl, mask + before, mask) is None


def test_the_term_change_is_not_told_from_a_zero_term_or_without_shared_reflections():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    assert term_change(hkl, np.zeros(2, dtype=complex), hkl, np.ones(2)) is None
    assert term_change(hkl, np.ones(2), hkl, np.zeros(2, dtype=complex)) is None
    assert term_change(hkl, np.ones(2), hkl + 5, np.ones(2)) is None


def test_the_line_gives_the_term_change_and_r1():
    text = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    before = Source(INS + text)
    after = Source(_refined(_moved(x1=0.0001)) + text.replace("0.0206", "0.0203"))
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    term = (hkl, np.array([1.0, 1.0]), hkl, np.array([1.0, 1.0 + 0.2j]))
    change = compare(before, after, term=term)
    assert change.r1_before == 0.0206 and change.r1_after == 0.0203
    assert change.term_change == pytest.approx(np.sqrt(0.02 / 1.02))
    assert change.line() == (
        "since the last update: largest shift 0.0005 Å (O1), aspherical term changed by 14.0 %, "
        "R1 0.0206 to 0.0203; not converged: the term changed by more than 1 % and R1 changed "
        "by more than 0.0001"
    )


def test_r1_is_the_last_value_over_4_sigma_or_absent():
    lines = (
        "REM R1 = 0.0300 for 500 Fo > 4sig(Fo) and 0.0400 for all 600 data\n"
        "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    )
    assert r1_from_instructions(INS + lines) == 0.0206
    assert r1_from_instructions(INS) is None
    assert compare(Source(INS), Source(INS + lines)).r1_before is None
    assert "R1" not in compare(Source(INS), Source(INS + lines)).line()


def test_different_atom_lists_leave_the_extra_atoms_out_and_give_no_verdict():
    without_h = (
        "\n".join(line for line in INS.splitlines() if not line.startswith(("H", "AFIX"))) + "\n"
    )
    change = compare(Source(without_h), Source(_refined(_moved(x1=0.0001))))
    assert (change.n_shared, change.n_left_out) == (5, 5)
    assert change.atom == "O1"
    assert not change.converged
    assert change.line() == (
        "since the last update: largest shift 0.0005 Å (O1); convergence not "
        "judged: the model changed since the last update: 5 atoms added or removed"
    )


def test_the_term_criterion_converges_when_the_term_stops_changing_whatever_the_atoms_do():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    term = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    hopping = Source(_refined(_moved(x1=0.004)) + r1)
    assert compare(Source(INS + r1), hopping, term=term).converged


def test_the_term_criterion_does_not_converge_while_the_term_or_r1_still_changes():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    still = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.2j]))
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = {} for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    before = Source(INS + r1.format("0.0206"))
    assert (
        compare(before, Source(_refined(INS) + r1.format("0.0206")), term=still)
        .line()
        .endswith("; not converged: the term changed by more than 1 %")
    )
    moved = compare(before, Source(_refined(INS) + r1.format("0.0300")), term=same)
    assert moved.line().endswith("; not converged: R1 changed by more than 0.0001")
    assert moved.verdict == "changing"
    assert compare(before, Source(_refined(INS) + r1.format("0.0206")), term=same).converged


def test_the_term_criterion_gives_no_verdict_without_a_term_to_compare():
    change = compare(Source(INS), Source(_refined(INS)))
    assert change.verdict == "no term"
    assert change.line() == (
        "since the last update: largest shift 0.0000 Å (O1); convergence not "
        "judged: there is no earlier aspherical term to compare with"
    )


def test_an_unreadable_r1_is_not_a_converged_one():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    with_r1 = Source(_refined(INS) + r1)
    assert compare(Source(INS + r1), with_r1, term=same).converged
    unknown = compare(Source(INS), with_r1, term=same)
    assert unknown.verdict == "no R1"
    assert unknown.line().endswith(
        "; convergence not judged: the previous model has no R1 from SHELXL"
    )
    assert compare(Source(INS + r1), Source(_refined(INS)), term=same).verdict == "no R1"


def test_no_verdict_without_a_shelxl_run_since_the_last_update():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    for before, after in [
        (_refined(INS) + r1, _refined(INS) + r1),
        (_refined(INS) + r1, INS + r1),
        (INS + r1, INS + r1),
    ]:
        change = compare(Source(before), Source(after), term=same)
        assert change.verdict == "not refined"
        assert change.line() == (
            "no comparison with the last update: SHELXL has not refined this .ins since"
        )
    later = Source(_refined(INS, at="12:00:02") + r1)
    assert compare(Source(_refined(INS) + r1), later, term=same).converged


def test_no_verdict_after_an_edit_of_the_model_since_the_last_update():
    """Freeing the H atoms of the refined .res leaves term and R1 as they were, but SHELXL has
    not refined that model yet."""
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    free_h = "\n".join(line for line in INS.splitlines() if not line.startswith("AFIX")) + "\n"
    change = compare(Source(INS + r1), Source(_refined(free_h) + r1), term=same)
    assert (change.verdict, change.edited) == ("edited", ("H4", "H5", "H6", "H8", "H9"))
    assert change.line().endswith(
        "; convergence not judged: the model changed since the last update: the AFIX, PART or "
        "riding U of 5 atoms (H4, H5, H6, ...)"
    )
    riding_u = INS.replace("11.00000 -3.00000", "11.00000  0.05000")
    assert compare(Source(INS + r1), Source(_refined(riding_u) + r1), term=same).edited == (
        "H4",
        "H5",
        "H6",
    )


def test_changing_the_riding_multiplier_prevents_a_convergence_verdict():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    before = INS.replace("-3.00000", "-1.50000")
    after = before.replace("-1.50000", "-1.20000")
    change = compare(Source(before + r1), Source(_refined(after) + r1), term=same)
    assert (change.verdict, change.edited) == ("edited", ("H4", "H5", "H6"))


def test_no_verdict_when_the_last_term_came_from_another_model_or_other_settings():
    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    same = (hkl, np.array([1.0, 1.0j]), hkl, np.array([1.0, 1.0j]))
    r1 = "REM R1 = 0.0206 for 543 Fo > 4sig(Fo) and 0.0234 for all 616 data\n"
    before, after = Source(INS + r1), Source(_refined(INS) + r1)
    run = {
        "model": {"name": "l.pt", "sha256": "a"},
        "settings": {"radiation": "xray", "partition": "hirshfeld", "unit": "cell"},
    }
    assert compare(before, after, term=same, runs=(run, run)).converged
    other_model = {**run, "model": {"name": "l.pt", "sha256": "b"}}
    change = compare(before, after, term=same, runs=(other_model, run))
    assert (change.verdict, change.other_run) == ("other run", ("model",))
    assert change.line().endswith(
        "; convergence not judged: the last term was computed with another density model"
    )
    made = {"name": "l.ckpt", "sha256": "a", "exported_with": {"metatrain": "1", "torch": "2"}}
    exported = {**run, "model": made}
    assert compare(before, after, term=same, runs=(exported, exported)).converged
    for earlier in (
        run,
        {**run, "model": {**made, "exported_with": {"metatrain": "1", "torch": "3"}}},
    ):
        assert compare(before, after, term=same, runs=(earlier, exported)).other_run == ("model",)
    other = {**other_model, "settings": {**run["settings"], "partition": "ri", "unit": "molecule"}}
    assert (
        compare(before, after, term=same, runs=(other, run))
        .line()
        .endswith("with another density model and other settings (partition, unit)")
    )
