"""Merging, absences and the reflections a refinement leaves out."""

import numpy as np
import pytest
from _alanine import INS, unit
from _alanine import hkl as _hkl

from formfactory.structure.reflections import Reflections, merge_reflections
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.symmetry import SymOps


def test_merge_reflections_averages_symmetry_equivalents():
    ops = SymOps.from_pairs([(np.eye(3), np.zeros(3)), (np.diag([-1, 1, -1]), np.zeros(3))])
    hkl = np.array([[1, 2, 3], [-1, 2, -3], [2, 0, 1]])
    data = merge_reflections(hkl, np.array([10.0, 20.0, 5.0]), np.array([1.0, 1.0, 2.0]), ops)
    assert len(data.hkl) == 2
    merged = dict(zip(map(tuple, data.hkl), data.fo2, strict=True))
    assert merged[(1, 2, 3)] == pytest.approx(50 / 3)
    assert merged[(2, 0, 1)] == pytest.approx(5.0)
    sigma = dict(zip(map(tuple, data.hkl), data.sigma, strict=True))
    assert sigma[(1, 2, 3)] == pytest.approx(5.0)  # |I_1 - I_2| / 2
    assert sigma[(2, 0, 1)] == pytest.approx(2.0)


def test_omit_drops_the_listed_reflection_and_its_friedel_mate(structure):
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    structure = parse_shelx(INS.replace("HKLF 4", "OMIT 2 0 0\nHKLF 4"))
    hkl = np.array([[2, 0, 0], [-2, 0, 0], [0, 2, 0]])
    kept = RefinementProblem.of(structure).select(Reflections(hkl, np.ones(3), np.ones(3)))
    assert kept.hkl.tolist() == [[0, 2, 0]]


def test_shel_drops_reflections_outside_the_resolution_range(structure):
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    hkl = _hkl()
    structure = parse_shelx(INS.replace("HKLF 4", "SHEL 3.0 1.2\nHKLF 4"))
    data = RefinementProblem.of(structure).select(unit(hkl))
    d = 1 / np.sqrt(((np.asarray(data.hkl) / np.array([5.9279, 12.2597, 5.7939])) ** 2).sum(1))
    assert 0 < len(data.hkl) < len(hkl)
    assert d.max() <= 3.0 + 1e-9 and d.min() >= 1.2 - 1e-9


def test_systematic_absences_are_dropped(structure):
    """P2_12_12_1: h00, 0k0, 00l with odd index are extinct and SHELXL rejects them."""
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    hkl = np.array([[1, 0, 0], [2, 0, 0], [0, 3, 0], [0, 0, 4], [1, 1, 0], [0, 0, 5]])
    assert structure.operations.absent(hkl).tolist() == [True, False, True, False, False, True]
    data = RefinementProblem.of(structure).select(Reflections(hkl, np.ones(6), np.ones(6)))
    assert np.asarray(data.hkl).tolist() == [[2, 0, 0], [0, 0, 4], [1, 1, 0]]


_TWO_FOLD = SymOps.from_pairs([(np.eye(3), np.zeros(3)), (np.diag([-1, 1, -1]), np.zeros(3))])


def test_agreeing_equivalents_keep_the_propagated_sigma():
    hkl = np.array([[1, 2, 3], [-1, 2, -3]])
    data = merge_reflections(hkl, np.array([10.0, 10.1]), np.array([1.0, 1.0]), _TWO_FOLD)
    assert data.sigma == pytest.approx([1 / np.sqrt(2)])
    assert data.fo2 == pytest.approx([(10 * 10.0 + 10.1 * 10.1) / 20.1])


def test_three_disagreeing_equivalents_take_the_scatter_of_their_unweighted_mean():
    hkl = np.array([[1, 2, 3], [-1, 2, -3], [1, 2, 3]])
    data = merge_reflections(hkl, np.array([10.0, 12.0, 14.0]), np.ones(3), _TWO_FOLD)
    assert data.sigma == pytest.approx([np.sqrt(8 / 6)])
    assert data.fo2 == pytest.approx([(10 * 10 + 12 * 12 + 14 * 14) / 36])


def test_a_single_observation_is_untouched_and_negative_intensities_are_not_clamped():
    data = merge_reflections(
        np.array([[1, 2, 3], [2, 0, 1]]), np.array([-4.0, 7.0]), np.array([2.0, 3.0]), _TWO_FOLD
    )
    merged = dict(zip(map(tuple, data.hkl), data.fo2, strict=True))
    assert merged == {(1, 2, 3): -4.0, (2, 0, 1): 7.0}
    assert sorted(data.sigma) == [2.0, 3.0]
    assert data.r_int is None


def test_a_single_observation_keeps_its_values_to_the_last_bit():
    data = merge_reflections(np.array([[1, 2, 3]]), np.array([0.88]), np.array([0.44]), _TWO_FOLD)
    assert (data.fo2[0], data.sigma[0]) == (0.88, 0.44)


def test_r_int_and_r_sigma_are_those_of_shelxl_s_definitions():
    hkl = np.array([[1, 2, 3], [-1, 2, -3], [2, 0, 1]])
    data = merge_reflections(hkl, np.array([10.0, 20.0, 5.0]), np.array([1.0, 1.0, 2.0]), _TWO_FOLD)
    mean = 50 / 3
    assert data.r_int == pytest.approx((abs(10 - mean) + abs(20 - mean)) / 30)
    assert data.r_sigma == pytest.approx((5.0 + 2.0) / (mean + 5.0))
    assert data.select(np.array([True, False])).r_int == data.r_int


def test_omit_keeps_the_friedel_mate_of_a_non_centrosymmetric_group(structure):
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    structure = parse_shelx(INS.replace("HKLF 4", "OMIT 1 2 3\nHKLF 4"))
    hkl = np.array([[1, 2, 3], [-1, 2, -3], [-1, -2, -3], [0, 2, 0]])
    kept = RefinementProblem.of(structure).select(Reflections(hkl, np.ones(4), np.ones(4)))
    assert kept.hkl.tolist() == [[-1, -2, -3], [0, 2, 0]]


def test_omit_drops_the_friedel_mate_under_merg_3(structure):
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    structure = parse_shelx(INS.replace("HKLF 4", "MERG 3\nOMIT 1 2 3\nHKLF 4"))
    hkl = np.array([[1, 2, 3], [-1, -2, -3], [0, 2, 0]])
    kept = RefinementProblem.of(structure).select(Reflections(hkl, np.ones(3), np.ones(3)))
    assert kept.hkl.tolist() == [[0, 2, 0]]


def test_omit_names_a_reflection_by_the_index_shelxl_lists_it_under(structure):
    """SHELXL on ``cod_2022142`` (P2_12_12_1): the cards ``1 1 1``, ``1 9 0``, ``2 3 0``,
    ``0 2 1`` and ``0 3 18`` removed the reflections below; ``-1 -1 -1`` and ``-2 -2 -6``, which
    are equivalent to listed reflections, removed nothing."""
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    hkl = np.array(
        [
            [1, 1, 1],
            [1, -1, -1],
            [-1, 1, 1],
            [1, 1, -1],
            [-1, 9, 0],
            [1, 9, 0],
            [2, 3, 0],
            [2, -3, 0],
            [0, -2, 1],
            [0, 3, -18],
            [0, -3, -18],
            [2, -2, 6],
        ]
    )
    cards = "\n".join(
        f"OMIT {c}" for c in ("-1 -1 -1", "-2 -2 -6", "1 1 1", "1 9 0", "2 3 0", "0 2 1", "0 3 18")
    )
    structure = parse_shelx(INS.replace("HKLF 4", cards + "\nHKLF 4"))
    data = Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl)))
    kept = RefinementProblem.of(structure).select(data)
    assert kept.hkl.tolist() == [[-1, 1, 1], [1, 1, -1], [2, -2, 6]]


def test_shel_takes_its_two_limits_in_either_order(structure):
    from formfactory.refine.engine.refinement.problem import RefinementProblem

    def kept(card):
        text = INS.replace("HKLF 4", f"{card}\nHKLF 4")
        return RefinementProblem.of(parse_shelx(text)).select(unit(_hkl())).hkl.tolist()

    assert len(kept("SHEL 3.0 1.2")) > 0
    assert kept("SHEL 1.2 3.0") == kept("SHEL 3.0 1.2")


def test_reflections_and_symmetry_operations_do_not_change():
    hkl, fo2 = np.array([[1, 0, 0], [0, 1, 0]]), np.array([4.0, 9.0])
    data = Reflections(hkl, fo2, np.ones(2))
    fo2[0] = 0
    assert data.fo2[0] == 4.0
    operations = SymOps.from_shelx(1, [])
    for array in (data.hkl, data.fo2, data.sigma, operations.rot, operations.trans):
        with pytest.raises(ValueError, match="read-only"):
            array[0] = 0


def test_reflections_have_one_row_of_each_array_per_reflection():
    from formfactory.core.errors import InputError

    with pytest.raises(InputError, match="^1 values of sigma for 2 reflections$"):
        Reflections(np.zeros((2, 3), int), np.ones(2), np.ones(1))
