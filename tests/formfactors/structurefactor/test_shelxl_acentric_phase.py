"""The phase of F_c and the sign of f'' against SHELXL, on the acentric L-alanine of
``tests/data/acentric`` (P2_12_12_1, Cu K-alpha).

SHELXL's ``LIST 6`` phase is that of F_c with ``f0 + f'`` (it removes ``f''`` and merges Friedel
opposites), so it fixes the sign of the exponent; its ``LIST 4`` F_c^2 keeps ``f''`` and lists h
and -h apart, so the Bijvoet differences fix the sign of ``f''`` relative to it.
"""

import re

import numpy as np
from helpers import DATA, read_fcf, read_list6_fcf

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx

ACENTRIC = DATA.parent / "acentric"
TEXT = (ACENTRIC / "acentric.ins").read_text()


def _fc(text, hkl):
    structure = parse_shelx(text)
    data = Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl)))
    return Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure),
        device="cpu",
        solvent=None,
        precision="double",
    ).fc()


def _with_f2(scale):
    """The model with every ``f''`` of its ``DISP`` cards multiplied by ``scale``."""
    return re.sub(
        r"^(DISP \S+ \S+) (\S+)",
        lambda m: f"{m[1]} {scale * float(m[2])}",
        TEXT,
        flags=re.MULTILINE,
    )


def _strong_acentric_list6():
    hkl, _, _, fs = read_list6_fcf(ACENTRIC / "acentric.fcf")
    keep = np.all(hkl != 0, axis=1) & (np.abs(fs) > 0.1 * np.abs(fs).max())
    return hkl[keep], fs[keep]


def test_the_phase_matches_shelxl_list6_to_0_2_degrees_without_conjugation():
    hkl, fs = _strong_acentric_list6()
    fc = _fc(_with_f2(0.0), hkl)
    dphi = np.degrees(np.abs(np.angle(fc / fs)))
    assert len(hkl) == 112
    assert dphi.max() < 0.2  # achieved 0.05; SHELXL prints the phase to 0.1 degree
    assert np.all(np.abs(np.abs(fc) / np.abs(fs) - 1) < 1e-3)


def test_the_conjugate_phase_misses_shelxl_list6_by_far_more_than_the_tolerance():
    hkl, fs = _strong_acentric_list6()
    dphi = np.degrees(np.abs(np.angle(np.conj(_fc(_with_f2(0.0), hkl)) / fs)))
    assert dphi.max() > 90
    assert np.median(dphi) > 20


def _bijvoet(f2, hkl):
    """``F^2(h) - F^2(-h)`` over the acentric pairs, ``h`` the member with ``hkl > 0``.

    In point group 222 the Friedel opposite of ``(h, k, l)`` is the equivalent with the same
    ``|h|, |k|, |l|`` and the opposite sign of the product ``hkl``.
    """
    sign = np.sign(hkl.prod(axis=1))
    key = {(tuple(np.abs(h)), s): i for i, (h, s) in enumerate(zip(hkl, sign, strict=True))}
    pairs = np.array(
        [
            (i, key[tuple(np.abs(h)), -1])
            for i, (h, s) in enumerate(zip(hkl, sign, strict=True))
            if s > 0 and (tuple(np.abs(h)), -1) in key
        ]
    )
    return f2[pairs[:, 0]] - f2[pairs[:, 1]]


def test_f_squared_and_bijvoet_differences_match_shelxl_list4_to_0_02():
    hkl, (fc2, _, _) = read_fcf(ACENTRIC / "acentric_list4.fcf", "_refln_observed_status")
    f2 = np.abs(_fc(TEXT, hkl)) ** 2
    np.testing.assert_allclose(f2, fc2, atol=0.02)  # achieved 0.009; printed to 0.01
    shelxl, ours = _bijvoet(fc2, hkl), _bijvoet(f2, hkl)
    assert len(shelxl) == 155
    assert np.abs(shelxl).max() > 3
    np.testing.assert_allclose(ours, shelxl, atol=0.02)


def test_reversing_the_sign_of_f2_reverses_the_bijvoet_differences():
    hkl, (fc2, _, _) = read_fcf(ACENTRIC / "acentric_list4.fcf", "_refln_observed_status")
    shelxl = _bijvoet(fc2, hkl)
    flipped = _bijvoet(np.abs(_fc(_with_f2(-1.0), hkl)) ** 2, hkl)
    np.testing.assert_allclose(flipped, -shelxl, atol=0.02)
    assert np.abs(flipped - shelxl).max() > 6
