"""Fourier maps of the refinement kernel on the cell grid."""

import re

import numpy as np
import pytest
import torch
from _alanine import INS, unit, with_atom
from _alanine import hkl as _hkl
from helpers import DATA, read_list6_fcf

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.outputs.maps import map_coefficients
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.synthesis import MAP_KINDS
from formfactory.structure.reflections import Reflections, merge_reflections
from formfactory.structure.shelx import parse_shelx, read_hkl, read_shelx


def _missing_n1_engine(structure, hkl, merged):
    """An engine whose model lacks N1, against data computed with it."""

    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = truth.fc2()
    site = truth.parameters.positions()[1].detach().numpy().copy()
    structure = with_atom(structure, 1, occupancy_code=10.0)
    data = Reflections(hkl, fo2, np.ones(len(hkl)))
    if merged:
        data = merge_reflections(
            hkl, fo2, np.ones(len(hkl)), RefinementProblem.of(structure).merge_group
        )
    return Engine(
        RefinementProblem.of(structure), data, iam_form_factors(structure), device="cpu"
    ), site


def test_fourier_map_on_the_cell_grid_matches_direct_summation(tmp_path):
    """The FFT map over the unit cell equals the direct sum at the grid points, for every kind."""
    path = tmp_path / "m.ins"
    path.write_text(INS)
    eng, _ = _missing_n1_engine(read_shelx(path), _hkl(0.8), merged=True)
    rng = np.random.default_rng(3)
    coefficients = map_coefficients(eng.kernel)
    for kind in MAP_KINDS:
        grid = coefficients.map(kind, spacing=0.6)
        n = np.array(grid.shape)
        idx = rng.integers(0, n, size=(6, 3))
        k, values = coefficients.k, coefficients.values(kind)
        phase = np.exp(-2j * np.pi * (idx / n) @ k.T)
        direct = (values[None] * phase).real.sum(1) / eng.structure.cell.volume
        np.testing.assert_allclose(grid[tuple(idx.T)], direct, rtol=1e-9, atol=1e-9, err_msg=kind)
    message = "kind must be one of ('difference', 'fo', 'fc', '2fo-fc'), not 'nonsense'"
    with pytest.raises(ValueError, match=f"^{re.escape(message)}$"):
        coefficients.values("nonsense")


def test_fo_with_the_friedel_mean_has_the_extinction_of_the_model_taken_out():
    """The map's F_o^2 is F_o^2 / (k a) |F_c'|^2 / F_c^2, with ``a = k F_c*^2 / (k F_c^2)`` the
    attenuation of the ``F_c^2`` that the objective compares with F_o^2, here the Friedel mean of
    ``MERG 3``, and ``F_c'`` the map's F_c, without f''."""
    path = DATA.parent / "acentric" / "acentric.ins"
    structure = parse_shelx(path.read_text().replace("FVAR", "EXTI 1.0\nMERG 3\nFVAR", 1), path)
    data = read_hkl(path.with_suffix(".hkl"))
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    assert eng.kernel.friedel_mean and eng.parameters.has_exti
    coefficients = map_coefficients(eng.kernel)
    with torch.no_grad():
        model = eng.parameters.unpack()
        kfc2 = eng.kernel.kfc2(model, slice(None))
        fc2 = eng.kernel.fc2(model, slice(None))
    k = torch.exp(model.logk)
    dispersion = eng.kernel.fc_all(fpp=False).abs() ** 2 / fc2
    expected = torch.sqrt(
        torch.clamp(eng.kernel.fo2, min=0) / k * (k * fc2 / kfc2) * dispersion
    ).numpy()
    hkl = np.asarray(eng.kernel.data.hkl)
    index = {tuple(h): i for i, h in enumerate(coefficients.k.tolist())}
    _, first = np.unique(hkl, axis=0, return_index=True)
    got = coefficients.fo[[index[tuple(h)] for h in hkl[first].tolist()]]
    np.testing.assert_allclose(got, expected[first], rtol=1e-9)


ACENTRIC = DATA.parent / "acentric"
# Br in place of O, with f'' = 2.5: a Friedel mean far from |F_c|^2 of either hand
STRONG = (
    (ACENTRIC / "acentric.ins")
    .read_text()
    .replace("SFAC O ", "SFAC Br ")
    .replace("$O 0.0492 0.0322", "$Br -0.5 2.5")
)
# a twin of the acentric alanine, a and c swapped (5.93 and 5.79 Å)
TWINNED = STRONG.replace("FVAR", "TWIN 0 0 1 0 -1 0 1 0 0\nBASF 0.3\nFVAR", 1)


def _merged_engine(text, merg, fo2=None, sign=1):
    """An engine of ``text`` with ``MERG merg`` on the acentric reflections merged accordingly,
    their indices times ``sign``, with ``fo2`` in place of the measured F_o^2 if given."""
    structure = parse_shelx(text.replace("FVAR", f"MERG {merg}\nFVAR", 1))
    problem = RefinementProblem.of(structure)
    data = read_hkl(ACENTRIC / "acentric.hkl")
    merged = merge_reflections(data.hkl, data.fo2, data.sigma, problem.merge_group)
    data = Reflections(sign * merged.hkl, merged.fo2 if fo2 is None else fo2, merged.sigma)
    return Engine(problem, data, iam_form_factors(structure), device="cpu", precision="double")


@pytest.mark.parametrize("merg", [2, 3])
@pytest.mark.parametrize("text", [(ACENTRIC / "acentric.ins").read_text(), STRONG, TWINNED])
def test_a_model_on_its_own_intensities_leaves_no_residual_density_with_or_without_merg_3(
    text, merg
):
    """With ``MERG 2`` both hands of each of the 155 acentric pairs are listed, with ``MERG 3``
    their Friedel mean."""
    eng = _merged_engine(text, merg, _merged_engine(text, merg).fc2())
    assert eng.kernel.friedel_mean == (merg == 3) and eng.parameters.has_twin == (text is TWINNED)
    assert len(eng.kernel.data.hkl) == {2: 436, 3: 281}[merg]
    coefficients = map_coefficients(eng.kernel)
    assert np.abs(coefficients.values("difference")).max() < 1e-10
    assert np.abs(coefficients.map("difference", spacing=0.5)).max() < 1e-10


def test_merg_3_maps_do_not_depend_on_the_hand_that_represents_a_friedel_pair():
    maps = []
    for sign in (1, -1):
        coefficients = map_coefficients(_merged_engine(STRONG, 3, sign=sign).kernel)
        assert np.abs(coefficients.values("difference")).max() > 1
        order = np.lexsort(coefficients.k.T)
        maps.append((coefficients.k[order], coefficients.fo[order], coefficients.fc[order]))
        maps[-1] += tuple(coefficients.map(kind, spacing=0.5) for kind in ("difference", "fo"))
    for one, other in zip(*maps, strict=True):
        np.testing.assert_allclose(one, other, rtol=1e-9, atol=1e-9)


@pytest.mark.parametrize("merg", [2, 3])
def test_the_map_f_c_has_the_amplitude_and_phase_of_shelxl_list6(merg):
    """SHELXL's ``LIST 6`` F_c is that of ``f0 + f'``, the f'' of ``DISP`` removed."""
    text = (ACENTRIC / "acentric.ins").read_text()
    coefficients = map_coefficients(_merged_engine(text, merg).kernel)
    hkl, _, _, fs = read_list6_fcf(ACENTRIC / "acentric.fcf")
    keep = np.abs(fs) > 0.1 * np.abs(fs).max()
    index = {tuple(h): i for i, h in enumerate(coefficients.k.tolist())}
    fc = coefficients.fc[[index[tuple(h)] for h in hkl[keep].tolist()]]
    assert np.degrees(np.abs(np.angle(fc / fs[keep]))).max() < 0.2
    assert np.all(np.abs(np.abs(fc) / np.abs(fs[keep]) - 1) < 1e-3)
