"""Physics and bookkeeping checks of the Bloch-wave (dynamical) module."""

from __future__ import annotations

import math
import re
from dataclasses import replace

import numpy as np
import pytest
import scipy.constants as sc
import torch
from _dynamical_fixtures import (
    PETS_FILE,
    TOY_SETTINGS,
    WAVELENGTH,
    toy_data,
    toy_model,
    toy_structure,
)
from helpers import block, electron_sfac_cards

from formfactory.core.device import Comm
from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.dynamical.bloch import (
    ELECTRON_REST_ENERGY,
    bloch_amplitudes,
    excitation_errors,
    jana_variance,
    observed_amplitudes,
    r_factors,
    relativistic_gamma,
    voltage_from_wavelength,
)
from formfactory.refine.dynamical.data import (
    EDData,
    Frame,
    fit_rotation_axis,
    merge_ed_data,
    read_pets_dyn,
)
from formfactory.refine.dynamical.jana_io import (
    JanaZone,
    apply_jana_geometry,
    read_m42_blocks,
    read_m42_zones,
    read_m50_cell,
    read_m90_intensities,
    remap_m90_intensities,
)
from formfactory.refine.dynamical.model import DynamicalModel, with_coordinates
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.dynamical.workflow import _FoldRunner, fold_of, set_form_factors
from formfactory.refine.options import D, resolve
from formfactory.structure.cell import Cell
from formfactory.structure.structure import Atom, Structure, occupancies
from formfactory.structure.symmetry import SymOps
from formfactory.tables.tsc import write_tsc

K = 1.0 / WAVELENGTH


def test_cell_matrices_are_reciprocal_and_have_the_cell_volume():
    cell = np.array([5.0, 7.0, 9.0, 80.0, 95.0, 110.0])
    lattice = Cell.from_parameters(*cell)
    a, b = lattice.matrix.T, lattice.inverse
    assert np.allclose(a.T @ b, np.eye(3), atol=1e-12)
    ar, br, gr = np.radians(cell[3:])
    volume = np.prod(cell[:3]) * math.sqrt(
        1
        - math.cos(ar) ** 2
        - math.cos(br) ** 2
        - math.cos(gr) ** 2
        + 2 * math.cos(ar) * math.cos(br) * math.cos(gr)
    )
    assert np.isclose(abs(np.linalg.det(a)), volume)


def test_excitation_error_is_the_ewald_residual_of_the_incident_wave_antiparallel_to_n():
    rng = np.random.default_rng(0)
    g = rng.normal(scale=0.5, size=(6, 3))
    n = rng.normal(size=(6, 3))
    n /= np.linalg.norm(n, axis=1)[:, None]
    k = -K * n
    residual = np.linalg.norm(k + g, axis=1) ** 2 - K**2
    assert np.allclose(excitation_errors(g, n, WAVELENGTH), -residual / (2 * K))


def test_excitation_error_vanishes_on_the_ewald_sphere():
    """``S_g = 0`` exactly when ``g`` sits on the flat-Ewald surface ``g.n = |g|^2/2K``."""
    b = Cell.from_parameters(10.0, 10.0, 10.0, 90.0, 90.0, 90.0).inverse
    g = np.array([[2, 3, 0]]) @ b.T
    length = np.linalg.norm(g[0])
    # any n whose component along g is |g|/2K
    along = length / (2 * K)
    n = g[0] / length * along
    n = n + np.cross(g[0], [0, 0, 1.0]) / np.linalg.norm(np.cross(g[0], [0, 0, 1.0])) * math.sqrt(
        1 - along**2
    )
    assert np.isclose(excitation_errors(g, n, WAVELENGTH)[0], 0.0, atol=1e-12)


def test_fit_rotation_axis_recovers_a_known_axis():
    axis = np.array([0.3, -0.4, 0.866])
    axis /= np.linalg.norm(axis)
    start = np.cross(axis, [1.0, 0.0, 0.0])
    start /= np.linalg.norm(start)
    alpha = np.linspace(-20, 20, 15)
    c, s = np.cos(np.radians(alpha))[:, None], np.sin(np.radians(alpha))[:, None]
    directions = c * start + s * np.cross(axis, start) + (1 - c) * (axis @ start) * axis
    assert np.allclose(fit_rotation_axis(directions, alpha), axis, atol=1e-10)


@pytest.mark.parametrize("sense", [1.0, -1.0])
def test_two_frames_fit_the_axis_normal_to_both_beams(sense):
    alpha = np.array([-1.0, 1.0])
    c, s = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    # beam z rotated about y by alpha
    directions = np.stack([s, np.zeros(2), c], axis=1)
    axis = fit_rotation_axis(directions, sense * alpha)
    assert np.allclose(axis, [0.0, sense, 0.0], atol=1e-12)


@pytest.mark.parametrize("n", [1, 3])
def test_frames_of_one_beam_direction_are_refused(n):
    with pytest.raises(InputError, match="fix no rotation axis"):
        fit_rotation_axis(np.tile([0.0, 0.0, 1.0], (n, 1)), np.arange(n, dtype=float))


def test_voltage_from_wavelength():
    voltage = voltage_from_wavelength(0.02508)
    assert voltage == pytest.approx(199.991, abs=1e-3)  # CODATA
    # lambda = hc / (m0 c^2 sqrt(gamma^2 - 1))
    momentum = ELECTRON_REST_ENERGY * math.sqrt(relativistic_gamma(voltage) ** 2 - 1)
    assert sc.h * sc.c / sc.e * 1e7 / momentum == pytest.approx(0.02508, rel=1e-12)
    assert relativistic_gamma(200.0) == pytest.approx(1.3914, abs=1e-3)


def _two_beam(u: complex, sg: float) -> torch.Tensor:
    return torch.tensor([[0.0 + 0j, u / (2 * K)], [u / (2 * K), sg + 0j]], dtype=torch.complex128)


def test_two_beam_pendellosung_at_the_bragg_condition():
    """``I_g = sin^2(pi t U_g / K)`` exactly, for every thickness."""
    u = 0.02
    for t in (50.0, 500.0, 1234.5, 5000.0):
        psi = bloch_amplitudes(_two_beam(u, 0.0), torch.tensor(t, dtype=torch.float64))
        arg = math.pi * t * u / K
        assert float(psi[1].abs() ** 2) == pytest.approx(math.sin(arg) ** 2, abs=1e-12)
        assert float(psi[0].abs() ** 2) == pytest.approx(math.cos(arg) ** 2, abs=1e-12)


def test_two_beam_off_bragg_matches_the_analytic_rocking_curve():
    """``I_g = (U/2K)^2 / w^2 sin^2(2 pi w t)`` with ``w = sqrt(S^2/4 + (U/2K)^2)``."""
    u, t = 0.02, 800.0
    for sg in (0.0005, 0.002, -0.004):
        v = u / (2 * K)
        w = math.sqrt(sg**2 / 4 + v**2)
        expected = v**2 / w**2 * math.sin(2 * math.pi * w * t) ** 2
        psi = bloch_amplitudes(_two_beam(u, sg), torch.tensor(t, dtype=torch.float64))
        assert float(psi[1].abs() ** 2) == pytest.approx(expected, rel=1e-10)


def test_thin_crystal_limit_is_kinematical():
    """``I_g -> (pi t U_g / K)^2 sinc^2(pi t S_g)``: the kinematical, |F|^2-proportional limit."""
    rng = np.random.default_rng(0)
    n = 12
    sg = np.concatenate([[0.0], rng.uniform(-0.004, 0.004, n - 1)])
    u = rng.normal(scale=0.01, size=(n, n)) + 1j * 0.0
    u = (u + u.T) / 2  # real symmetric -> Hermitian, as a centrosymmetric potential would be
    matrix = torch.tensor(u / (2 * K), dtype=torch.complex128)
    matrix[np.arange(n), np.arange(n)] = torch.tensor(sg, dtype=torch.complex128)
    t = 2.0  # Å: far thinner than any extinction distance here
    psi = bloch_amplitudes(matrix, torch.tensor(t, dtype=torch.float64))
    x = math.pi * t * sg[1:]
    expected = (math.pi * t * u[1:, 0] / K) ** 2 * (np.sin(x) / np.where(x == 0, 1, x)) ** 2
    assert np.allclose((psi[1:].abs() ** 2).numpy(), expected.real, rtol=2e-3, atol=1e-14)


def test_bloch_conserves_flux_without_absorption():
    rng = np.random.default_rng(1)
    n = 20
    u = rng.normal(scale=0.02, size=(n, n))
    u = (u + u.T) / 2
    matrix = torch.tensor(u / (2 * K) + 0j, dtype=torch.complex128)
    matrix[np.arange(n), np.arange(n)] = torch.tensor(
        rng.uniform(-0.01, 0.01, n) + 0j, dtype=torch.complex128
    )
    psi = bloch_amplitudes(matrix, torch.tensor(3000.0, dtype=torch.float64))
    assert float((psi.abs() ** 2).sum()) == pytest.approx(1.0, abs=1e-10)


def test_absorption_removes_flux():
    n = 8
    rng = np.random.default_rng(2)
    u = rng.normal(scale=0.02, size=(n, n))
    u = (u + u.T) / 2
    base = u / (2 * K) * (1 + 0.05j)
    matrix = torch.tensor(base, dtype=torch.complex128)
    matrix[np.arange(n), np.arange(n)] = torch.tensor(
        rng.uniform(-0.01, 0.01, n) + 0j, dtype=torch.complex128
    )
    psi = bloch_amplitudes(matrix, torch.tensor(2000.0, dtype=torch.float64), hermitian=False)
    assert float((psi.abs() ** 2).sum()) < 1.0


def test_absorption_in_the_mean_potential_damps_every_beam_alike():
    """An imaginary ``delta`` added to ``U_0`` shifts every diagonal element of the structure
    matrix, so each intensity is multiplied by ``exp(-2 pi delta t / K)``."""
    model = toy_model(300.0, steps=2.0, g_max=0.25, absorption=0.05)
    with torch.no_grad():
        reference = model.intensities(checkpoint=False)
    potential, zero = model.potential_grid, int(model._flat_index(np.zeros(3, dtype=int)))
    delta = 5e-3

    def damped() -> torch.Tensor:
        u = potential().clone()
        u[zero] += 1j * delta
        return u

    model.potential_grid = damped
    with torch.no_grad():
        shifted = model.intensities(checkpoint=False)
    assert torch.allclose(
        shifted, reference * math.exp(-2 * math.pi * delta * 300.0 * WAVELENGTH), rtol=1e-8
    )


def test_bloch_matches_matrix_exponential():
    """``eigh`` and the general matrix exponential agree for a Hermitian structure matrix."""
    rng = np.random.default_rng(3)
    n = 15
    u = rng.normal(scale=0.02, size=(n, n))
    u = (u + u.T) / 2
    matrix = torch.tensor(u / (2 * K) + 0j, dtype=torch.complex128)
    matrix[np.arange(n), np.arange(n)] = torch.tensor(
        rng.uniform(-0.01, 0.01, n) + 0j, dtype=torch.complex128
    )
    t = torch.tensor(1500.0, dtype=torch.float64)
    assert torch.allclose(
        bloch_amplitudes(matrix, t), bloch_amplitudes(matrix, t, hermitian=False), atol=1e-9
    )


def test_an_eigh_failure_takes_the_matrix_exponential_with_a_warning(monkeypatch):
    rng = np.random.default_rng(3)
    u = rng.normal(scale=0.02, size=(6, 6))
    matrix = torch.tensor((u + u.T) / (4 * K) + 0j, dtype=torch.complex128)
    t = torch.tensor(1500.0, dtype=torch.float64)
    expected = bloch_amplitudes(matrix, t, hermitian=False)

    def fail(_):
        raise torch.linalg.LinAlgError("cusolver")

    monkeypatch.setattr(torch.linalg, "eigh", fail)
    with pytest.warns(RuntimeWarning, match="matrix exponential"):
        assert torch.equal(bloch_amplitudes(matrix, t), expected)


def test_a_wrong_eigendecomposition_takes_the_matrix_exponential_with_a_warning(monkeypatch):
    rng = np.random.default_rng(3)
    u = rng.normal(scale=0.02, size=(4, 6, 6))
    matrix = torch.tensor((u + u.transpose(0, 2, 1)) / (4 * K) + 0j, dtype=torch.complex128)
    t = torch.tensor(1500.0, dtype=torch.float64)
    expected = bloch_amplitudes(matrix, t, hermitian=False)
    eigh = torch.linalg.eigh

    def defective(a):
        """Wrong eigenvectors for the second half of the batch."""
        values, vectors = eigh(a)
        return values, torch.cat([vectors[:2], vectors[2:].flip(-1)])

    monkeypatch.setattr(torch.linalg, "eigh", defective)
    with pytest.warns(RuntimeWarning, match="wrong eigendecomposition"):
        torch.testing.assert_close(bloch_amplitudes(matrix, t), expected, rtol=0, atol=1e-9)


@pytest.mark.parametrize("seed", range(4))
def test_single_precision_gradient_of_degenerate_beams_matches_double(seed):
    """Two equal eigenvalues: the single-precision gradient agrees with the double-precision
    matrix exponential as closely as for well separated ones."""
    rng = np.random.default_rng(seed)
    n = 24
    basis, _ = np.linalg.qr(rng.normal(size=(n, n)) + 1j * rng.normal(size=(n, n)))
    values = rng.uniform(-0.01, 0.01, n)
    values[1] = values[0]
    hermitian = (basis * values) @ basis.conj().T

    def gradient(dtype: torch.dtype, solver_hermitian: bool) -> torch.Tensor:
        leaf = torch.tensor(hermitian, dtype=dtype, requires_grad=True)
        psi = bloch_amplitudes(
            (leaf + leaf.mH) / 2,
            torch.tensor(500.0, dtype=leaf.real.dtype),
            hermitian=solver_hermitian,
        )
        weight = torch.linspace(0.2, 1.3, n, dtype=leaf.real.dtype)
        (psi.abs() ** 2 * weight).sum().backward()
        return leaf.grad.to(torch.complex128)

    reference = gradient(torch.complex128, False)
    error = (gradient(torch.complex64, True) - reference).abs().max() / reference.abs().max()
    assert error < 1e-4


def test_r_factors_match_their_definitions():
    i_obs = np.array([100.0, 25.0, 1.0])
    sigma = np.array([2.0, 1.0, 1.0])
    i_calc = np.array([121.0, 16.0, 4.0])
    out = r_factors(i_obs, sigma, i_calc, instability=0.0)
    assert out["n_obs"] == 2  # the third has I < 3 sigma
    assert out["Rall"] == pytest.approx((1 + 1 + 1) / (10 + 5 + 1))
    assert out["Robs"] == pytest.approx(2 / 15)
    f_obs, f_calc = np.sqrt(i_obs), np.sqrt(i_calc)
    root = 1.0 / (sigma / (2 * f_obs))
    assert out["wRall"] == pytest.approx(
        math.sqrt((root**2 * (f_obs - f_calc) ** 2).sum() / (root**2 * f_obs**2).sum())
    )
    assert out["wRIall"] == pytest.approx(
        math.sqrt(((root * abs(i_obs - i_calc)) ** 2).sum() / ((root * i_obs) ** 2).sum())
    )


def test_observed_amplitudes_of_negative_weak_and_strong_reflections():
    intensity = torch.tensor([-4.0, 0.5, 25.0], dtype=torch.float64)
    sigma = torch.tensor([100.0, 100.0, 4.0], dtype=torch.float64)
    f_obs, sig_f = observed_amplitudes(intensity, sigma)
    assert f_obs.tolist() == [0.0, 0.0, 5.0]
    assert sig_f.tolist() == pytest.approx([5 * 10.0, 5 * 10.0, 4.0 / (2 * 5.0)])


def test_weight_is_continuous_where_weak_reflections_start():
    sigma = torch.full((2,), 100.0, dtype=torch.float64)
    intensity = torch.tensor([1.0 - 1e-9, 1.0 + 1e-9], dtype=torch.float64)  # 0.01 sigma
    _, variance = jana_variance(intensity, sigma, 0.0)
    assert variance[0] == pytest.approx(float(variance[1]), rel=1e-6)


# h k l, I_obs, sigma(I_obs), F_obs, sigma(F_obs) of glycine_dyn.m83, the Jana2020 dynamical
# refinement of glycine deposited with Klar et al., Nat. Chem. 15, 848 (2023),
# doi:10.5281/zenodo.7185657
JANA_GLYCINE_ROWS = [
    (-5, 9, 3, -69.1, 61.0, 0.00, 39.05),
    (4, -8, -3, -45.4, 66.8, 0.00, 40.87),
    (-5, 8, 7, -25.8, 38.7, 0.00, 31.10),
    (-7, 3, 6, -24.9, 40.2, 0.00, 31.70),
    (-6, 8, 7, -15.9, 36.0, 0.00, 30.00),
    (-5, 11, 7, -13.3, 43.7, 0.00, 33.05),
    (-3, 6, 7, -9.3, 43.6, 0.00, 33.02),
    (-6, 7, 1, 2.5, 63.0, 1.58, 19.92),
    (-4, 2, 8, 2.8, 44.2, 1.67, 13.21),
    (-4, -3, 9, 2.9, 24.6, 1.70, 7.22),
    (-4, 11, 7, 13.4, 43.3, 3.66, 5.91),
    (-6, -1, 0, 128.7, 73.9, 11.34, 3.26),
]


def test_observed_amplitudes_reproduce_jana():
    rows = np.array(JANA_GLYCINE_ROWS)
    f_obs, sig_f = observed_amplitudes(torch.from_numpy(rows[:, 3]), torch.from_numpy(rows[:, 4]))
    assert np.allclose(f_obs.numpy(), rows[:, 5], atol=0.006)
    assert np.allclose(sig_f.numpy(), rows[:, 6], atol=0.006)


def test_read_pets_dyn(tmp_path):
    path = tmp_path / "x_dyn.cif_pets"
    path.write_text(PETS_FILE)
    data = read_pets_dyn(path)
    assert data.n_frames == 2
    assert data.wavelength == 0.0251
    assert np.allclose(np.r_[data.cell.lengths, data.cell.angles], [10, 11, 12, 90, 90, 90])
    assert np.array_equal(data.hkl, [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    assert np.array_equal(data.frame_index, [0, 0, 1])
    assert np.allclose(data.beam_directions()[0], [0, 0, 1])


@pytest.mark.parametrize("geometry", ["continuous rotation", "precession"])
def test_read_pets_dyn_refuses_data_other_than_continuous_rotation(tmp_path, geometry):
    path = tmp_path / "x_dyn.cif_pets"
    details = f"_diffrn_measurement_details\n;\ndata collection geometry: {geometry}\n;\n"
    path.write_text(PETS_FILE.replace("\nloop_", f"\n{details}\nloop_", 1))
    if geometry == "continuous rotation":
        assert read_pets_dyn(path).n_frames == 2
    else:
        with pytest.raises(InputError, match="data collection geometry is precession"):
            read_pets_dyn(path)


def test_read_pets_dyn_reads_the_loop_columns_by_their_tags(tmp_path):
    zone_tags = ["id", "u", "v", "w", "precession_angle", "alpha", "beta", "omega", "scale"]
    refl_tags = [
        "index_h",
        "index_k",
        "index_l",
        "intensity_meas",
        "intensity_sigma",
        "zone_axis_id",
    ]
    zone = [
        r.split()
        for r in ("1 0.0 0.0 1.0 1.0 -1.0 0.0 0.0 1.0", "2 0.03 0.01 1.0 1.2 1.0 0.5 0.0 0.9")
    ]
    refl = [r.split() for r in ("1 0 0 100.0 5.0 1", "0 1 0 80.0 4.0 1", "1 1 0 50.0 4.0 2")]
    head = PETS_FILE[: PETS_FILE.index("loop_")]

    def write(name, order_zone, order_refl):
        text = head + "loop_\n" + "".join(f"_diffrn_zone_axis_{zone_tags[i]}\n" for i in order_zone)
        text += "".join(" ".join(row[i] for i in order_zone) + "\n" for row in zone)
        text += "\nloop_\n" + "".join(f"_refln_{refl_tags[i]}\n" for i in order_refl)
        text += "".join(" ".join(row[i] for i in order_refl) + "\n" for row in refl)
        (tmp_path / name).write_text(text)
        return read_pets_dyn(tmp_path / name)

    written = write("written.cif_pets", range(9), range(6))
    reordered = write("reordered.cif_pets", [8, 3, 0, 6, 1, 5, 7, 4, 2], [5, 4, 2, 0, 3, 1])
    for a, b in zip(written.frames, reordered.frames, strict=True):
        assert [np.asarray(v).tolist() for v in vars(a).values()] == [
            np.asarray(v).tolist() for v in vars(b).values()
        ]
    assert written.frames[1].zone_axis.tolist() == [0.03, 0.01, 1.0]
    assert (written.frames[1].precession, written.frames[1].alpha) == (1.2, 1.0)
    for name in ("hkl", "intensity", "sigma", "frame_index"):
        np.testing.assert_array_equal(getattr(written, name), getattr(reordered, name))
    np.testing.assert_array_equal(written.hkl, [[1, 0, 0], [0, 1, 0], [1, 1, 0]])
    np.testing.assert_array_equal(written.sigma, [5.0, 4.0, 4.0])
    np.testing.assert_array_equal(written.frame_index, [0, 0, 1])


def test_model_thin_limit_is_proportional_to_the_electron_structure_factor():
    """At 1 Å the Bloch intensities must follow ``|U_g|^2 sinc^2(pi t S_g)``."""
    model = toy_model(1.0)
    with torch.no_grad():
        calculated = model.intensities(checkpoint=False).numpy()
    factors = model.electron_structure_factors(model.data.hkl[model.used_index]).detach().numpy()
    u = model.gamma * factors / (math.pi * model.volume)
    ratio = calculated / (math.pi * 1.0 / K * np.abs(u)) ** 2
    # every reflection here is within a few 1e-4 of the Ewald sphere, so sinc^2 ~ 1
    assert np.allclose(ratio, ratio[0], rtol=5e-3)


def test_a_model_in_another_cell_is_evaluated_in_the_cell_of_the_data():
    """The model's fractional coordinates are placed in the data's cell, for the structure factors
    as for the positions."""
    data = toy_data()
    model = toy_model(
        300.0,
        structure=replace(
            toy_structure(), cell=Cell.from_parameters(10.3, 10.8, 12.2, 90.0, 93.0, 90.0)
        ),
    )
    reference = toy_model(300.0, structure=replace(toy_structure(), cell=data.cell))
    hkl = np.array([[1, 0, 0], [2, 1, -1], [3, -2, 4]])
    with torch.no_grad():
        np.testing.assert_allclose(
            model.electron_structure_factors(hkl).numpy(),
            reference.electron_structure_factors(hkl).numpy(),
            rtol=1e-12,
        )
        np.testing.assert_allclose(
            model.intensities(checkpoint=False).numpy(),
            reference.intensities(checkpoint=False).numpy(),
            rtol=1e-10,
        )


def test_frame_scales_are_the_least_squares_optimum():
    model = toy_model(300.0)
    with torch.no_grad():
        calculated = model.intensities(checkpoint=False)
        weight = model.weights()
        scale = model.frame_scales(calculated, weight)

        def target(factors):
            f_obs = torch.sqrt(model.obs)
            f_calc = torch.sqrt(factors[model.frame_of_used] * calculated)
            return float((weight * (f_obs - f_calc) ** 2).sum())

        best = target(scale)
        for delta in (0.9, 1.1):
            assert target(scale * delta) > best


def test_a_tighter_rsg_criterion_selects_fewer_of_the_same_reflections():
    tight, loose = (toy_model(300.0, steps=2.0, rsg_max=rsg_max).used for rsg_max in (0.5, 10.0))
    assert 0 < tight.sum() < loose.sum()
    assert not (tight & ~loose).any()


class _DirectionalTable:
    """A fake aspherical (``TabulatedFormFactorProvider``) table whose form factors depend on
    the *direction* of h, not only on ``|h|``."""

    def __init__(self, n_atoms: int) -> None:
        self.n_atoms = n_atoms

    def by_hkl(self, h: np.ndarray) -> np.ndarray:
        """Form factors of every atom for the given indices, shape ``(n, n_atoms)``."""
        h = np.asarray(h, dtype=float)
        value = 1.0 + 0.1 * h[:, 0] + 0.05j * h[:, 1]
        return np.repeat(value[:, None], self.n_atoms, axis=1)


def test_aspherical_factors_follow_the_symmetry_images():
    """``f`` of a symmetry image of atom A is ``f_A(R^T h)``, not ``f_A(h)``."""
    # P2_1 about b, so that the rotation actually mixes indices
    rotation = np.diag([-1.0, 1.0, -1.0])
    structure = replace(
        toy_structure(),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3)), (rotation, np.array([0, 0.5, 0]))]),
    )
    model = toy_model(300.0, structure=structure)
    model.scattering = _DirectionalTable(n_atoms=len(model.structure.atoms))

    hkl = np.array([[1, 2, 3], [2, -1, 1], [0, 1, 2]])
    got = model.electron_structure_factors(hkl).detach().numpy()

    expected = np.zeros(len(hkl), dtype=complex)
    for rot, translation in model.structure.operations:
        h_op = hkl @ rot
        f = 1.0 + 0.1 * h_op[:, 0] + 0.05j * h_op[:, 1]
        for atom, occupancy in zip(
            model.structure.atoms, occupancies(model.structure, {}), strict=True
        ):
            g2 = np.linalg.norm(hkl @ model.B.T, axis=1) ** 2
            dw = np.exp(-2 * math.pi**2 * atom.uiso * g2)
            phase = 2 * math.pi * (h_op @ atom.frac + hkl @ translation)
            expected += occupancy * f * dw * np.exp(1j * phase)
    assert np.allclose(got, expected, rtol=1e-10)


def test_special_positions_are_not_counted_twice():
    """An atom fixed by part of the group must not be summed once per stabiliser element."""
    # a mirror in x, with one atom sitting on it and one off it
    structure = replace(
        toy_structure(),
        operations=SymOps.from_pairs(
            [(np.eye(3), np.zeros(3)), (np.diag([-1.0, 1, 1]), np.zeros(3))]
        ),
    )
    on_the_mirror = structure.frac.copy()
    on_the_mirror[0] = [0.0, 0.2, 0.3]
    structure = with_coordinates(structure, on_the_mirror)
    model = toy_model(300.0, structure=structure)
    assert model._params.occupancy_divisor.tolist() == [2.0, 1.0]

    # the same crystal in P1, with the images listed explicitly
    c1, o1 = structure.atoms
    image = Atom("O2", "O", np.array([0.4, 0.4, 0.8]), uiso=o1.uiso)
    p1 = replace(toy_structure(), atoms=(c1, o1, image))
    reference = toy_model(300.0, structure=p1)

    hkl = np.array([[1, 2, 3], [0, 1, 2]])
    got = model.electron_structure_factors(hkl).detach().numpy()
    expected = reference.electron_structure_factors(hkl).detach().numpy()
    assert np.allclose(got, expected, rtol=1e-10)


def test_resolution_cut_off_can_differ_between_crystals():
    """Jana cuts each crystal of a multi-crystal deposit at its own resolution."""
    data = toy_data()
    data.crystal = np.array([0, 1])
    data.frozen_axis = np.tile(data.frozen_axis, (2, 1))
    model = toy_model(300.0, steps=2.0, data=data, g_max_refine=(0.095, 0.6))
    g = np.linalg.norm(model.data.hkl @ model.B.T, axis=1)
    crystal = model.data.crystals[model.data.frame_index]
    assert model.used.sum() > 0
    assert np.all(g[model.used & (crystal == 0)] <= 0.095)
    assert (g[model.used & (crystal == 1)] > 0.095).any()


def _special_position_model(occupancy: float, convention: str, h_uiso: float = 0.01):
    """P-1 cell: Si at the inversion centre (stabiliser 2), O and a riding H on general sites."""
    structure = Structure(
        cell=Cell(np.diag([10.0, 11.0, 12.0])),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3)), (-np.eye(3), np.zeros(3))]),
        atoms=[
            Atom(
                "SI1", "Si", np.array([0.0, 0.0, 0.0]), uiso=0.01, occupancy_code=10.0 + occupancy
            ),
            Atom("O1", "O", np.array([0.16, 0.0, 0.0]), uiso=0.02),
            Atom("H1", "H", np.array([0.25, 0.0, 0.0]), uiso=h_uiso),
        ],
        sfac=("Si", "O", "H"),
        sfac_cards=electron_sfac_cards("SFAC Si O H\n"),
    )
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    data = EDData(
        cell=Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 90.0, 90.0),
        wavelength=WAVELENGTH,
        frames=[Frame(1, np.array([0.0, 0.0, 1.0]), 1.0, -1.0)],
        hkl=hkl,
        intensity=np.full(4, 100.0),
        sigma=np.full(4, 5.0),
        frame_index=np.zeros(4, dtype=int),
        frozen_axis=np.array([0.0, 0.0, 1.0]),
    )
    settings = DynamicalSettings(
        **{**TOY_SETTINGS, "g_max": 0.6, "steps_per_degree": 4.0, "rsg_max": 10.0, "sg_refine": 1.0}
    )
    return DynamicalModel(
        structure,
        data,
        settings=settings,
        device="cpu",
        thickness=10.0,
        occupancy_convention=convention,
    )


def test_the_command_reads_the_default_occupancy_on_a_special_position_as_shelxl_does():
    """Its model takes code 11 on the inversion centre as half an atom and 10.5 as written."""
    from formfactory.refine.dynamical.workflow import build_model

    hkl = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0]])
    half = _special_position_model(0.5, "shelx")
    expected = half.electron_structure_factors(hkl).detach().numpy()
    for occupancy in (1.0, 0.5):
        given = _special_position_model(occupancy, "shelx")
        built = build_model(given.structure, given.data, given.settings, 10.0, device="cpu")
        np.testing.assert_allclose(
            built.electron_structure_factors(hkl).detach().numpy(), expected, rtol=1e-10
        )


def test_special_position_occupancy_conventions_agree():
    """Occupancy 1 read as CIF and 1/2 read as SHELX describe the same Si on the inversion
    centre; a riding U (-1.5) is resolved to 1.5 U of the preceding atom, never used as is."""
    hkl = np.array([[1, 0, 0], [2, 0, 0], [1, 1, 0]])
    cif = _special_position_model(1.0, "cif").electron_structure_factors(hkl).detach().numpy()
    shelx = _special_position_model(0.5, "shelx").electron_structure_factors(hkl).detach().numpy()
    np.testing.assert_allclose(shelx, cif, rtol=1e-10)
    riding = _special_position_model(1.0, "cif", h_uiso=-1.5)
    assert abs(float(riding._params.u6()[2, 0].detach()) - 1.5 * 0.02) < 1e-12
    with pytest.raises(
        ValueError, match=re.escape("occupancy_convention must be 'cif' or 'shelx', not 'jana'")
    ):
        _special_position_model(1.0, "jana")


def test_tilt_thickness_model_scales_the_crystal_thickness():
    """``"tilt"`` multiplies the crystal thickness by ``C / cos(alpha) + 1 - C``: the intensities
    of a frame must equal those of the plain crystal model at the scaled thickness."""
    model = toy_model(300.0)
    frame_of = model.frame_of_used.cpu().numpy()
    with torch.no_grad():
        model.thickness.fill_(330.0)
        reference = model.intensities(checkpoint=False).numpy()
        model.thickness.fill_(300.0)
        model.settings.thickness_model = "tilt"
        alpha = float(model.frame_alpha[0])
        model.thickness_tilt[0] = 0.1 / (1.0 / math.cos(alpha) - 1.0)
        tilt = model.intensities(checkpoint=False).numpy()
        model.settings.thickness_model = "crystal"
        plain = model.intensities(checkpoint=False).numpy()
    assert np.allclose(tilt[frame_of == 0], reference[frame_of == 0])
    assert not np.allclose(plain[frame_of == 0], reference[frame_of == 0])


def test_ribbon_weights_follow_the_shape():
    """A71 Appendix A: the ribbon's interval weights sum to one, and the intensity is their
    weighted sum over the thicknesses at the interval midpoints."""
    model = toy_model(300.0, thickness_points=8, thickness_profile="ribbon", flatness=0.3)
    weights = model.solver.thickness_weights().numpy()
    assert abs(weights.sum() - 1.0) < 1e-12
    with torch.no_grad():
        by_ribbon = model.intensities(checkpoint=False).numpy()
        model.settings.thickness_profile = "flat"
        thicknesses = (np.arange(8) + 0.5) / 8 * 300.0
        manual = np.zeros_like(by_ribbon)
        for t_i, w_i in zip(thicknesses, weights, strict=True):
            model.thickness.fill_(float(t_i))
            manual += w_i * model.intensities(checkpoint=False).numpy()
    assert np.allclose(by_ribbon, manual)


M42_FIXTURE = """\
# Zone 1 8.7958
 0.312920-1.000000-0.145460-10.09700-0.339000 0.900000      T   1
 3145.362 401.9969 0.000000 0.000000                        1100
-119.6927 0.252349                                          00
# Zone 2 0.0000
 0.198760-1.000000 0.011180-4.355000-0.390000 0.900000      F   1
 1.000000 401.9969 0.000000 0.000000                        0000
 0.000000 0.000000                                          00
"""


def test_read_m42_zones_parses_geometry_and_used_flag(tmp_path):
    path = tmp_path / "x.m42"
    path.write_text(M42_FIXTURE)
    zones = read_m42_zones(path)
    assert len(zones) == 2
    assert zones[0].used
    assert not zones[1].used
    assert np.allclose(zones[0].zone_axis, [0.312920, -1.0, -0.145460])
    assert zones[0].alpha == pytest.approx(-10.097)
    assert zones[0].phi == pytest.approx(-119.6927)
    assert zones[0].theta == pytest.approx(0.252349)


M42_MULTIBLOCK_FIXTURE = """\
Refblock Block1
threads 8 tiltcorr 1 iedt 1
nzones 1 intsteps 46
Refblock Block2
threads 8 tiltcorr 1 iedt 1
nzones 1 intsteps 46
end
*******************************************************************************
Refblock Block1
# Zone 1 13.3661
-1.000000 0.032880-0.723370-55.90800 1.545000 1.350000      T   1
 1282.674 987.1185 0.000000 0.000000                        1100
-118.9528 0.220102                                          00
Refblock Block2
# Zone 1 22.2366
 1.000000-0.692000 0.008340 57.38400-2.734000 1.350000      F   1
 997.4261 1096.976 0.000000 0.000000                        0000
 0.000000 0.000000                                          00
----------------------------   s.u. block   -----------------------------------
Refblock Block1
# Zone 1
 22.39456 6.414693 0.000000 0.000000
 0.000000 0.000000
Refblock Block2
# Zone 1
 25.97524 6.414693 0.000000 0.000000
 0.000000 0.000000
"""


def test_read_m42_blocks_separates_crystals_and_skips_the_su_block(tmp_path):
    path = tmp_path / "x.m42"
    path.write_text(M42_MULTIBLOCK_FIXTURE)
    blocks = read_m42_blocks(path)
    assert set(blocks) == {"Block1", "Block2"}
    assert len(blocks["Block1"]) == 1 and len(blocks["Block2"]) == 1
    assert np.allclose(blocks["Block1"][0].zone_axis, [-1.0, 0.03288, -0.72337])
    assert blocks["Block1"][0].used
    assert np.allclose(blocks["Block2"][0].zone_axis, [1.0, -0.692, 0.00834])
    assert not blocks["Block2"][0].used


def test_read_m42_zones_reads_exponents(tmp_path):
    path = tmp_path / "x.m42"
    path.write_text(
        M42_FIXTURE.replace("-119.6927", "-1.196927E+02").replace("0.252349", "2.52349E-01")
    )
    zone = read_m42_zones(path)[0]
    assert zone.phi == pytest.approx(-119.6927)
    assert zone.theta == pytest.approx(0.252349)


def test_a_zone_without_a_decimal_geometry_line_is_refused(tmp_path):
    path = tmp_path / "x.m42"
    zone = "# Zone {} 10.0\n {}      T   1\n 100 300 0 0\n 0.000000 0.000000\n"
    path.write_text(
        zone.format(1, "0.010000 0.000000 1.000000 -5.00000 0.100000 1.000000")
        + zone.format(2, "0 0 1 -4 0 1")
        + zone.format(3, "0.030000 0.000000 1.000000 -3.00000 0.300000 1.000000")
    )
    with pytest.raises(InputError, match="zone 2 has no geometry line of six decimal numbers"):
        read_m42_zones(path)
    geometry = "0.010000 0.000000 1.000000 -5.00000 0.100000 1.000000"
    path.write_text(
        zone.format(1, geometry)
        + zone.format(2, geometry).replace(" 0.000000 0.000000\n", " 0 0\n")
        + zone.format(3, geometry)
    )
    with pytest.raises(InputError, match="zone 2 has no .* or no EDPhi/EDTheta line of two$"):
        read_m42_zones(path)


def test_read_m42_zones_rejects_a_multiblock_file(tmp_path):
    path = tmp_path / "x.m42"
    path.write_text(M42_MULTIBLOCK_FIXTURE)
    with pytest.raises(InputError, match=re.escape(f"{path} has 2 Refblocks; use read_m42_blocks")):
        read_m42_zones(path)


def test_read_m50_cell(tmp_path):
    path = tmp_path / "x.m50"
    path.write_text("title foo\ncell 5.0893 11.8124 5.4668 90 112.0058 90\nother 1 2 3\n")
    cell = read_m50_cell(path)
    assert np.allclose(
        np.r_[cell.lengths, cell.angles], [5.0893, 11.8124, 5.4668, 90, 112.0058, 90]
    )


def _toy_jana_data() -> EDData:
    frames = [
        Frame(1, np.array([0.0, 0.0, 1.0]), 1.0, -1.0),
        Frame(2, np.array([0.03, 0.0, 1.0]), 1.0, 1.0),
    ]
    return EDData(
        cell=Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 90.0, 90.0),
        wavelength=WAVELENGTH,
        frames=frames,
        hkl=np.array([[1, 0, 0], [0, 1, 0]]),
        intensity=np.array([100.0, 80.0]),
        sigma=np.array([5.0, 4.0]),
        frame_index=np.array([0, 1]),
    )


def _zones_from(data: EDData, phi: float = 0.0, theta: float = 0.0) -> list[JanaZone]:
    return [
        JanaZone(zone_axis=f.zone_axis.copy(), alpha=f.alpha, used=True, phi=phi, theta=theta)
        for f in data.frames
    ]


def test_apply_jana_geometry_freezes_the_axis_at_the_unperturbed_fit():
    """A frame-direction perturbation large enough to change a naive re-fit must not move the
    axis: it is fitted once, from ``data``'s own directions, before the correction is applied."""
    data = _toy_jana_data()
    axis0 = data.rotation_axis()
    zones = _zones_from(data)
    zones[1].zone_axis = zones[1].zone_axis + np.array([0.0, 0.2, 0.0])
    patched = apply_jana_geometry(data, zones)
    assert np.allclose(patched.rotation_axis(), axis0)


def test_apply_jana_geometry_fits_the_axis_in_the_cell_it_is_given():
    data = _toy_jana_data()
    data.frames[1].zone_axis = np.array([0.03, 0.02, 1.0])
    cell = Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 110.0, 90.0)
    patched = apply_jana_geometry(data, _zones_from(data), cell=cell)
    assert np.allclose(patched.rotation_axis(), replace(data, cell=cell).rotation_axis())
    assert not np.allclose(patched.rotation_axis(), data.rotation_axis(), atol=1e-3)


def test_apply_jana_geometry_matches_a_hand_computed_rotation():
    """Axis along x, frame 0's beam along z (perpendicular): EDPhi 90 deg picks out y, so EDTheta
    30 deg tilts the beam from z towards y by exactly 30 deg -- computable by hand, independent of
    the module's own formula. Frame 1 has no correction and keeps its m42 direction."""
    data = _toy_jana_data()
    data.frozen_axis = np.array([1.0, 0.0, 0.0])
    zones = _zones_from(data)
    zones[0] = JanaZone(
        zone_axis=np.array([0.0, 0.0, 1.0]), alpha=-1.0, used=True, phi=90.0, theta=30.0
    )
    patched = apply_jana_geometry(data, zones)
    expected = np.array([0.0, 0.5, math.sqrt(3) / 2])
    assert np.allclose(patched.beam_directions()[0], expected, atol=1e-8)
    assert np.allclose(patched.beam_directions()[1], data.beam_directions()[1])


def test_read_m90_intensities_and_remap(tmp_path):
    path = tmp_path / "x.m90"
    row = (
        "   {h}   {k}   {idx}   {i:.1f}      {s}   {z}   0   1  0.0  0.0  0.0  0.0"
        "  0.0  0.0  0.0  0.0   0.0E+00   1\n"
    )
    path.write_text(
        "header line\n"
        + row.format(h=1, k=0, idx=0, i=99.0, s=4.5, z=1)
        + row.format(h=0, k=1, idx=0, i=79.0, s=3.5, z=2)
    )
    m90 = read_m90_intensities(path)
    assert m90[(1, 0, 0, 0)] == (99.0, 4.5)
    assert m90[(0, 1, 0, 1)] == (79.0, 3.5)
    patched, hit = remap_m90_intensities(_toy_jana_data(), m90)
    assert hit == 2
    assert np.allclose(patched.intensity, [99.0, 79.0])
    assert np.allclose(patched.sigma, [4.5, 3.5])


def test_an_m90_of_several_data_blocks_is_refused(tmp_path):
    path = tmp_path / "x.m90"
    row = (
        "   1   0   0   99.0      4.5   1   0   1  0.0  0.0  0.0  0.0  0.0  0.0  0.0  0.0"
        "   0.0E+00   1\n"
    )
    path.write_text(
        f"datblock Block1\nend\ndatblock Block2\nend\nData Block1\n{row}Data Block2\n{row}"
    )
    with pytest.raises(InputError, match="holds 2 data blocks"):
        read_m90_intensities(path)


def test_eigh_solver_matches_matrix_exp_gradient_through_the_model():
    """The physically meaningful gradient (through the shared structure-factor grid, not a
    free matrix leaf) agrees between the two solvers to high precision."""

    def grad_wrt_positions(model: DynamicalModel) -> tuple[float, torch.Tensor]:
        params = model._params
        intensity = model.intensities(checkpoint=False)
        weight = torch.linspace(0.2, 1.3, intensity.shape[0], dtype=intensity.dtype)
        loss = (intensity * weight).sum()
        loss.backward()
        return float(loss.detach()), block(params, "x", params.p.grad).clone()

    reference = toy_model(300.0, solver="matrix_exp")
    loss_ref, grad_ref = grad_wrt_positions(reference)

    exact = toy_model(300.0)
    loss_exact, grad_exact = grad_wrt_positions(exact)
    assert loss_exact == pytest.approx(loss_ref, rel=1e-10)
    assert torch.allclose(grad_exact, grad_ref, rtol=1e-8, atol=1e-10)


def _zone_axis_model(solver: str) -> DynamicalModel:
    """A cubic crystal with a frame on the [001] zone axis, where beams (+-1 0 0), (0 +-1 0) are
    degenerate."""
    structure = Structure(
        cell=Cell(np.diag([8.0, 8.0, 8.0])),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3))]),
        atoms=[
            Atom("C1", "C", np.zeros(3), uiso=0.01),
            Atom("O1", "O", np.full(3, 0.5), uiso=0.02),
        ],
        sfac=("C", "O"),
        sfac_cards=electron_sfac_cards("SFAC C O\n"),
    )
    frames = [Frame(k + 1, np.array([0.0, 0.0, 1.0]), 1.0, k - 1.0) for k in range(3)]
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    data = EDData(
        cell=Cell.from_parameters(8.0, 8.0, 8.0, 90.0, 90.0, 90.0),
        wavelength=0.02508,
        frames=frames,
        hkl=np.vstack([hkl] * 3),
        intensity=np.full(12, 100.0),
        sigma=np.full(12, 5.0),
        frame_index=np.repeat(np.arange(3), 4),
        frozen_axis=np.array([0.0, 0.0, 1.0]),
    )
    return toy_model(
        300.0,
        steps=2.0,
        structure=structure,
        data=data,
        solver=solver,
        g_max=0.4,
        rsg_max=100.0,
        sg_refine=1.0,
        dsg_min=-1.0,
    )


def test_refinement_cut_off_beyond_the_beam_cut_off_is_refused():
    with pytest.raises(InputError, match="g_max_refine"):
        DynamicalSettings(g_max=0.6, g_max_refine=0.9)
    with pytest.raises(InputError, match="g_max_refine"):
        DynamicalSettings(g_max=0.6, g_max_refine=(0.5, 0.9))
    assert DynamicalSettings(g_max=0.6, g_max_refine=(0.5, 0.6)).g_max_refine == (0.5, 0.6)


def test_reflections_in_no_integration_block_do_not_enter_the_least_squares(caplog):
    model = toy_model(300.0, sg_refine=1.0, sg_matrix=1e-6, rsg_max=100.0)
    with torch.no_grad():
        calculated = model.intensities(checkpoint=False)
    assert (calculated == 0).any()
    assert (model.weights()[calculated == 0] == 0).all()
    assert "no integration block" in caplog.text


def test_reflections_in_no_integration_block_are_left_out_of_the_reported_r_factors():
    model = toy_model(300.0, sg_refine=1.0, sg_matrix=3e-4, rsg_max=100.0)
    in_block = model.target_mask.numpy() > 0
    assert 0 < in_block.sum() < model.n_used
    with torch.no_grad():
        _, scaled = model.residuals(checkpoint=False)
    rows = model.used_index[in_block]
    expected = r_factors(
        model.data.intensity[rows], model.data.sigma[rows], scaled.numpy()[in_block]
    )
    runner = _FoldRunner(model, resolve(D, {}), Comm())
    assert runner.report(runner.keep) == pytest.approx(expected, rel=1e-12)
    assert runner.keep.sum() == in_block.sum()


def _iam_table(tmp_path, model, hkl):
    """A .tsc of the model's spherical-atom factors at ``hkl``, columns in reverse atom order."""
    structure = replace(model.structure, wavelength=WAVELENGTH)
    values = np.asarray(iam_form_factors(structure, anomalous=False)(structure.cell.q(hkl)))
    path = tmp_path / "t.tsc"
    write_tsc(path, hkl, values[:, ::-1], [a.label for a in structure.atoms][::-1])
    return path


def test_a_fold_that_holds_out_every_reflection_of_a_scale_group_is_refused():
    data = toy_data()
    rows = [0, 5]
    data = replace(
        data, **{k: getattr(data, k)[rows] for k in ("hkl", "intensity", "sigma", "frame_index")}
    )
    assert len(set(data.frame_index)) == 2
    model = toy_model(300.0, data=data)
    with pytest.raises(
        InputError, match=r"holds out reflections of 1 frame scale\(s\) \(frames 0\)"
    ):
        _FoldRunner(model, resolve(D, {"folds": 2}), Comm())


def test_a_fold_whose_work_reflections_of_a_scale_group_have_no_weight_is_refused():
    data = toy_data()
    model = toy_model(300.0, data=data)
    folds = fold_of(model, 2)
    zero = (folds == 1) & (data.frame_index[model.used_index] == 0)
    intensity, sigma = data.intensity.copy(), data.sigma.copy()
    intensity[model.used_index[zero]] = sigma[model.used_index[zero]] = 0.0
    model = toy_model(300.0, data=replace(data, intensity=intensity, sigma=sigma))
    assert ((folds == 0) & (data.frame_index[model.used_index] == 0)).any()
    assert (model.weights().numpy()[zero] == 0).all()
    with pytest.raises(
        InputError, match=r"^fold 0 of --folds 2 .* 1 frame scale\(s\) \(frames 0\)"
    ):
        _FoldRunner(model, resolve(D, {"folds": 2}), Comm())


def test_a_table_is_matched_to_the_atoms_by_label(tmp_path):
    model = toy_model(300.0)
    with torch.no_grad():
        expected = model.electron_structure_factors()
    grid = model.grid_hkl
    first = grid[np.arange(len(grid)), (grid != 0).argmax(axis=1)]
    table = _iam_table(tmp_path, model, grid[first >= 0])
    set_form_factors(model, resolve(D, {"ff": "table", "table": str(table)}), None, model.structure)
    with torch.no_grad():
        assert torch.allclose(model.electron_structure_factors(), expected, rtol=1e-6)


def test_a_table_is_read_from_friedel_mates_and_spherical_f000_and_refuses_any_other_gap(tmp_path):
    model = toy_model(300.0)
    with torch.no_grad():
        expected = model.electron_structure_factors()
    grid = model.grid_hkl
    first = grid[np.arange(len(grid)), (grid != 0).argmax(axis=1)]
    half = grid[first > 0]
    set_form_factors(
        model,
        resolve(D, {"ff": "table", "table": str(_iam_table(tmp_path, model, half))}),
        None,
        model.structure,
    )
    with torch.no_grad():
        assert torch.allclose(model.electron_structure_factors(), expected, rtol=1e-6)
    with pytest.raises(
        InputError,
        match=r"reflection images missing from the table and from "
        r"their Friedel mates, at \|g\| .*; this run needs every "
        r"index up to \|g\| ",
    ):
        set_form_factors(
            model,
            resolve(D, {"ff": "table", "table": str(_iam_table(tmp_path, model, half[1:]))}),
            None,
            model.structure,
        )
        with torch.no_grad():
            model.electron_structure_factors()


def test_reflection_without_uncertainty_or_intensity_has_zero_weight():
    data = toy_data()
    data.intensity[0], data.sigma[0] = 0.0, 0.0
    model = toy_model(300.0, steps=2.0, data=data, g_max=0.25)
    weight = model.weights()
    assert weight[0] == 0
    assert torch.isfinite(weight).all()
    residual, _ = model.residuals()
    assert torch.isfinite(residual).all()
    rates = r_factors(
        np.array([0.0, 50.0, 80.0]), np.array([0.0, 4.0, 4.0]), np.array([1.0, 40.0, 90.0])
    )
    assert np.isfinite(rates["wRall"])


def test_refine_survives_degenerate_beams_with_eigh():
    """On a zone axis of a cubic crystal eigh has no gradient; the degenerate matrices take the
    matrix exponential and refine takes the steps the matrix exponential takes."""
    reference = _zone_axis_model("matrix_exp")
    reference.refine(thickness=False, adps=False, iterations=1)
    model = _zone_axis_model("eigh")
    model.refine(thickness=False, adps=False, iterations=1)
    moved = block(model._params, "x").detach()
    assert torch.allclose(moved, block(reference._params, "x").detach(), rtol=1e-8, atol=1e-10)
    assert float((moved - block(_zone_axis_model("eigh")._params, "x").detach()).abs().max()) > 0


def test_a_gradient_that_turns_non_finite_during_refine_is_caught(monkeypatch, caplog):
    """From the third evaluation on the gradient is NaN whatever the solver: refine switches
    from eigh to the matrix exponential, and then stops."""
    model = toy_model(300.0)
    residuals = model.residuals
    calls = []

    def poisoned(**kwargs):
        value, scaled = residuals(**kwargs)
        calls.append(None)
        if len(calls) < 3:
            return value, scaled
        shift = (model._params.p - model._params.p.detach()).sum()
        return torch.cat([value, torch.sqrt(shift).reshape(1)]), scaled

    monkeypatch.setattr(model, "residuals", poisoned)
    with pytest.raises(FloatingPointError, match="not finite"):
        model.refine(thickness=False, adps=False, iterations=5)
    assert model.settings.solver == "matrix_exp"
    assert any("switching to the matrix exponential" in r.message for r in caplog.records)


def test_two_node_mosaic_is_a_weighted_average_over_tilted_directions():
    """Two-point Gauss-Hermite quadrature: the convolved intensity equals the average of the two
    directions tilted by +-sigma about the frame's second axis (weight 1/2 each, no untilted
    term)."""
    model = toy_model(300.0, g_max=0.2, block=3)
    with torch.no_grad():
        model.settings.mosaic = 0.2
        model.mosaic.fill_(math.radians(0.2))
        convolved = model.intensities(checkpoint=False).clone()
        model.settings.mosaic = 0.0
        tilted = []
        tilt = math.radians(0.2) * model.mosaic_direction
        for sign in (1.0, -1.0):
            for bucket in model.solver.buckets:
                bucket.directions += sign * tilt[bucket.frame][bucket.block_of]
            tilted.append(model.intensities(checkpoint=False).clone())
            for bucket in model.solver.buckets:
                bucket.directions -= sign * tilt[bucket.frame][bucket.block_of]
    expected = (tilted[0] + tilted[1]) / 2.0
    assert torch.allclose(convolved, expected, rtol=1e-6, atol=1e-12)


def test_float32_matches_float64_gradient_closely():
    """``DynamicalSettings.precision`` selects ``complex64``/``complex128`` throughout; the gradient
    through one block agrees closely enough to use float32 for speed."""

    def one_block_grad(dtype: torch.dtype) -> torch.Tensor:
        model = toy_model(300.0, dtype=dtype, mosaic=0.2)
        with torch.no_grad():
            model.mosaic.fill_(math.radians(0.2))
        params = model._params
        intensity = model.intensities(checkpoint=False)
        weight = torch.linspace(0.2, 1.3, intensity.shape[0], dtype=intensity.dtype)
        (intensity * weight).sum().backward()
        return block(params, "x", params.p.grad).clone().double()

    grad64 = one_block_grad(torch.float64)
    grad32 = one_block_grad(torch.float32)
    rel = (grad32 - grad64).abs().max() / grad64.abs().max()
    assert rel < 1e-3


def test_checkpoint_on_and_off_match_intensities_and_gradients():
    """Gradient checkpointing trades memory for recompute; it must not change the forward value
    or any gradient. Checked on the <= 20-beam toy model to 1e-12 relative, float64."""
    model_on = toy_model(300.0, g_max=0.2)
    model_off = toy_model(300.0, g_max=0.2)
    assert all(block["hkl"].shape[0] <= 20 for block in model_on.blocks)

    weight = torch.linspace(0.2, 1.3, model_on.n_used, dtype=torch.float64)

    calc_on = model_on.intensities(checkpoint=True)
    calc_off = model_off.intensities(checkpoint=False)
    assert torch.allclose(calc_on, calc_off, rtol=1e-12, atol=0.0)

    (calc_on * weight).sum().backward()
    (calc_off * weight).sum().backward()
    for name, grad_on, grad_off in (
        ("px", *(block(m._params, "x", m._params.p.grad) for m in (model_on, model_off))),
        ("piso", *(block(m._params, "iso", m._params.p.grad) for m in (model_on, model_off))),
        ("thickness", model_on.thickness.grad, model_off.thickness.grad),
    ):
        assert grad_off.abs().sum() > 0, name
        assert torch.allclose(grad_on, grad_off, rtol=1e-12, atol=1e-12), name


def test_refine_near_a_stationary_point_keeps_the_parameters():
    model = toy_model(300.0, g_max=0.2)
    with torch.no_grad():
        _, scaled = model.residuals(checkpoint=False)
    noise = 1 + 1e-9 * torch.linspace(-1, 1, model.n_used, dtype=scaled.dtype)
    model.obs = scaled.detach() * noise
    for _ in range(2):
        model.refine(iterations=5)
    assert model.thickness.item() == pytest.approx(300.0, rel=1e-6)
    np.testing.assert_allclose(model.snapshot().structure.frac, toy_structure().frac, atol=1e-6)


def test_a_snapshot_is_a_new_structure_that_restore_puts_back():
    start = toy_structure()
    model = toy_model(300.0, structure=start)
    model.refine(thickness=False, iterations=3)
    state = model.snapshot()
    refined = state.structure
    assert refined is not start and model.structure is start
    assert not np.allclose(refined.frac, start.frac, atol=1e-9)
    np.testing.assert_allclose(start.frac, [[0.1, 0.2, 0.3], [0.6, 0.4, 0.8]])
    np.testing.assert_allclose(refined.frac, model._params.refined()[0], atol=1e-12)
    assert [a.uiso for a in start.atoms] == [0.01, 0.02]
    np.testing.assert_allclose(state.refined.frac, refined.frac)
    model.refine(thickness=True, iterations=3)
    model.restore(state)
    assert model.structure is refined
    np.testing.assert_allclose(model._params.refined()[0], refined.frac, atol=1e-12)
    assert model.thickness.item() == state.tensors["thickness"].item()


def test_a_riding_u_stays_riding_through_snapshot_and_restore():
    """The snapshot keeps the code -1.5 of H1, so the restored model has it ride on O1 again."""
    model = _special_position_model(1.0, "cif", h_uiso=-1.5)
    model.refine(thickness=False, iterations=3)
    state = model.snapshot()
    assert state.structure.atoms[2].uiso == -1.5
    o1_uiso = float(model._params.u6()[1, 0].detach())
    assert abs(o1_uiso - 0.02) > 1e-9  # O1 U refined
    model.restore(state)
    u6 = model._params.u6()[:, 0].detach()
    assert float(u6[2]) == pytest.approx(1.5 * float(u6[1]), abs=1e-12)


def test_restore_puts_back_the_solver_of_the_snapshot():
    model = toy_model(300.0)
    state = model.snapshot()
    model.settings = replace(model.settings, solver="matrix_exp")
    assert not model.solver.hermitian
    model.restore(state)
    assert model.settings.solver == "eigh" and model.solver.hermitian


def test_frame_left_out_of_the_target_has_a_finite_gradient_equal_to_the_kept_frames():
    model = toy_model(300.0)
    assert model.n_groups > 1
    params = model._params
    kept = torch.as_tensor(model.frame_of_used != 0)
    model.target_mask = model.target_mask * kept.to(model.real_dtype)

    residual, _ = model.residuals(checkpoint=False)
    (residual**2).sum().backward()
    px_grad = block(params, "x", params.p.grad)
    assert torch.isfinite(px_grad).all()
    assert px_grad.abs().max() > 0
    grad = px_grad.clone()

    params.p.grad = None
    calculated = model.intensities(checkpoint=False) * model.lorentz_factor
    weight = model.weights()
    scaled = model.frame_scales(calculated, weight)[model.frame_of_used] * calculated
    f_obs = torch.sqrt(model.obs)
    (weight[kept] * (f_obs[kept] - torch.sqrt(scaled[kept])) ** 2).sum().backward()
    assert torch.allclose(grad, block(params, "x", params.p.grad), rtol=1e-8, atol=1e-12)


def test_held_coordinates_and_displacement_parameters_stay_through_a_dynamical_refinement():
    start = toy_structure()
    atoms = (replace(start.atoms[0], frac_code=(1, 1, 1)), replace(start.atoms[1], adp_code=(1,)))
    model = toy_model(300.0, structure=replace(start, atoms=atoms))
    model.refine(thickness=False, iterations=3)
    refined = model.snapshot().structure
    np.testing.assert_allclose(refined.frac[0], start.frac[0], atol=1e-12)
    assert abs(refined.frac[1] - start.frac[1]).max() > 1e-9  # O1 moved
    assert refined.atoms[1].uiso == pytest.approx(0.02, abs=1e-12)
    assert abs(refined.atoms[0].uiso - 0.01) > 1e-9  # C1 U refined


def test_the_beam_spread_tilts_each_frame_in_the_plane_of_its_beam_and_its_crystal_axis():
    first, second = (replace(toy_data(), frozen_axis=None) for _ in range(2))
    for frame in second.frames:
        frame.zone_axis = np.array([-frame.zone_axis[1], frame.zone_axis[0], frame.zone_axis[2]])
    model = toy_model(300.0, data=merge_ed_data([first, second]))
    assert not np.allclose(model.axes[0], model.axes[1])
    direction = model.mosaic_direction.numpy()
    normal = np.cross(model.beams, model.axis_of_frame)
    np.testing.assert_allclose(np.einsum("ij,ij->i", direction, model.beams), 0, atol=1e-12)
    np.testing.assert_allclose(np.einsum("ij,ij->i", direction, normal), 0, atol=1e-12)
