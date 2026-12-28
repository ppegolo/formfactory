"""Predictions and charge handling of :mod:`formfactory.model.model`."""

from __future__ import annotations

import warnings

import numpy as np
import pytest
import torch
from _golden import check
from _workspace import L_MODEL, model_gated
from helpers import DATA, NUMBERS, POSITIONS, q_vectors, random_density
from metatensor.torch import equal

from formfactory.core.errors import InputError
from formfactory.model import model as model_module
from formfactory.model.basis import AuxBasis
from formfactory.model.charge import max_shift, s_integrals
from formfactory.model.chunked import check_layout, chunked_forward
from formfactory.model.model import (
    HEAD,
    DensityModel,
    attach_conditioning,
    build_system,
    load_density_model,
)
from formfactory.structure.constants import ELEMENTS

GLYCINE = DATA / "m.ins"


def _function_angular_momenta(basis: AuxBasis) -> np.ndarray:
    """Angular momentum of every auxiliary function, shape ``(basis.nao,)``."""
    fn_l = np.zeros(basis.nao, dtype=int)
    for ishell in range(basis.n_shells):
        ell = int(basis.shell_l[ishell])
        offset = int(basis.shell_offset[ishell])
        fn_l[offset : offset + 2 * ell + 1] = ell
    return fn_l


def _glycine_periodic() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Glycine's full unit cell: atomic numbers, Cartesian positions, lattice vectors."""
    from formfactory.structure.shelx import read_shelx
    from formfactory.structure.symmetry import expand_cell

    structure = read_shelx(GLYCINE)
    frac = np.array([a.frac for a in structure.atoms])
    positions, owner, _, _ = expand_cell(structure.cell, structure.operations, frac)
    numbers = np.array([structure.atoms[o].atomic_number for o in owner])
    return numbers, positions, np.asarray(structure.cell)


def _glycine_molecule() -> tuple[np.ndarray, np.ndarray]:
    """Glycine's asymmetric unit alone, as an isolated molecule."""
    from formfactory.structure.shelx import read_shelx

    structure = read_shelx(GLYCINE)
    numbers = np.array([a.atomic_number for a in structure.atoms])
    positions = np.array([a.frac for a in structure.atoms]) @ structure.cell
    return numbers, positions


def test_charge_shift_above_the_threshold_projects_warns_and_records(tiny_model, caplog):
    model = DensityModel(str(tiny_model), device="cpu")
    basis = AuxBasis.build(np.array([8]))
    coeffs = torch.zeros(basis.nao, dtype=torch.float64)
    out, shift = model._project_charge(
        basis, coeffs, n_electrons=8, label="test system", bare=np.zeros(1, dtype=bool)
    )
    (record,) = caplog.records
    assert record.levelname == "WARNING"
    assert record.getMessage() == (
        "test system: predicted density is off by +8.000 e "
        f"(threshold {max_shift(8):g} e), projected anyway; check the formula and the hydrogens, "
        "and with unit=molecule the charge and multiplicity."
    )
    assert shift == pytest.approx(8)
    assert model.charge_shifts[-1] == {"system": "test system", "shift": shift}
    assert s_integrals(basis) @ out.numpy() == pytest.approx(8)


def test_charge_shift_below_the_threshold_does_not_warn(tiny_model, caplog):
    model = DensityModel(str(tiny_model), device="cpu")
    basis = AuxBasis.build(np.array([8]))
    s_vec = s_integrals(basis)
    coeffs = np.zeros(basis.nao)
    idx = np.flatnonzero(s_vec)[0]
    coeffs[idx] = 8 / s_vec[idx]
    out, shift = model._project_charge(
        basis,
        torch.from_numpy(coeffs),
        n_electrons=8,
        label="test system",
        bare=np.zeros(1, dtype=bool),
    )
    assert not caplog.records
    assert abs(shift) < 1e-8
    np.testing.assert_allclose(out.numpy(), coeffs, atol=1e-8)


def test_the_charge_projection_is_differentiable_in_the_coefficients(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    basis = AuxBasis.build(np.array([6, 8, 8]))
    s_vec = torch.as_tensor(s_integrals(basis))
    coeffs = (torch.randn(basis.nao, dtype=torch.float64) * 0.01).requires_grad_()
    out, _ = model._project_charge(
        basis, coeffs, n_electrons=22, label="t", bare=np.array([False, False, True])
    )
    (s_vec @ out).backward()
    assert float(coeffs.grad.abs().max()) < 1e-12


def test_charge_shift_below_the_threshold_records_without_a_warning(tiny_model, caplog):
    model = DensityModel(str(tiny_model), device="cpu")
    basis = AuxBasis.build(np.array([6, 8, 8]))
    s_vec = s_integrals(basis)
    water = np.arange(basis.nao) >= basis.atom_slices[2]
    coeffs = torch.as_tensor(
        np.where(water, 8.0 / (s_vec[water] @ s_vec[water]), 13.9 / (s_vec[~water] @ s_vec[~water]))
        * s_vec
    )
    _, shift = model._project_charge(
        basis, coeffs, n_electrons=22, label="t", bare=np.array([False, False, True])
    )
    assert caplog.records == []
    assert shift == pytest.approx(0.1)
    assert model.charge_shifts[-1]["bare_oxygens"] == 1


def test_normalize_charge_conserves_the_count_and_spares_higher_l():
    from formfactory.model.charge import normalize_charge

    basis = AuxBasis.build(np.array([8, 7, 6, 1, 1]))
    coeffs = np.random.default_rng(0).normal(size=basis.nao)
    shift = 0.37
    out = normalize_charge(basis, coeffs, shift)
    s_vec = s_integrals(basis)
    assert s_vec @ out == pytest.approx(s_vec @ coeffs + shift)
    fn_l = _function_angular_momenta(basis)
    np.testing.assert_array_equal(out[fn_l > 0], coeffs[fn_l > 0])


def test_atom_coulomb_direction_is_independent_per_atom():
    from formfactory.model.charge import atom_coulomb_direction

    basis = AuxBasis.build(np.array([8, 1, 6]))
    s_vec = s_integrals(basis)
    direction = atom_coulomb_direction(basis, s_vec)
    stops = np.append(basis.atom_slices[1:], basis.nao)
    for iat, z in enumerate(basis.atomic_numbers):
        solo = AuxBasis.build(np.array([z]))
        solo_direction = atom_coulomb_direction(solo, s_integrals(solo))
        start, stop = basis.atom_slices[iat], stops[iat]
        np.testing.assert_allclose(direction[start:stop], solo_direction)


def test_bare_oxygens_are_neutralised_on_their_own(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    basis = AuxBasis.build(np.array([6, 8, 8]))
    s_vec = s_integrals(basis)
    coeffs = np.random.default_rng(0).normal(size=basis.nao) * 0.01
    bare = np.array([False, False, True])
    out, _ = model._project_charge(
        basis, torch.from_numpy(coeffs), n_electrons=22, label="t", bare=bare
    )
    starts = np.append(basis.atom_slices, basis.nao)
    population = np.add.reduceat(s_vec * out.numpy(), starts[:-1])
    assert population[2] == pytest.approx(8.0)
    assert population[:2].sum() == pytest.approx(14.0)


@pytest.mark.parametrize("z", [84, 94])
def test_an_element_the_model_was_not_trained_on_is_named_with_those_it_covers(tiny_model, z):
    model = load_density_model(tiny_model, "cpu")
    positions = np.array([[0, 0, 0], [1.6, 0, 0], [0, 1.6, 0.0]])
    covered = sorted(model.atomic_types)
    message = (
        f"^the density model was not trained on {ELEMENTS[z]}; it covers "
        f"{ELEMENTS[covered[0]]} to {ELEMENTS[covered[-1]]}$"
    )
    with pytest.raises(InputError, match=message):
        model.predict_systems(build_system(np.array([z, 1, 1]), positions))
    with pytest.raises(InputError, match=message):
        model.predict_coefficients_torch(np.array([z, 1, 1]), torch.tensor(positions))


def test_a_checkpoint_may_be_given_as_a_path(tiny_model):
    assert load_density_model(tiny_model, "cpu").checkpoint == str(tiny_model)


@pytest.mark.parametrize("periodic", [True, False])
def test_predicted_coefficients_regression(tiny_pet, periodic):
    numbers, positions, cell = _glycine_periodic() if periodic else (*_glycine_molecule(), None)
    model = DensityModel(tiny_pet, device="cpu")
    rho = model.predict_systems(build_system(numbers, positions, cell))[0]
    check(f"model_coefficients_{'cell' if periodic else 'molecule'}", rho.coeffs, rtol=1e-8)


@model_gated
def test_the_predicted_form_factors_rotate_with_the_molecule():
    """Each atom's form factor of the rigidly rotated molecule, at the rotated q, is that of the
    molecule at q. This holds only when the l >= 1 coefficients follow the m-order and signs of
    the basis functions; a cyclic shift of m within every shell breaks it by 6 % of the largest
    form factor."""
    from scipy.spatial.transform import Rotation

    from formfactory.formfactors.partition.ri import RIExpansion

    numbers, positions = _glycine_molecule()
    rotation = Rotation.from_euler("zyx", [40, 25, -70], degrees=True).as_matrix()
    model = DensityModel(str(L_MODEL), device="cpu")
    rho, turned = model.predict_systems(
        [build_system(numbers, positions), build_system(numbers, positions @ rotation.T)]
    )
    q = q_vectors(2.5)
    ff = RIExpansion(rho, None).form_factors(q)
    scale = np.abs(ff).max()
    np.testing.assert_allclose(
        RIExpansion(turned, None).form_factors(q @ rotation.T), ff, atol=2e-3 * scale
    )
    assert np.abs(RIExpansion(rho, None).form_factors(q @ rotation.T) - ff).max() > 0.02 * scale


def test_periodic_images_tile_the_cell_with_the_last_axis_fastest():
    cell = np.array([[4.0, 0.0, 0.0], [0.5, 5.0, 0.0], [0.2, 0.3, 6.0]])
    density = random_density()
    images = density.with_periodic_images(cell, images=np.array([1, 0, 2]))
    shifts = [(i, 0, k) for i in range(-1, 2) for k in range(-2, 3)]
    expected = np.concatenate([POSITIONS + np.array(s) @ cell for s in shifts])
    np.testing.assert_allclose(images.positions, expected, atol=1e-12)
    np.testing.assert_array_equal(images.numbers, np.tile(NUMBERS, len(shifts)))
    np.testing.assert_array_equal(images.coeffs, np.tile(density.coeffs, len(shifts)))


def test_a_file_that_is_not_a_checkpoint_is_an_input_error(tmp_path):
    (tmp_path / "x.pt").write_bytes(b"not a model")
    with pytest.raises(InputError, match=r"x\.pt is not a density model checkpoint: "):
        load_density_model(str(tmp_path / "x.pt"), "cpu")


def test_only_the_torchscript_deprecation_warnings_of_the_load_are_silenced(
    tiny_model, monkeypatch
):
    import metatomic.torch

    load = metatomic.torch.load_atomistic_model

    def warning_load(path):
        warnings.warn(
            "`torch.jit.load` is deprecated. Please switch to `torch.export`.",
            FutureWarning,
            stacklevel=1,
        )
        warnings.warn(
            "`torch.jit.script` is deprecated. Please switch to `torch.compile` or `torch.export`.",
            FutureWarning,
            stacklevel=1,
        )
        warnings.warn(
            "`torch.jit.load` is not supported in Python 3.14+ and may break. "
            "Please switch to `torch.export`.",
            FutureWarning,
            stacklevel=1,
        )
        warnings.warn("another warning", FutureWarning, stacklevel=1)
        return load(path)

    monkeypatch.setattr(metatomic.torch, "load_atomistic_model", warning_load)
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        load_density_model(str(tiny_model), "cpu")
    assert [str(w.message) for w in caught] == ["another warning"]


class _OutOfMemory:
    """A loaded model whose forward pass runs out of device memory; the rest is the model's."""

    def __init__(self, model):
        self.model = model

    def __call__(self, *args):
        raise torch.OutOfMemoryError("CUDA out of memory. Tried to allocate 2.22 GiB.")

    def __getattr__(self, name):
        return getattr(self.model, name)


def test_a_double_precision_model_takes_the_cell_in_double_precision(tiny_pet):
    model = DensityModel(tiny_pet, device="cpu", dtype=torch.float64)
    numbers, positions, cell = _glycine_periodic()
    reference = model.predict_systems(build_system(numbers, positions, cell, torch.float64))[0]
    coefficients = model.predict_coefficients_torch(numbers, torch.tensor(positions), cell)
    np.testing.assert_allclose(coefficients.detach().numpy(), reference.coeffs, atol=1e-13)


def test_one_slice_is_the_forward_pass(tiny_pet):
    model = DensityModel(tiny_pet, device="cpu")
    system = build_system(*_glycine_periodic())
    attach_conditioning(system, 0, 1)
    reference = model._evaluate([system])[HEAD]
    with torch.no_grad():
        sliced = chunked_forward(model._loaded_model, system, model._options, len(system))[HEAD]
    assert equal(sliced, reference)


def test_a_cell_that_does_not_fit_is_predicted_in_slices(tiny_pet, monkeypatch, caplog):
    numbers, positions, cell = _glycine_periodic()
    model = DensityModel(tiny_pet, device="cpu")
    reference = model.predict_systems(build_system(numbers, positions, cell))[0].coeffs
    monkeypatch.setattr(model_module, "CHUNK_ATOMS", 7)
    model._loaded_model = _OutOfMemory(model._loaded_model)
    caplog.clear()
    with caplog.at_level("INFO", logger="formfactory.model.model"):
        sliced = model.predict_systems(build_system(numbers, positions, cell))[0].coeffs
    assert caplog.messages[0].endswith("predicted in slices of 7 atoms")
    np.testing.assert_allclose(sliced, reference, rtol=0, atol=1e-5 * np.abs(reference).max())


def test_another_layout_is_refused_when_the_cell_does_not_fit(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    model._loaded_model = _OutOfMemory(model._loaded_model)
    with pytest.raises(
        InputError,
        match="not supported for prediction in slices of atoms: the model is TinyDensity, not PET",
    ):
        model.predict_systems(build_system(np.array([8, 1, 1]), np.eye(3)))


def test_slices_refuse_positions_that_need_a_gradient(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    system = build_system(np.array([8, 1, 1]), np.eye(3))
    system.positions.requires_grad_()
    with pytest.raises(InputError, match="not differentiable in the positions"):
        chunked_forward(model._loaded_model, system, model._options, 1)


def test_a_doctored_pet_is_refused(tiny_pet):
    model = DensityModel(tiny_pet, device="cpu")
    model._loaded_model.module.core.backend.featurizer_type = "residual"
    with pytest.raises(InputError, match="the PET featurizer is 'residual', not 'feedforward'"):
        check_layout(model._loaded_model)


def test_a_system_conditioned_on_another_charge_is_refused(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    system = attach_conditioning(build_system(np.array([8, 1, 1]), np.eye(3)), 0)
    with pytest.raises(
        ValueError,
        match=r"^the System carries charge 0, not the -1 it is "
        r"predicted with$",
    ):
        model.predict_systems(system, charge=-1)
    model.predict_systems(system, charge=0)


def test_non_finite_coefficients_are_refused(tiny_model, monkeypatch):
    model = DensityModel(str(tiny_model), device="cpu")
    evaluate = model._evaluate

    def diverged(systems):
        outputs = evaluate(systems)
        next(iter(outputs[HEAD].blocks())).values[0, 0, 0] = float("nan")
        return outputs

    monkeypatch.setattr(model, "_evaluate", diverged)
    with pytest.raises(
        InputError,
        match=r"^the density model predicted 1 non-finite "
        r"coefficients \(NaN or infinite\)",
    ):
        model.predict_systems(build_system(np.array([8, 1, 1]), np.eye(3)))


def test_an_explicitly_charged_isolated_oxygen_keeps_its_electrons(tiny_model):
    model = DensityModel(str(tiny_model), device="cpu")
    rho = model.predict_systems(build_system(np.array([8]), np.zeros((1, 3))), charge=-2)[0]
    s_vec = s_integrals(AuxBasis.build(np.array([8])))
    assert float(s_vec @ rho.coeffs) == pytest.approx(10.0)
    water_oxygen = model.predict_systems(build_system(np.array([8]), np.zeros((1, 3))))[0]
    assert float(s_vec @ water_oxygen.coeffs) == pytest.approx(8.0)
