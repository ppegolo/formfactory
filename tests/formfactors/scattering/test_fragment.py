"""The ``fragment`` setting: part of the asymmetric unit predicted as a hydrogen-capped molecule."""

from __future__ import annotations

import re

import numpy as np
import pytest
from helpers import DATA

from formfactory.core.errors import InputError
from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.fragment import capped_fragment, find_atom
from formfactory.structure.shelx import parse_shelx, read_shelx


def _structure():
    return read_shelx(DATA / "m.ins")


def _settings(**given):
    return Settings.resolve(**given)


def _provider(st, model, settings, q_max=1.2):
    from formfactory.formfactors.scattering.ml import expansion_form_factors

    return expansion_form_factors(st, model, q_max=q_max, settings=settings)


@pytest.fixture
def glycine_model(tiny_model):
    from formfactory.model.model import load_density_model

    return load_density_model(str(tiny_model), "cpu")


Q = np.array([[0.3, 0.1, 0.2], [1.0, 0.5, 0.0], [0.0, 0.0, 0.0]])


@pytest.mark.parametrize(("charge", "multiplicity"), [(0, 1), (1, 2), (0, 3)])
@pytest.mark.full
def test_a_fragment_of_the_whole_molecule_is_the_isolated_molecule(
    glycine_model, charge, multiplicity
):
    st = _structure()
    spec = f"C7~5:{charge}:{multiplicity}"
    fragment = _provider(st, glycine_model, _settings(fragment=(spec,)))(Q)
    molecule = _provider(
        st, glycine_model, _settings(unit="molecule", charge=charge, multiplicity=multiplicity)
    )(Q)
    cell = _provider(st, glycine_model, _settings())(Q)
    np.testing.assert_allclose(fragment, molecule, rtol=1e-9, atol=1e-10)
    assert np.abs(fragment - cell).max() > 1e-3


@pytest.mark.full
def test_a_fragment_replaces_its_own_columns_and_leaves_the_cell_form_factors_of_the_rest(
    glycine_model,
):
    """The carboxyl cut from C7 is predicted as the capped molecule (checked against a direct
    prediction of it); the other atoms keep the cell's values."""
    import torch

    from formfactory.formfactors.partition.hirshfeld import grid_device, hirshfeld_expansion
    from formfactory.model.model import build_system

    st = _structure()
    fragment = capped_fragment(st, [find_atom(st, label) for label in ("O1", "O2", "C10")])
    given = _provider(st, glycine_model, _settings(fragment=("O1,O2,C10:-1:1",)))(Q)
    cell = _provider(st, glycine_model, _settings())(Q)
    rho = glycine_model.predict_systems(
        build_system(fragment.numbers, fragment.positions, None), charge=-1, spin=0
    )[0]
    reference = hirshfeld_expansion(
        rho,
        1.2,
        cell=None,
        device=grid_device(glycine_model.device),
        lmax=12,
        atoms=np.arange(len(fragment.indices)),
    ).evaluator("cpu", torch.complex128)(Q)
    np.testing.assert_allclose(given[:, fragment.indices], reference.numpy(), rtol=1e-9, atol=1e-10)
    rest = [i for i in range(len(st.atoms)) if i not in fragment.indices]
    np.testing.assert_allclose(given[:, rest], cell[:, rest], rtol=1e-12, atol=1e-12)
    assert np.abs(given[:, fragment.indices] - cell[:, fragment.indices]).max() > 1e-3


@pytest.mark.full
def test_two_fragments_are_predicted_separately(glycine_model):
    st = _structure()
    both = _provider(st, glycine_model, _settings(fragment=("O1,O2,C10:-1:1", "N3~0:1:1")))(Q)
    one = _provider(st, glycine_model, _settings(fragment=("O1,O2,C10:-1:1",)))(Q)
    n3 = find_atom(st, "N3")
    assert np.abs(both[:, n3] - one[:, n3]).max() > 1e-3
    carboxyl = [find_atom(st, label) for label in ("O1", "O2", "C10")]
    np.testing.assert_allclose(both[:, carboxyl], one[:, carboxyl], rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize(
    ("settings", "message"),
    [
        (_settings(unit="molecule", fragment=("C7~5:0:1",)), "fragment needs unit=cell"),
        (
            _settings(fragment=("C7~5:0:2",)),
            "fragment C7~5:0:2: 40 electrons cannot have multiplicity 2",
        ),
        (
            _settings(fragment=("C7~5:1:1",)),
            "fragment C7~5:1:1: 39 electrons cannot have multiplicity 1",
        ),
        (_settings(fragment=("Fe9:0:1",)), "fragment: no atom Fe9"),
        (
            _settings(fragment=("C7~1:0:1", "N3:0:1")),
            "fragment N3:0:1: shares atoms with another fragment",
        ),
    ],
)
def test_a_fragment_that_cannot_be_predicted_is_refused(glycine_model, settings, message):
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        _provider(_structure(), glycine_model, settings)


@pytest.mark.full
def test_the_form_factors_of_a_fragment_follow_the_hydrogen_atoms_bonded_to_it(glycine_model):
    """The H of the amine are columns of the fragment that holds N3: they change with it."""
    st = _structure()
    with_n = _provider(st, glycine_model, _settings(fragment=("N3:1:1",)))(Q)
    cell = _provider(st, glycine_model, _settings())(Q)
    for label in ("H4", "H5", "H6"):
        assert np.abs(with_n[:, find_atom(st, label)] - cell[:, find_atom(st, label)]).max() > 1e-3


def _ring(parts=()):
    """Half of a benzene ring about an inversion centre, P-1."""
    atoms = []
    for k, part in enumerate(parts or (0, 0, 0)):
        angle = np.radians(60.0 * k)
        atoms += [
            f"PART {part}",
            f"C{k + 1} 1 {0.5 + 1.39 * np.cos(angle) / 20:.6f} "
            f"{0.5 + 1.39 * np.sin(angle) / 20:.6f} 0.500000 11.0 0.02",
        ]
    return parse_shelx(
        "\n".join(
            [
                "TITL r",
                "CELL 0.71073 20 20 20 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT 1",
                "SFAC C",
                "UNIT 6",
                "FVAR 1",
                *atoms,
                "HKLF 4",
                "END",
            ]
        )
    )


@pytest.mark.parametrize(
    ("structure", "message"),
    [
        (_ring(), "unit=molecule: C1, C3 bond to symmetry copies"),
        (_ring((1, 2, 0)), "unit=molecule does not handle disorder"),
    ],
)
def test_unit_molecule_refuses_what_it_cannot_complete(glycine_model, structure, message):
    with pytest.raises(InputError, match=message):
        _provider(structure, glycine_model, _settings(unit="molecule"))


def test_unit_molecule_checks_the_electron_parity(glycine_model):
    with pytest.raises(InputError, match=re.escape("40 electrons cannot have multiplicity 2")):
        _provider(_structure(), glycine_model, _settings(unit="molecule", multiplicity=2))


@pytest.mark.full
def test_a_fragment_logs_the_experimental_notice_once_and_the_cell_does_not(glycine_model, caplog):
    import logging

    notice = (
        "the fragment setting is experimental: it is tested for consistency with the rest "
        "of the package only"
    )
    st = _structure()
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        _provider(st, glycine_model, _settings())
        assert not [r for r in caplog.records if r.levelno == logging.WARNING]
        _provider(st, glycine_model, _settings(fragment=("O1,O2,C10:-1:1",)))
        _provider(st, glycine_model, _settings(fragment=("O1,O2,C10:-1:1",)))
    assert [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING] == [notice]
