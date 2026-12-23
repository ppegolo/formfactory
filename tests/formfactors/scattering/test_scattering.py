"""Form-factor providers: tabulated evaluation, the ``unit="molecule"`` ML prediction unit and
its sharded sum."""

from __future__ import annotations

import numpy as np
import pytest
from _alanine import INS
from _workspace import L_MODEL, model_gated
from helpers import DATA, ELECTRON_SFAC, electron_sfac

from formfactory.core.errors import InputError
from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.structure.shelx import read_hkl, read_shelx


def _settings(**given):
    return Settings.resolve(**given)


def _structure():
    return read_shelx(DATA / "m.ins")


def test_unit_molecule_conserves_the_requested_charge(tiny_model):
    """Glycine as an isolated molecule: the Hirshfeld net charges sum to the requested charge."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    st = _structure()
    model = load_density_model(str(tiny_model), "cpu")
    hkl = read_hkl(DATA / "m08.hkl").hkl
    q = st.cell.q(hkl[:50])
    q_max = float(np.linalg.norm(q, axis=1).max()) + 0.05
    at_q = expansion_form_factors(
        st, model, q_max=q_max, settings=_settings(unit="molecule", charge=0, multiplicity=1)
    )
    numbers = np.array([a.atomic_number for a in st.atoms])
    f0 = at_q(np.zeros((1, 3)))[0].real  # f_A(0) = the electron count Hirshfeld gives atom A
    net_charge = float((numbers - f0).sum())
    # atomic-grid quadrature + lmax=12 truncation, not exact: ~0.01 e residual is expected
    assert abs(net_charge) < 2e-2


@pytest.mark.parametrize("partition", ["hirshfeld", "ri"])
@pytest.mark.full
def test_electron_form_factors_are_the_mott_bethe_conversion_of_the_xray_ones(
    tiny_model, partition
):
    import torch

    from formfactory.formfactors.scattering.iam import MOTT_BETHE
    from formfactory.formfactors.scattering.ml import (
        expansion_form_factors,
        expansion_parts,
        parts_form_factors,
    )
    from formfactory.model.model import load_density_model

    st = _structure()
    model = load_density_model(str(tiny_model), "cpu")
    hkl = read_hkl(DATA / "m08.hkl").hkl
    q = st.cell.q(hkl[:30])
    q_max = float(np.linalg.norm(q, axis=1).max()) + 0.05
    kwargs = dict(q_max=q_max)
    xray = expansion_form_factors(st, model, settings=_settings(partition=partition), **kwargs)(q)
    electron = expansion_form_factors(
        st, model, settings=_settings(radiation="electron", partition=partition), **kwargs
    )(q)
    numbers = np.array([a.atomic_number for a in st.atoms])
    s2 = (np.linalg.norm(q, axis=1) / (4 * np.pi)) ** 2
    expected = MOTT_BETHE * (numbers[None, :] - xray) / s2[:, None]
    np.testing.assert_allclose(electron, expected, rtol=1e-12)
    parts = expansion_parts(st, model, settings=_settings(partition=partition), **kwargs)
    on_device = parts_form_factors(
        parts, len(st.atoms), "electron", device="cpu", dtype=torch.complex64
    )(q)
    np.testing.assert_allclose(
        on_device.numpy(), electron, rtol=1e-4, atol=1e-4 * np.abs(electron).max()
    )


def _hydrogen_iodide(path, wavelength="0.0251"):
    """HI in a 10 Å cubic cell, written to ``path`` (``.ins`` and a three-reflection ``.hkl``)."""
    text = (
        "\n".join(
            [
                "TITL hi",
                f"CELL {wavelength} 10 10 10 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC H I",
                "UNIT 1 1",
                "FVAR 1.0",
                "I1 2 0.5 0.5 0.5 11.0 0.02",
                "H1 1 0.5 0.5 0.661 11.0 0.03",
                "HKLF 4",
                "END",
            ]
        )
        + "\n"
    )
    path.with_suffix(".ins").write_text(electron_sfac(text) if float(wavelength) < 0.1 else text)
    path.with_suffix(".hkl").write_text(
        "".join(
            "".join(f"{i:4d}" for i in hkl) + f"{10.0:8.2f}{1.0:8.2f}\n"
            for hkl in [(1, 0, 0), (0, 1, 1), (1, 1, 2), (0, 0, 0)]
        )
    )
    return read_shelx(path.with_suffix(".ins"))


def test_electron_form_factors_of_an_ecp_element_add_the_electron_core(tmp_path, tiny_model):
    """HI: the iodine column is the Mott–Bethe conversion, with the full nuclear charge, of the
    valence density plus the all-electron core, and hydrogen's is that of its density alone."""
    from formfactory.formfactors.scattering.ecp import core_form_factor
    from formfactory.formfactors.scattering.iam import mott_bethe
    from formfactory.formfactors.scattering.ml import expansion_parts, parts_form_factors
    from formfactory.model.model import load_density_model

    st = _hydrogen_iodide(tmp_path / "hi")
    model = load_density_model(str(tiny_model), "cpu")
    parts = expansion_parts(st, model, 2.0)
    q = st.cell.q(np.array([[1, 0, 0], [0, 1, 1], [1, 1, 2]]))
    norm = np.linalg.norm(q, axis=1)
    xray = parts_form_factors(parts, 2, "xray", device="cpu")(q).numpy()
    electron = parts_form_factors(parts, 2, "electron", device="cpu")(q).numpy()
    density = xray[:, 0] - core_form_factor(53, norm) + core_form_factor(53, norm, "electron")
    np.testing.assert_allclose(electron[:, 0], mott_bethe(53.0, density, norm), rtol=1e-12)
    np.testing.assert_allclose(electron[:, 1], mott_bethe(1.0, xray[:, 1], norm), rtol=1e-12)


@model_gated
def test_electron_form_factor_of_a_free_iodine_atom_follows_peng_at_low_angle(tmp_path):
    """The predicted neutral atom, its core added, against the Dirac-Fock atom of Peng (1999)."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    (tmp_path / "i.ins").write_text(
        electron_sfac(
            "\n".join(
                [
                    "TITL i",
                    "CELL 0.0251 15 15 15 90 90 90",
                    "LATT -1",
                    "SFAC I",
                    "UNIT 1",
                    "FVAR 1.0",
                    "I1 1 0.5 0.5 0.5 11.0 0.02",
                    "HKLF 4",
                    "END",
                ]
            )
        )
        + "\n"
    )
    model = load_density_model(str(L_MODEL), "cpu")
    at_q = expansion_form_factors(
        read_shelx(tmp_path / "i.ins"),
        model,
        q_max=3.2,
        settings=_settings(unit="molecule", charge=0, multiplicity=2),
    )
    s = np.linspace(0.05, 0.25, 9)
    f_e = at_q(np.stack([4 * np.pi * s, 0 * s, 0 * s], axis=1))[:, 0].real
    a, b = np.array(ELECTRON_SFAC["I"].split()[2:10], dtype=float).reshape(4, 2).T
    np.testing.assert_allclose(f_e, np.exp(-np.outer(s**2, b)) @ a, rtol=0.1)


def test_xray_form_factors_of_an_ecp_element_count_every_electron(tmp_path, tiny_model):
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    st = _hydrogen_iodide(tmp_path / "hi", wavelength="0.71073")
    model = load_density_model(str(tiny_model), "cpu")
    f0 = expansion_form_factors(st, model, 2.0)(np.zeros((1, 3)))[0].real
    assert abs(f0.sum() - 54.0) < 2e-2


def test_spherical_electron_form_factors_of_an_ecp_element_follow_mott_bethe(tmp_path):
    from formfactory.formfactors.scattering.iam import IT92, MOTT_BETHE

    st = _hydrogen_iodide(tmp_path / "hi")
    s = np.linspace(0.3, 1.2, 10)  # A^-1; below ~0.2 the four-Gaussian fits part ways
    q = np.stack([4 * np.pi * s, 0 * s, 0 * s], axis=1)
    f_e = iam_form_factors(st, anomalous=False)(q)[:, 0].real
    a, b, c = IT92[53]
    f_x = np.exp(-np.outer(s**2, b)) @ np.array(a) + c
    np.testing.assert_allclose(f_e, MOTT_BETHE * (53 - f_x) / s**2, rtol=0.03)


@pytest.mark.parametrize("unit", ["cell", "molecule"])
@pytest.mark.full
def test_every_hirshfeld_expansion_is_moved_to_the_host_when_it_is_built(
    tiny_model, monkeypatch, unit
):
    from formfactory.formfactors.partition.hirshfeld import HirshfeldExpansion
    from formfactory.formfactors.scattering.ml import expansion_parts
    from formfactory.model.model import load_density_model

    moved = []
    to_host = HirshfeldExpansion.to_host

    def record(self):
        moved.append(self)
        to_host(self)

    monkeypatch.setattr(HirshfeldExpansion, "to_host", record)
    model = load_density_model(str(tiny_model), "cpu")
    settings = _settings(unit=unit, charge=0, multiplicity=1)
    parts = expansion_parts(_structure(), model, 2.0, settings=settings)
    assert parts
    assert [id(part.expansion) for part in parts] == [id(expansion) for expansion in moved]


@pytest.mark.full
def test_sharded_expansion_form_factors_gather_to_the_unsharded_table(tiny_model):
    """Rank 0's share joined to rank 1's is the unsharded table, on either rank."""
    import torch

    from formfactory.core.device import Comm
    from formfactory.formfactors.scattering.ml import expansion_form_factors, expansion_parts
    from formfactory.model.model import load_density_model

    st = _structure()
    model = load_density_model(str(tiny_model), "cpu")
    hkl = read_hkl(DATA / "m08.hkl").hkl
    q = st.cell.q(hkl[:30])
    q_max = float(np.linalg.norm(q, axis=1).max()) + 0.05

    reference = expansion_form_factors(st, model, q_max)(q)
    other = []

    def hand_over(part):
        other.append(part)
        return part

    expansion_parts(st, model, q_max, dist=Comm(1, 2, gather=hand_over))
    assert len(other) == 1
    shard = Comm(0, 2, gather=lambda part: torch.cat([part, other[0]], dim=-1))
    joined = expansion_form_factors(st, model, q_max, dist=shard)(q)
    np.testing.assert_allclose(joined, reference, rtol=0, atol=1e-10)


def test_grid_stays_on_the_cpu_with_a_cpu_model(monkeypatch):
    """A model loaded on the CPU keeps the Hirshfeld grid sum there, GPU or not."""
    import torch

    from formfactory.formfactors.partition.hirshfeld import grid_device

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert grid_device("cpu") == "cpu"
    assert grid_device(None) == "cpu"
    assert grid_device("cuda") == "cuda"
    assert grid_device("cuda:1") == "cuda:1"


@pytest.mark.full
def test_a_configuration_of_bare_waters_only_leaves_the_rest_unchanged(tmp_path, tiny_model):
    """Two alternative hydrogen-less waters (PART 1/2) next to glycine: the second
    configuration has nothing to predict, the waters are neutral spherical O, and glycine's
    form factors are those of the structure without them."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    waters = (
        "PART 1\nO1W 1 0.20 0.25 0.30 10.5 0.03\nPART 2\nO2W 1 0.21 0.25 0.31 10.5 0.03\nPART 0\n"
    )
    text = (DATA / "m.ins").read_text().replace("HKLF", waters + "HKLF", 1)
    (tmp_path / "w.ins").write_text(text)
    st, ref = read_shelx(tmp_path / "w.ins"), _structure()
    model = load_density_model(str(tiny_model), "cpu")
    q = np.array([[0.3, 0.1, 0.2], [1.0, 0.5, 0.0]])
    f = expansion_form_factors(st, model, q_max=1.2)(q)
    assert len(model.charge_shifts) == 1
    f_ref = expansion_form_factors(ref, model, q_max=1.2)(q)
    n = len(ref.atoms)
    np.testing.assert_allclose(f[:, :n], f_ref, rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(f[:, n:], iam_form_factors(st, anomalous=False)(q)[:, n:])


def test_the_spherical_atom_spline_and_the_ecp_core_follow_the_exact_form_factor():
    from formfactory.formfactors.scattering.ecp import (
        core_form_factor,
        spherical_atom_form_factor,
        spherical_atom_spline,
    )
    from formfactory.formfactors.scattering.iam import it92_form_factor

    q = np.random.default_rng(0).uniform(0.0, 7.9, 300)
    for z in (1, 8, 53):
        exact = spherical_atom_form_factor(z, q)
        np.testing.assert_allclose(spherical_atom_spline(z, q.max())(q), exact, rtol=0, atol=1e-9)
    np.testing.assert_allclose(
        core_form_factor(53, q), it92_form_factor(53, q) - exact, rtol=0, atol=1e-9
    )


@model_gated
def test_lanthanide_density_keeps_the_def2_ecp_core(tmp_path):
    """GdCl3, isolated: the model's Gd is valence-only with def2's 28-electron core, so the
    charge projection hardly moves the density and, with the core added back, f_Gd(0) is the
    Hirshfeld electron count of a Gd ion (a 0-electron core would shift by 28 and give ~37)."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    cl = [
        f"CL{k} 2 {0.5 + 0.17 * np.cos(t):.6f} {0.5 + 0.17 * np.sin(t):.6f} 0.5 11.0 0.02"
        for k, t in enumerate(np.radians([0, 120, 240]))
    ]
    (tmp_path / "g.ins").write_text(
        "\n".join(
            [
                "TITL gdcl3",
                "CELL 0.71073 15 15 15 90 90 90",
                "LATT -1",
                "SFAC GD CL",
                "UNIT 1 3",
                "FVAR 1.0",
                "GD1 1 0.5 0.5 0.5 11.0 0.02",
                *cl,
                "HKLF 4",
                "END",
            ]
        )
        + "\n"
    )
    model = load_density_model(str(L_MODEL), "cpu")
    at_q = expansion_form_factors(
        read_shelx(tmp_path / "g.ins"),
        model,
        q_max=1.0,
        settings=_settings(unit="molecule", charge=0, multiplicity=8),
    )
    f0 = at_q(np.zeros((1, 3)))[0].real
    assert abs(model.charge_shifts[-1]["shift"]) < 0.5
    assert 62.0 < f0[0] < 64.0
    assert abs(f0.sum() - (64 + 3 * 17)) < 5e-2


def test_explicit_sfac_coefficients_override_the_xray_table(tmp_path):
    """Electron (Peng) tables arrive as SFAC coefficients and must be used as given."""
    peng = "SFAC C 0.136 0.373 0.548 3.281 1.227 13.046 0.597 41.02 0 0 0 0 0.77 12.01\n"
    ins = INS.replace("SFAC C H N O\n", peng + "SFAC H N O\n")
    path = tmp_path / "e.ins"
    path.write_text(ins)
    structure = read_shelx(path)
    a, b, c = structure.sfac_coefficients["C"]
    q = np.array([[0.0, 0.0, 0.0], [0.0, 0.0, 4 * np.pi * 0.5]])  # s = 0, 0.5 1/Å
    f = iam_form_factors(structure)(q)[:, 2]  # C1
    assert f[0].real == pytest.approx(0.136 + 0.548 + 1.227 + 0.597)
    assert f[1].real == pytest.approx(float(a @ np.exp(-b * 0.25) + c))
    assert iam_form_factors(structure)(q)[0, 0].real == pytest.approx(8.0, abs=0.01)  # O: X-ray


def test_electron_data_need_the_coefficients_on_the_sfac_cards(tmp_path):
    text = (DATA / "m.ins").read_text().replace("CELL    0.7107", "CELL    0.02508")
    cards = f"{ELECTRON_SFAC['O']}\nSFAC N\n{ELECTRON_SFAC['C']}\nSFAC H"
    text = text.replace("SFAC  O  N  C  H", cards)
    (tmp_path / "m.ins").write_text(text)
    with pytest.raises(
        InputError,
        match=r"^electron data need the scattering-factor coefficients "
        r"of H, N on the SFAC cards .*Peng, Micron 30, 625 \(1999\), Table 3$",
    ):
        iam_form_factors(read_shelx(tmp_path / "m.ins"))


def test_plain_sfac_card_with_many_elements_is_not_a_coefficient_card(tmp_path):
    text = (
        "TITL t\nCELL 1.0 10 10 10 90 90 90\nZERR 1 0 0 0 0 0 0\nLATT -1\n"
        "SFAC S O N C H I Cl P F\nUNIT 1 1 1 1 1 1 1 1 1\nFVAR 1.0\n"
        "C1 4 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    path = tmp_path / "m.ins"
    path.write_text(text)
    assert read_shelx(path).sfac_coefficients == {}


def test_the_it92_table_covers_h_to_cf_and_each_form_factor_starts_at_z():
    from formfactory.formfactors.scattering.iam import IT92, it92_form_factor

    assert sorted(IT92) == list(range(1, 99))
    for z in IT92:
        assert it92_form_factor(z, np.zeros(1))[0] == pytest.approx(z, abs=0.1), z


@pytest.mark.parametrize(
    ("z", "a", "b", "c"),
    [
        (
            1,
            (0.493002, 0.322912, 0.140191, 0.04081),
            (10.5109, 26.1257, 3.14236, 57.7997),
            0.003038,
        ),
        (6, (2.31, 1.02, 1.5886, 0.865), (20.8439, 10.2075, 0.5687, 51.6512), 0.2156),
        (8, (3.0485, 2.2868, 1.5463, 0.867), (13.2771, 5.7011, 0.3239, 32.9089), 0.2508),
        (26, (11.7695, 7.3573, 3.5222, 2.3045), (4.7611, 0.3072, 15.3535, 76.8805), 1.0369),
        (53, (20.1472, 18.9949, 7.5138, 2.2735), (4.347, 0.3814, 27.766, 66.8776), 4.0712),
        (98, (36.9185, 25.1995, 18.3317, 4.24391), (0.437533, 3.00775, 12.4044, 83.7881), 13.2674),
    ],
)
def test_the_it92_coefficients_are_those_of_international_tables(z, a, b, c):
    from formfactory.formfactors.scattering.iam import IT92

    assert IT92[z] == (a, b, c)


def test_ecp_core_of_28_is_restored():
    from formfactory.formfactors.scattering.ecp import core_form_factor, spherical_atom_form_factor
    from formfactory.model.basis import n_core

    # our free I and Ce-Lu are valence-only (def2 ECP, 28 core electrons); the core goes back in
    for z in (53, 58, 64, 71):
        assert n_core(z) == 28
        valence = np.real(spherical_atom_form_factor(z, np.zeros(1)))[0]
        assert valence == pytest.approx(z - 28, abs=1e-3)
        assert core_form_factor(z, np.zeros(1))[0] == pytest.approx(28, abs=0.05)
    assert n_core(35) == 0


@pytest.mark.parametrize("z", [37, 53, 55, 64, 71, 80, 86])
def test_the_electron_core_holds_its_electrons_and_the_atom_scatters_monotonically(z):
    """The core of the all-electron atom integrates to n_core, and with the valence free atom it
    gives a positive electron form factor that decreases with angle from the lowest angles on."""
    from formfactory.formfactors.scattering.ecp import core_form_factor, spherical_atom_form_factor
    from formfactory.formfactors.scattering.iam import mott_bethe
    from formfactory.model.basis import n_core

    assert core_form_factor(z, np.zeros(1), "electron")[0] == pytest.approx(n_core(z), abs=1e-6)
    q = 4 * np.pi * np.linspace(0.02, 2.0, 397)
    density = spherical_atom_form_factor(z, q) + core_form_factor(z, q, "electron")
    f_e = mott_bethe(float(z), density, q)
    assert f_e.min() > 0
    assert np.all(np.diff(f_e) < 0)


def test_the_spherical_iodine_atom_with_its_electron_core_follows_peng():
    from formfactory.formfactors.scattering.ecp import core_form_factor, spherical_atom_form_factor
    from formfactory.formfactors.scattering.iam import mott_bethe

    s = np.linspace(0.01, 0.25, 49)
    q = 4 * np.pi * s
    density = spherical_atom_form_factor(53, q) + core_form_factor(53, q, "electron")
    f_e = mott_bethe(53.0, density, q)
    a, b = np.array(ELECTRON_SFAC["I"].split()[2:10], dtype=float).reshape(4, 2).T
    np.testing.assert_allclose(f_e, np.exp(-np.outer(s**2, b)) @ a, rtol=0.01)


def test_mott_bethe_follows_the_peng_formula_and_its_atomic_unit_form():
    from formfactory.formfactors.scattering.iam import MOTT_BETHE, mott_bethe
    from formfactory.structure.constants import BOHR

    z = 8.0
    s = np.linspace(0.2, 1.5, 7)
    f_x = z * np.exp(-3.0 * s**2)
    q_norm = 4 * np.pi * s
    # 4π (Z - f_x) / q² with q in bohr⁻¹, times MOTT_BETHE · 4π a₀² for Å
    atomic = 4 * np.pi * (z - f_x) / (q_norm * BOHR) ** 2 * (MOTT_BETHE * 4 * np.pi * BOHR**2)
    np.testing.assert_allclose(mott_bethe(z, f_x, q_norm), atomic, rtol=1e-13)
    np.testing.assert_allclose(
        mott_bethe(z, f_x, q_norm), MOTT_BETHE * (z - f_x) / s**2, rtol=1e-14
    )
    columns = mott_bethe(np.array([z, 6.0]), np.stack([f_x, f_x], axis=1), q_norm)
    np.testing.assert_allclose(columns[:, 0], mott_bethe(z, f_x, q_norm), rtol=1e-14)
    np.testing.assert_allclose(columns[:, 1], MOTT_BETHE * (6.0 - f_x) / s**2, rtol=1e-14)
    assert np.isnan(mott_bethe(z, f_x[:1], np.zeros(1))).all()


def test_electron_factors_follow_mott_bethe(tmp_path):
    from formfactory.formfactors.scattering.iam import IT92, MOTT_BETHE
    from formfactory.structure.structure import ATOMIC_NUMBERS

    (tmp_path / "m.ins").write_text(
        electron_sfac((DATA / "m.ins").read_text()).replace("CELL    0.7107", "CELL    0.02508")
    )
    st = read_shelx(tmp_path / "m.ins")
    assert st.wavelength < 0.1
    peng = iam_form_factors(st)
    s = np.linspace(0.3, 1.2, 10)  # A^-1; below ~0.2 the four-Gaussian fits part ways
    q = np.stack([4 * np.pi * s, 0 * s, 0 * s], axis=1)
    fe_engine = peng.by_type(q).real
    kinds = sorted({a.element.upper() for a in st.atoms})
    for k, el in enumerate(kinds):
        if el == "H":  # IT92 H is the contracted bonded (SDS) atom, Peng's the free atom
            continue
        z = ATOMIC_NUMBERS[el]
        a, b, c = IT92[z]
        fx = np.exp(-np.outer(s**2, b)) @ np.array(a) + c
        expected = MOTT_BETHE * (z - fx) / s**2
        np.testing.assert_allclose(fe_engine[:, k], expected, rtol=0.03, err_msg=el)
    # and has no dispersion
    assert np.allclose(peng.by_type(q).imag, 0)


@pytest.mark.parametrize(
    ("wavelength", "radiation"),
    [("0.7107", "auto"), ("0.0251", "auto"), ("0.7107", "electron"), ("0.0251", "xray")],
)
def test_a_bare_water_oxygen_has_no_aspherical_term(tmp_path, tiny_model, wavelength, radiation):
    """ML minus IAM is zero for a hydrogen-less water, X-ray (IT92) and electron (SFAC), with the
    radiation from the wavelength or from the settings."""
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.model.model import load_density_model

    electron = radiation == "electron" or (radiation == "auto" and wavelength == "0.0251")
    water = "O1W 1 0.20 0.25 0.30 10.5 0.03\n"
    text = (DATA / "m.ins").read_text().replace("HKLF", water + "HKLF", 1)
    text = electron_sfac(text) if electron else text
    (tmp_path / "w.ins").write_text(text.replace("0.7107", wavelength, 1))
    st = read_shelx(tmp_path / "w.ins")
    assert (st.wavelength < 0.1) is (wavelength == "0.0251")
    model = load_density_model(str(tiny_model), "cpu")
    q = np.random.default_rng(0).uniform(-1.5, 1.5, (20, 3))
    ml = expansion_form_factors(st, model, 3.0, settings=_settings(radiation=radiation))(q)[:, -1]
    iam = iam_form_factors(st, anomalous=False, radiation=radiation)(q)[:, -1]
    np.testing.assert_allclose(ml, iam, rtol=0, atol=1e-12)


def test_dispersion_reads_a_plain_sfac_card_of_any_length(tmp_path):
    elements = "C H N O S P F Cl Br I Na K Fe Zn"
    text = (
        "TITL t\nCELL 1.0 10 10 10 90 90 90\nZERR 1 0 0 0 0 0 0\nLATT -1\n"
        f"SFAC {elements}\nUNIT {' '.join('1' for _ in elements.split())}\n"
        "DISP $Fe -1.1 3.2 0\nFVAR 1.0\nFE1 13 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    path = tmp_path / "m.ins"
    path.write_text(text)
    assert read_shelx(path).dispersion == {"FE": -1.1 + 3.2j}


def test_an_sfac_card_with_fewer_than_nine_coefficients_is_not_a_coefficient_card(tmp_path):
    text = (
        "TITL t\nCELL 1.0 10 10 10 90 90 90\nZERR 1 0 0 0 0 0 0\nLATT -1\n"
        "SFAC C 1 2 3 4 5 6 7 8\nUNIT 1\nFVAR 1.0\nC1 1 0.1 0.2 0.3 11.0 0.05\nHKLF 4\nEND\n"
    )
    path = tmp_path / "m.ins"
    path.write_text(text)
    assert read_shelx(path).sfac_coefficients == {}


def test_the_spherical_atoms_are_tabulated_per_element_not_per_atom(tmp_path, monkeypatch):
    import torch

    from formfactory.formfactors.scattering.iam import _IamFormFactors
    from formfactory.formfactors.scattering.ml import _SphericalAtoms

    water = "O1W 1 0.20 0.25 0.30 10.5 0.03\nO2W 1 0.40 0.15 0.30 10.5 0.03\n"
    (tmp_path / "w.ins").write_text((DATA / "m.ins").read_text().replace("HKLF", water + "HKLF", 1))
    st = read_shelx(tmp_path / "w.ins")
    columns = [len(st.atoms) - 2, len(st.atoms) - 1]
    q = np.random.default_rng(0).uniform(-1.5, 1.5, (20, 3))
    expected = iam_form_factors(st, anomalous=False)(q)[:, columns]

    def refuse(self, q):
        raise AssertionError("a form factor per atom was built")

    monkeypatch.setattr(_IamFormFactors, "__call__", refuse)
    got = _SphericalAtoms(st, columns, "xray").evaluator("cpu", torch.complex128)(q)
    np.testing.assert_array_equal(got.numpy(), expected)


@pytest.mark.full
def test_a_rank_without_atoms_of_its_own_still_joins_the_table(tiny_model):
    """With more ranks than atoms the last ranks hold no atom; the joined table is unchanged."""
    import torch

    from formfactory.core.device import Comm
    from formfactory.formfactors.scattering.ml import expansion_form_factors, expansion_parts
    from formfactory.model.model import load_density_model

    st = _structure()
    model = load_density_model(str(tiny_model), "cpu")
    q = st.cell.q(read_hkl(DATA / "m08.hkl").hkl[:20])
    q_max = float(np.linalg.norm(q, axis=1).max()) + 0.05
    reference = expansion_form_factors(st, model, q_max)(q)
    world = len(st.atoms) + 2
    others = []
    for rank in range(1, world):
        expansion_parts(
            st,
            model,
            q_max,
            dist=Comm(rank, world, gather=lambda part: (others.append(part), part)[1]),
        )
    shard = Comm(0, world, gather=lambda part: torch.cat([part, *others], dim=-1))
    joined = expansion_form_factors(st, model, q_max, dist=shard)(q)
    np.testing.assert_allclose(joined, reference, rtol=0, atol=1e-10)


def test_a_water_is_counted_bare_by_the_first_configuration_that_holds_it(tmp_path):
    """O1W has its H in PART 1 only: the first configuration tabulates it with the H, so it is
    not a spherical water, although it is bare in the second, where C9W replaces the H."""
    from formfactory.formfactors.scattering.ml import spherical_waters

    water = (
        "O1W 1 0.20 0.25 0.30 11.0 0.03\nPART 1\nH1W 4 0.3887 0.25 0.30 10.5 0.04\n"
        "PART 2\nC9W 3 0.5932 0.25 0.30 10.5 0.03\nPART 0\n"
    )
    (tmp_path / "w.ins").write_text((DATA / "m.ins").read_text().replace("HKLF", water + "HKLF", 1))
    assert spherical_waters(read_shelx(tmp_path / "w.ins"), _settings()) == 0


@pytest.mark.full
def test_the_waters_without_hydrogens_are_counted_and_logged(tmp_path, tiny_model, caplog):
    import json
    import logging
    import shutil

    from formfactory._cli.cli import main
    from formfactory.formfactors.scattering.ml import expansion_form_factors, spherical_waters
    from formfactory.model.model import load_density_model

    water = "O1W 1 0.20 0.25 0.30 10.5 0.03\n"
    (tmp_path / "w.ins").write_text((DATA / "m.ins").read_text().replace("HKLF", water + "HKLF", 1))
    st = read_shelx(tmp_path / "w.ins")
    assert spherical_waters(st, _settings()) == 1
    assert spherical_waters(read_shelx(DATA / "m.ins"), _settings()) == 0
    model = load_density_model(str(tiny_model), "cpu")
    with caplog.at_level(logging.INFO, logger="formfactory.formfactors.scattering.ml"):
        expansion_form_factors(st, model, 3.0)
    assert "1 water O without hydrogens scatter as spherical atoms" in caplog.text
    shutil.copy(DATA / "m08.hkl", tmp_path / "w.hkl")
    main(["fab", str(tmp_path / "w"), "--model", str(tiny_model), "--device", "cpu"])
    assert json.loads((tmp_path / "w.fab.json").read_text())["spherical_waters"] == 1


def _ri_parts(tiny_model):
    from formfactory.formfactors.scattering.ml import expansion_parts
    from formfactory.model.model import load_density_model

    model = load_density_model(str(tiny_model), "cpu")
    return expansion_parts(_structure(), model, 2.0, settings=_settings(partition="ri"))


def test_electron_form_factors_at_q_zero_are_refused(tiny_model):
    from formfactory.formfactors.scattering.ml import parts_form_factors

    n_atoms = len(_structure().atoms)
    at_q = parts_form_factors(_ri_parts(tiny_model), n_atoms, "electron", device="cpu")
    assert at_q(np.array([[0.5, 0.0, 0.0]])).isfinite().all()
    with pytest.raises(InputError, match=r"^electron form factors are not defined at q = 0"):
        at_q(np.array([[0.5, 0.0, 0.0], [0.0, 0.0, 0.0]]))
    xray = parts_form_factors(_ri_parts(tiny_model), n_atoms, "xray", device="cpu")
    assert float(xray(np.zeros((1, 3))).real.sum()) == pytest.approx(40, rel=1e-6)


@pytest.mark.parametrize("radiation", ["auto", "neutron"])
def test_the_ml_form_factors_refuse_a_radiation_that_is_not_resolved(tiny_model, radiation):
    from formfactory.formfactors.scattering.ml import parts_form_factors

    with pytest.raises(ValueError, match=f"^radiation '{radiation}' is not 'xray' or 'electron'"):
        parts_form_factors(_ri_parts(tiny_model), len(_structure().atoms), radiation)


def test_the_ml_form_factors_refuse_parts_that_leave_an_atom_out(tiny_model):
    from formfactory.formfactors.scattering.ml import parts_form_factors

    n_atoms = len(_structure().atoms)
    with pytest.raises(
        ValueError, match=rf"^the parts hold no form factor for atoms \[{n_atoms}\]$"
    ):
        parts_form_factors(_ri_parts(tiny_model), n_atoms + 1, "xray", device="cpu")


def test_auto_radiation_follows_the_wavelength_and_an_unknown_one_is_refused(tmp_path):
    from formfactory.formfactors.scattering.iam import electron_radiation

    electron = _hydrogen_iodide(tmp_path / "e")
    xray = _hydrogen_iodide(tmp_path / "x", wavelength="0.71073")
    assert electron_radiation(electron, "auto") and not electron_radiation(xray, "auto")
    q = np.array([[2.0, 0.0, 0.0]])
    np.testing.assert_array_equal(
        iam_form_factors(electron, radiation="auto")(q),
        iam_form_factors(electron, radiation="electron")(q),
    )
    with pytest.raises(InputError, match=r"^radiation 'neutron' is not 'xray', 'electron' or "):
        iam_form_factors(xray, radiation="neutron")


def test_an_element_without_scattering_factor_coefficients_is_an_input_error(tmp_path):
    path = tmp_path / "es.ins"
    path.write_text(
        "\n".join(
            [
                "TITL es",
                "CELL 0.71073 10 10 10 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC H ES",
                "UNIT 1 1",
                "FVAR 1.0",
                "ES1 2 0.5 0.5 0.5 11.0 0.02",
                "H1 1 0.5 0.5 0.661 11.0 0.03",
                "HKLF 4",
                "END",
            ]
        )
        + "\n"
    )
    with pytest.raises(InputError, match=r"^no scattering factor for ES: the International Tables"):
        iam_form_factors(read_shelx(path))
