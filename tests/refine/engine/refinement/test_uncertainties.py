"""Standard uncertainties: the full matrix, the conjugate-gradient esd and the polar axis."""

import logging
import re
import shutil
import subprocess
from dataclasses import replace

import numpy as np
import pytest
import torch
from _alanine import INS, unit
from _alanine import hkl as _hkl
from _workspace import SHELXL_BIN, shelxl_gated
from helpers import DATA, block, iam_engine

from formfactory._cli.cli import main
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import SolventSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_hkl, read_shelx


def test_esd_matches_the_dense_normal_matrix(structure):
    hkl = _hkl(0.9)
    ff = iam_form_factors(structure)
    truth = Engine(
        RefinementProblem.of(structure, riding="translate"),
        unit(hkl),
        ff,
        device="cpu",
        precision="double",
    )
    fo2 = truth.fc2()
    rng = np.random.default_rng(1)
    sig = 0.02 * fo2 + 1e-3
    eng = Engine(
        RefinementProblem.of(structure, riding="translate"),
        Reflections(hkl, fo2 + rng.normal(size=len(fo2)) * sig, sig),
        ff,
        device="cpu",
        weight=(0.0, 0.0),
        precision="double",
        shelxl_friedel_esd=False,
    )
    eng.refine(macrocycles=1, iterations=100)
    eng.loss.refresh_weights()
    eng.preconditioner.update()

    def distance(x, u, occ):
        return torch.linalg.norm(x[0] - x[1])

    # dense J by autograd, one reflection at a time
    p = eng.parameters.p
    y = eng.kernel.kfc2(eng.parameters.unpack(), slice(0, eng.kernel.n_refl))
    jac = torch.stack([torch.autograd.grad(y[k], p, retain_graph=True)[0] for k in range(len(y))])
    a = jac.T @ (eng.loss.weights[:, None] * jac)
    q = distance(eng.parameters.positions(), None, None)
    gq = torch.autograd.grad(q, p)[0]
    dense = eng.loss.fit().goof * torch.sqrt(gq @ torch.linalg.solve(a, gq))
    assert eng.uncertainties.esd(distance) == pytest.approx(float(dense), rel=1e-4)


def test_full_matrix_uncertainties_match_the_conjugate_gradient_esd(glycine_engine):
    engine = glycine_engine
    engine.refine(macrocycles=1, iterations=10)
    su = engine.uncertainties.site_uncertainties()
    inv = torch.tensor(engine.parameters.structure.cell.inverse)
    for atom, axis in ((0, 0), (6, 2)):  # O1 x, C7 z
        cg = engine.uncertainties.esd(
            lambda x, u, o, a=atom, k=axis: (x @ inv)[a, k], max_parameters=0
        )
        assert abs(su["frac"][atom, axis] - cg) < 1e-3 * cg


@pytest.mark.full
def test_swat_esds_by_conjugate_gradients_are_converged_or_not_reported(caplog):
    """A twin takes CG for the esds at any size. With the step sizes of the parameters spread over
    two decades, which leaves the esds as they are, CG needs more than 40 iterations."""
    structure = read_shelx(DATA / "twin.ins")
    eng = Engine(
        RefinementProblem.of(structure, swat=True),
        read_hkl(DATA / "m08.hkl"),
        iam_form_factors(structure),
        device="cpu",
        precision="double",
        solvent=SolventSpec(bounds=False),
    )
    eng.refine(macrocycles=2, iterations=40)
    p, unc = eng.parameters, eng.uncertainties
    p.fold()
    p.scale = p.scale * 10.0 ** torch.empty_like(p.scale).uniform_(
        -1, 1, generator=torch.Generator().manual_seed(0)
    )
    full = unc.swat_esd(covariance=unc.parameter_covariance())
    caplog.clear()
    with caplog.at_level("WARNING"):
        assert unc.swat_esd(tol=1e-3, max_iter=40) == (None, None)
    assert [r.message.split(" of ")[0] for r in caplog.records] == [
        "no esd: conjugate gradients stopped at 40 iterations with a relative residual"
    ] * 2
    assert unc.swat_esd(tol=1e-3) == pytest.approx(full, rel=1e-4)


def test_polar_axis_uncertainties_remove_only_the_common_shift(tmp_path):
    """In P2_1 the origin floats along b: each atom's y esd is that of y - (weighted mean y)."""
    path = tmp_path / "p21.ins"
    path.write_text(
        INS.replace(
            "SYMM 0.5+X,0.5-Y,-Z\nSYMM -X,0.5+Y,0.5-Z\nSYMM 0.5-X,-Y,0.5+Z\n", "SYMM -X,0.5+Y,-Z\n"
        )
    )
    structure = read_shelx(path)
    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    truth = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu")
    fo2 = truth.fc2()
    sig = 0.02 * fo2 + 1e-3
    noise = np.random.default_rng(1).normal(size=len(fo2)) * sig
    eng = Engine(
        RefinementProblem.of(structure), Reflections(hkl, fo2 + noise, sig), ff, device="cpu"
    )
    eng.refine(macrocycles=2, iterations=100)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    su = eng.uncertainties.site_uncertainties()["frac"]
    inv = torch.tensor(eng.parameters.structure.cell.inverse)
    free = torch.as_tensor(eng.parameters.free)
    w = 1 / block(eng.parameters, "x", eng.parameters.scale)[:, 1] ** 2
    for atom in range(3):

        def relative(x, u, o, atom=atom):
            y = (x @ inv)[:, 1]
            return y[atom] - (w * y[free]).sum() / w.sum()

        def absolute(x, u, o, atom=atom):
            return (x @ inv)[atom, 1]

        assert su[atom, 1] == pytest.approx(eng.uncertainties.esd(relative), rel=1e-3)
        assert su[atom, 1] == pytest.approx(eng.uncertainties.esd(absolute), rel=1e-3)
        assert 0 < su[atom, 1] < 5 * su[atom, 0]


def test_polar_axis_covariance_is_finite_with_an_atom_on_the_twofold_axis(tmp_path):
    """A special-position atom leaves fixed parameters in the matrix: variances stay >= 0."""
    path = tmp_path / "p2.ins"
    ins = INS.replace(
        "SYMM 0.5+X,0.5-Y,-Z\nSYMM -X,0.5+Y,0.5-Z\nSYMM 0.5-X,-Y,0.5+Z\n", "SYMM -X,Y,-Z\n"
    )
    path.write_text(
        ins.replace(
            "0.726744  0.083786  0.624365  11.00000  0.01668  0.01708 =\n"
            "  0.01579  0.00149 -0.00066  0.00248",
            "0.000000  0.083786  0.000000  10.50000  0.01668  0.01708 =\n"
            "  0.01579  0.00000 -0.00066  0.00000",
        )
    )
    structure = read_shelx(path)
    hkl = _hkl(0.7)
    ff = iam_form_factors(structure)
    fo2 = Engine(RefinementProblem.of(structure), unit(hkl), ff, device="cpu").fc2()
    sig = 0.02 * fo2 + 1e-3
    noise = np.random.default_rng(1).normal(size=len(fo2)) * sig
    eng = Engine(
        RefinementProblem.of(structure), Reflections(hkl, fo2 + noise, sig), ff, device="cpu"
    )
    assert eng.parameters.special
    eng.refine(macrocycles=2, iterations=100)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    cov = eng.uncertainties.parameter_covariance()
    assert torch.isfinite(cov).all()
    assert (cov.diagonal() >= 0).all()
    su = eng.uncertainties.site_uncertainties()["frac"]
    inv = torch.tensor(eng.parameters.structure.cell.inverse)
    free = torch.as_tensor(eng.parameters.free)
    w = 1 / block(eng.parameters, "x", eng.parameters.scale)[:, 1] ** 2

    def relative(x, u, o):
        y = (x @ inv)[:, 1]
        return y[1] - (w * y[free]).sum() / w.sum()

    assert su[1, 1] == pytest.approx(eng.uncertainties.esd(relative), rel=1e-2)
    assert 0 < su[1, 1] < 5 * su[1, 0]


def test_held_positions_leave_no_floating_origin_and_finite_adp_esds(tmp_path):
    """With every coordinate held (``10 +``) only the ADPs refine: no origin direction is null."""
    path = tmp_path / "held.ins"
    lines = []
    for line in (DATA / "m.ins").read_text().splitlines():
        words = line.split()
        if words and re.fullmatch("[CNHO][0-9]+", words[0]):
            words[2:5] = [f"{float(x) + 10:.6f}" for x in words[2:5]]
            line = " ".join(words)
        lines.append(line)
    path.write_text("\n".join(lines) + "\n")
    eng = iam_engine(path, read_hkl(DATA / "m08.hkl"))
    eng.refine(macrocycles=1, iterations=5)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    assert eng.uncertainties.origin_null().shape == (eng.parameters.layout.n, 0)
    su = eng.uncertainties.site_uncertainties()["u_eq"]
    assert su[0] == pytest.approx(eng.uncertainties.esd(lambda x, u, o: u[0, :3].sum() / 3))
    assert (su[eng.parameters.aniso_idx] > 0).all()
    out = tmp_path / "run"
    main(
        [
            *("refine", "kinematical", str(path), str(DATA / "m08.hkl"), str(out)),
            *("--ff", "iam", "--device", "cpu", "--maps", "off"),
            *("--cycles", "1", "--iterations", "5", "--su-parameters", "10000"),
        ]
    )
    assert (out / "result.json").is_file()


def test_an_atom_the_data_do_not_see_is_undetermined_and_named(tmp_path, caplog):
    path = tmp_path / "m.ins"
    path.write_text(
        (DATA / "m.ins")
        .read_text()
        .replace(
            "O1  1    -0.168980    0.146798    0.106638    11.00000",
            "O1  1    -0.168980    0.146798    0.106638    10.00000",
        )
    )
    eng = iam_engine(path, read_hkl(DATA / "m08.hkl"), precision="double")
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    with caplog.at_level(logging.WARNING):
        su = eng.uncertainties.site_uncertainties()
    assert "O1 x" in caplog.text and "O1 U11" in caplog.text
    assert np.isnan(su["frac"][0]).all() and np.isnan(su["u_cif"][0]).all()
    assert np.isfinite(su["frac"][1:]).all() and (su["frac"][1:] > 0).all()
    assert np.isfinite(su["u_cif"][1:]).all()


def test_a_close_split_is_determined_in_single_precision(tmp_path, caplog):
    """O1 split into two halves 0.0024 A apart: a small eigenvalue, well above the rounding."""
    path = tmp_path / "m.ins"
    path.write_text(
        (DATA / "m.ins")
        .read_text()
        .replace(
            "O1  1    -0.168980    0.146798    0.106638    11.00000    0.00373    0.00741 =\n"
            "            0.00614   -0.00046    0.00288    0.00029\n",
            "PART 1\nO1  1    -0.168980    0.146698    0.106638    10.50000    0.00600\n"
            "PART 2\nO1B 1    -0.168980    0.146898    0.106638    10.50000    0.00600\nPART 0\n",
        )
    )
    covariances = []
    for precision in ("single", "double"):
        eng = iam_engine(path, read_hkl(DATA / "m08.hkl"), precision=precision)
        eng.loss.refresh_weights()
        eng.preconditioner.update()
        with caplog.at_level(logging.WARNING):
            covariances.append(eng.uncertainties.parameter_covariance())
    assert "not determined by the data" not in caplog.text
    single, double = (c.diagonal().sqrt() for c in covariances)
    assert torch.isfinite(single).all() and (single > 0).all()
    torch.testing.assert_close(single, double, rtol=5e-2, atol=0)


@shelxl_gated
def test_full_matrix_uncertainties_match_shelxl(tmp_path):
    """SHELXL refines glycine for 20 cycles and lists the esds of the atoms to five decimals."""
    (tmp_path / "g.ins").write_text((DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 20"))
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    subprocess.run([SHELXL_BIN, "g"], cwd=tmp_path, check=True, capture_output=True)
    eng = iam_engine(tmp_path / "g.ins", read_hkl(DATA / "m08.hkl"), precision="double")
    for _ in range(3):
        eng.refine(macrocycles=5, iterations=100)
    su = eng.uncertainties.site_uncertainties()
    lst = (tmp_path / "g.lst").read_text().splitlines()
    start = max(i for i, line in enumerate(lst) if line.startswith(" ATOM "))
    lst = lst[start : next(i for i in range(start, len(lst)) if "Final Structure Factor" in lst[i])]
    atoms = {
        a.label: i for i, a in enumerate(eng.parameters.structure.atoms) if a.aniso is not None
    }
    compared = 0
    for line, esd in zip(lst, lst[1:], strict=False):
        if line.split()[:1] and line.split()[0] in atoms:
            i, esd = atoms[line.split()[0]], np.array(esd.split(), dtype=float)
            np.testing.assert_allclose(su["frac"][i], esd[1:4], rtol=0.05, atol=1e-5)
            np.testing.assert_allclose(su["u_cif"][i], esd[5:11], rtol=0.05, atol=1e-5)
            compared += 1
    assert compared == len(atoms)


@pytest.mark.full
def test_friedel_pair_counts_once_in_the_esd_like_shelxl(structure):
    """Adding every Friedel opposite leaves the esds as they were, as in SHELXL (MERG 2)."""
    ff = iam_form_factors(structure)
    half = _hkl(0.7)
    half = half[np.all(half > 0, axis=1)]  # one orbit of 222, without its Friedel opposites
    hkl = np.concatenate([half, -half])
    truth = Engine(RefinementProblem.of(structure), unit(half), ff, device="cpu")
    fo2 = truth.fc2()
    sig = 0.02 * fo2 + 1e-3
    noise = np.random.default_rng(1).normal(size=len(fo2)) * sig

    def esd_x(hkl, fo2, sig, shelxl=True):
        eng = Engine(
            RefinementProblem.of(structure),
            Reflections(hkl, fo2, sig),
            ff,
            device="cpu",
            shelxl_friedel_esd=shelxl,
        )
        eng.refine(macrocycles=2, iterations=100)
        eng.loss.refresh_weights()
        eng.preconditioner.update()
        inv = torch.tensor(eng.parameters.structure.cell.inverse)
        return eng.uncertainties.esd(lambda x, u, o: (x @ inv)[0, 0])

    fo2 = fo2 + noise
    single = esd_x(half, fo2, sig)
    pairs = esd_x(hkl, np.tile(fo2, 2), np.tile(sig, 2))
    assert pairs == pytest.approx(single, rel=0.1)
    assert esd_x(hkl, np.tile(fo2, 2), np.tile(sig, 2), shelxl=False) == pytest.approx(
        pairs / np.sqrt(2), rel=1e-3
    )


def _reference_covariance(engine):
    engine.refine(macrocycles=1, iterations=10)
    engine.loss.refresh_weights()
    engine.preconditioner.update()
    return engine.uncertainties.parameter_covariance()


def test_propagate_matches_the_gradient_of_each_value(glycine_engine):
    engine = glycine_engine
    covariance = _reference_covariance(engine)
    params = engine.parameters

    def quantity(v):
        return params.unpack(v).x.reshape(-1)[:5]

    got = engine.uncertainties.propagate(quantity, covariance)
    p = params.p.detach().requires_grad_()
    expected = []
    for k in range(5):
        g = torch.autograd.grad(quantity(p)[k], p)[0].to(covariance.dtype)
        expected.append(float(torch.sqrt(g @ covariance @ g)))
    np.testing.assert_allclose(got.numpy(), expected, rtol=1e-6)


def test_propagate_in_chunks_of_rows_equals_one_pass(glycine_engine):
    engine = glycine_engine
    covariance = _reference_covariance(engine)
    params = engine.parameters

    def quantity(v):
        return params.unpack(v).x.reshape(-1)

    whole = engine.uncertainties.propagate(quantity, covariance, rows=10**6)
    assert quantity(params.p.detach()).numel() > 4
    chunked = engine.uncertainties.propagate(quantity, covariance, rows=4)
    assert chunked.shape == whole.shape
    torch.testing.assert_close(chunked, whole, rtol=0, atol=0)


def test_position_covariance_is_the_covariance_of_the_cartesian_coordinates(glycine_engine):
    engine = glycine_engine
    covariance = _reference_covariance(engine)
    params = engine.parameters
    got = engine.uncertainties.position_covariance(covariance)
    assert got.shape == (3 * len(params.structure.atoms),) * 2
    p = params.p.detach().requires_grad_()
    x = params.unpack(p).x.reshape(-1)
    grads = [
        torch.autograd.grad(x[k], p, retain_graph=True)[0].to(covariance.dtype) for k in range(7)
    ]
    expected = torch.stack([torch.stack([a @ covariance @ b for b in grads]) for a in grads])
    np.testing.assert_allclose(got[:7, :7].numpy(), expected.numpy(), rtol=1e-6, atol=1e-14)


def test_a_rotor_torsion_is_in_the_covariance_and_in_the_esd_of_its_hydrogens(glycine_engine):
    engine = glycine_engine
    covariance = _reference_covariance(engine)
    params = engine.parameters
    phi = params.layout["phi"]
    assert params.n_rotors == 1 and covariance[phi.start, phi.start] > 0
    hydrogens = [
        int(h) for h, g in zip(params.ride, params.ride_rotor.tolist(), strict=True) if g == 0
    ]
    assert len(hydrogens) == 3

    def jacobian(h):
        p, step = params.p.detach(), 1e-6
        columns = []
        for k in range(params.layout.n):
            e = torch.zeros_like(p)
            e[k] = step
            columns.append((params.unpack(p + e).x[h] - params.unpack(p - e).x[h]) / (2 * step))
        return torch.stack(columns, dim=1).to(covariance.dtype)

    without = covariance.clone()
    without[phi] = 0
    without[:, phi] = 0
    full = engine.uncertainties.position_covariance(covariance)
    held = engine.uncertainties.position_covariance(without)
    for h in hydrogens:
        j = jacobian(h)
        block_h = slice(3 * h, 3 * h + 3)
        atol = 1e-5 * float(full[block_h, block_h].diagonal().max())
        np.testing.assert_allclose(
            full[block_h, block_h].numpy(), (j @ covariance @ j.T).numpy(), rtol=1e-5, atol=atol
        )
        np.testing.assert_allclose(
            held[block_h, block_h].numpy(), (j @ without @ j.T).numpy(), rtol=1e-5, atol=atol
        )
        assert torch.trace(full[block_h, block_h]) > 1.01 * torch.trace(held[block_h, block_h])


def test_shift_over_su_is_the_shift_of_a_coordinate_over_its_standard_uncertainty(glycine_engine):
    engine = glycine_engine
    engine.refine(macrocycles=1, iterations=10)
    p = engine.parameters
    cov = engine.uncertainties.parameter_covariance()
    i = p.layout["x"].start + 4  # y of the second refined atom
    before = p.theta0 + p.scale * p.p.detach()
    before[i] -= 0.002
    ratio, index = engine.uncertainties.shift_over_su(before)
    assert index == i
    assert ratio == pytest.approx(0.002 / float(p.scale[i] * torch.sqrt(cov[i, i])), rel=1e-6)
    assert p.parameter_label(i) == f"{p.structure.atoms[p.free[1]].label} y"


def test_the_parameter_with_the_largest_shift_over_su_is_named_with_its_residue(glycine_engine):
    engine = glycine_engine
    engine.refine(macrocycles=1, iterations=10)
    p = engine.parameters
    atoms = tuple(
        replace(a, label="O", residue=f"HOH_{301 + k}") for k, a in enumerate(p.structure.atoms)
    )
    p.structure = replace(p.structure, atoms=atoms)
    before = p.theta0 + p.scale * p.p.detach()
    before[p.layout["x"].start + 4] -= 0.002
    _, index = engine.uncertainties.shift_over_su(before)
    assert p.parameter_label(index) == f"O_HOH_{301 + p.free[1]} y"


def test_shift_over_su_counts_only_coordinates_and_displacement_parameters(glycine_engine):
    engine = glycine_engine
    engine.refine(macrocycles=1, iterations=10)
    p = engine.parameters
    before = p.theta0 + p.scale * p.p.detach()
    before[p.layout["lk"]] += 1.0
    assert engine.uncertainties.shift_over_su(before)[0] == 0.0
    assert p.parameter_label(p.layout["lk"].start) == "lk 0"
