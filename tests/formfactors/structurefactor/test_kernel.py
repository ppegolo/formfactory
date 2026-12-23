"""Structure factors and their gradients: the symmetry-image sum, the precisions and the form-factor
table storage."""

import logging
import os

import numpy as np
import pytest
import torch
from _alanine import INS, unit
from _alanine import hkl as _hkl
from helpers import block

import formfactory.formfactors.structurefactor.table as table_module
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.structurefactor.table import FormFactorTable
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.engine.refinement.specs import TableSpec
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import read_shelx
from formfactory.structure.structure import occupancies


def _direct_fc2(structure, hkl):
    """|F|^2 by summing every image at its own position, with the rotated U."""
    from formfactory.structure.cell import adp_cif_to_cartesian

    cell = structure.cell
    q = cell.q(hkl)
    ff = iam_form_factors(structure)(q)
    uiso_parent = None
    occupancy = occupancies(structure, {})
    F = np.zeros(len(hkl), dtype=complex)
    for i, a in enumerate(structure.atoms):
        if a.aniso is not None:
            u = adp_cif_to_cartesian(a.aniso, cell)
            uiso_parent = np.trace(u) / 3
        elif a.uiso < 0:
            u = np.eye(3) * (-a.uiso) * uiso_parent
        else:
            u = np.eye(3) * a.uiso
            uiso_parent = a.uiso
        for rot, trans in structure.operations:
            frac = rot @ a.frac + trans
            r = frac @ cell
            rc = np.linalg.inv(cell) @ rot.T @ cell  # row-vector Cartesian rotation
            u_img = rc.T @ u @ rc
            dw = np.exp(-0.5 * np.einsum("ni,ij,nj->n", q, u_img, q))
            F += occupancy[i] * ff[:, i] * dw * np.exp(1j * q @ r)
    return np.abs(F) ** 2


def test_structure_factors_match_a_direct_sum_over_images(structure):
    hkl = _hkl()
    data = unit(hkl)
    eng = Engine(
        RefinementProblem.of(structure),
        data,
        iam_form_factors(structure),
        device="cpu",
        precision="double",
    )
    engine = eng.fc2()
    # complex64 table: systematic absences come out at ~1e-8 instead of 0
    np.testing.assert_allclose(engine, _direct_fc2(structure, hkl), rtol=2e-6, atol=1e-6)


def test_reduced_precisions_match_double_with_gradients(structure):
    hkl = _hkl(0.5)
    data = unit(hkl)
    ff = iam_form_factors(structure)
    out = {}
    for precision in ("double", "mixed", "single"):
        eng = Engine(RefinementProblem.of(structure), data, ff, device="cpu", precision=precision)
        with torch.no_grad():
            # far from the origin: large q.x before the reduction
            block(eng.parameters, "x", eng.parameters.theta0).add_(40.0)
        model = eng.parameters.unpack()
        x = model.x.detach().requires_grad_()
        fc2 = torch.cat(
            [eng.kernel.fc2(model._replace(x=x), slice(s, s + 50)) for s in range(0, len(hkl), 50)]
        )
        (grad,) = torch.autograd.grad((fc2 * torch.linspace(0.5, 1.5, len(fc2))).sum(), x)
        out[precision] = (fc2.detach().numpy(), grad.numpy())
    a, ga = out["double"]
    for precision in ("mixed", "single"):
        b, gb = out[precision]
        np.testing.assert_allclose(b, a, rtol=1e-4, atol=1e-4 * a.max(), err_msg=precision)
        np.testing.assert_allclose(
            gb, ga, rtol=1e-3, atol=1e-4 * np.abs(ga).max(), err_msg=precision
        )


def test_tabulated_form_factors_match_the_function_they_came_from(structure, tmp_path):
    from formfactory.tables.read import table_form_factors, table_labels
    from formfactory.tables.tsc import write_tsc

    hkl = _hkl()
    ff = iam_form_factors(structure)
    rots = structure.operations.point_group
    images = np.unique(np.concatenate([hkl @ r for r in rots]), axis=0)
    path = tmp_path / "t.tscb"
    write_tsc(
        path,
        images,
        iam_form_factors(structure, anomalous=False)(structure.cell.q(images)),
        table_labels(structure),
        binary=True,
    )
    data = unit(hkl)
    direct = Engine(RefinementProblem.of(structure), data, ff, device="cpu")
    table = Engine(
        RefinementProblem.of(structure), data, table_form_factors(path, structure), device="cpu"
    )
    np.testing.assert_allclose(table.fc2(), direct.fc2(), rtol=1e-6, atol=1e-6)


def test_complex_fc_streamed_blocks_match_the_whole_table(structure):
    hkl = _hkl()
    data = unit(hkl)
    ff = iam_form_factors(structure)

    def per_atom(q):
        return ff(q)[..., ff.atom_types]

    eng = Engine(
        RefinementProblem.of(structure),
        data,
        ff,
        device="cpu",
        chunk=7,
        table=TableSpec(dtype="float64"),
    )
    sums = eng.kernel.structure_factors
    whole = sums.complex_fc(per_atom, table_dtype="float64")
    row_bytes = sums.n_ops * len(structure.atoms) * 8
    streamed = sums.complex_fc(per_atom, table_dtype="float64", stream_bytes=2 * 7 * row_bytes)
    np.testing.assert_array_equal(streamed, whole)


def test_streamed_blocks_of_a_cell_without_symmetry_bound_the_providers_output(tmp_path):
    path = tmp_path / "p1.ins"
    path.write_text(
        "".join(line for line in INS.splitlines(keepends=True) if not line.startswith("SYMM"))
    )
    st = read_shelx(path)
    hkl = _hkl()
    ff = iam_form_factors(st)
    eng = Engine(
        RefinementProblem.of(st),
        unit(hkl),
        ff,
        device="cpu",
        chunk=7,
        table=TableSpec(dtype="float64"),
    )
    sums = eng.kernel.structure_factors
    assert sums.n_ops == 1
    calls = []

    def per_atom(q):
        calls.append(len(q))
        return ff(q)[..., ff.atom_types]

    nbytes = 2 * 7 * len(st.atoms) * 8
    streamed = sums.complex_fc(per_atom, table_dtype="float64", stream_bytes=nbytes)
    assert max(calls) * len(st.atoms) * 16 <= nbytes
    np.testing.assert_array_equal(streamed, sums.complex_fc(per_atom, table_dtype="float64"))


def test_a_table_subset_holds_the_columns_of_the_atoms_asked_for(structure):
    hkl = _hkl(0.7)
    iam = iam_form_factors(structure)
    data = Reflections(hkl, np.linspace(1.0, 50.0, len(hkl)), np.ones(len(hkl)))
    table = Engine(
        RefinementProblem.of(structure), data, lambda q: iam(q), device="cpu"
    ).kernel.table
    for atoms in (torch.tensor([0, 1]), torch.tensor([2])):
        re, im = table.subset(atoms)
        np.testing.assert_array_equal(re.numpy(), table.re[..., atoms].numpy())
        np.testing.assert_array_equal(im.numpy(), table.im[..., atoms].numpy())


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "cuda",
            marks=[
                pytest.mark.full,
                pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU"),
            ],
        ),
    ],
)
@pytest.mark.full
def test_a_table_split_over_several_places_gives_the_same_fc_gradients_and_rows(
    structure, device, tmp_path, monkeypatch
):
    hkl = _hkl(0.7)
    iam = iam_form_factors(structure)
    data = Reflections(hkl, np.linspace(1.0, 50.0, len(hkl)), np.ones(len(hkl)))
    scratch = tmp_path / "scratch"
    scratch.mkdir()
    n = len(hkl)
    cut = (n // 3 + 1, 2 * n // 3 + 2)  # not multiples of the chunk
    out = {}
    for split in (False, True):
        if split:
            monkeypatch.setattr(
                FormFactorTable,
                "_plan",
                lambda self, n_refl, row_bytes: [
                    ("gpu", cut[0]),
                    ("host", cut[1] - cut[0]),
                    ("disk", n_refl - cut[1]),
                ],
            )
        eng = Engine(
            RefinementProblem.of(structure),
            data,
            lambda q: iam(q),
            device=device,
            chunk=7,
            table=TableSpec(dir=scratch),
        )
        table = eng.kernel.table
        assert table.location == (
            "gpu+host+disk" if split else "gpu" if device == "cuda" else "host"
        )
        eng.loss.refresh_weights()
        eng.loss.objective()
        index = torch.cat(
            [torch.arange(n - 5, n), torch.arange(cut[0] - 3, cut[1] + 3), torch.arange(0, 4)]
        ).to(device)
        consecutive = [table.rows(slice(i, i + 9)) for i in range(0, n, 9)]
        out[split] = [
            eng.kernel.structure_factors.complex_fc(),
            eng.parameters.p.grad,
            *table.rows(slice(cut[0] - 4, cut[1] + 4)),
            *table.rows(index),
            *[t for pair in consecutive for t in pair],
        ]
    assert len(out[True][2]) == cut[1] - cut[0] + 8
    for i, (a, b) in enumerate(zip(out[True], out[False], strict=True)):
        a, b = (
            np.asarray(a.cpu() if torch.is_tensor(a) else a),
            np.asarray(b.cpu() if torch.is_tensor(b) else b),
        )
        if i < 2:  # the sums run over differently sized blocks
            np.testing.assert_allclose(a, b, rtol=1e-5, atol=1e-6)
        else:
            np.testing.assert_array_equal(a, b)
    if os.name != "nt":  # Windows deletes the scratch file when it is closed
        assert not any(scratch.iterdir())  # the scratch file is unlinked from the start


def test_the_automatic_table_storage_fills_the_device_then_the_host_then_the_disk(
    structure, monkeypatch
):
    hkl = _hkl(0.7)
    data = Reflections(hkl, np.linspace(1.0, 50.0, len(hkl)), np.ones(len(hkl)))
    table = Engine(
        RefinementProblem.of(structure), data, iam_form_factors(structure), device="cpu"
    ).kernel.table
    table.device = torch.device("cuda")
    row_bytes = 1000
    for free, host, plan in (
        (10 * 4 * row_bytes // 3 + 1, 0, [("gpu", 10), ("disk", 90)]),
        (1, 2 * 4 * row_bytes, [("host", 4), ("disk", 96)]),
        (200 * row_bytes, 0, [("gpu", 100)]),
        (
            10 * 4 * row_bytes // 3 + 1,
            10 * 2 * row_bytes,
            [("gpu", 10), ("host", 10), ("disk", 80)],
        ),
    ):
        monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device, free=free: (free, free))
        monkeypatch.setattr(
            "formfactory.formfactors.structurefactor.table._host_available", lambda host=host: host
        )
        assert table._plan(100, row_bytes) == plan


@pytest.mark.full
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")
def test_a_refused_pinned_allocation_is_logged_once_and_the_table_is_unchanged(
    structure, monkeypatch, caplog
):
    hkl = _hkl(0.7)
    iam = iam_form_factors(structure)
    data = Reflections(hkl, np.linspace(1.0, 50.0, len(hkl)), np.ones(len(hkl)))
    reference = Engine(RefinementProblem.of(structure), data, iam, device="cuda").kernel.table
    rows = [t.cpu().numpy() for t in reference.rows(slice(0, len(hkl)))]
    empty = torch.empty

    def refuse_pinned(*args, pin_memory=False, **kwargs):
        if pin_memory:
            raise RuntimeError("pinned allocation refused")
        return empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", refuse_pinned)
    monkeypatch.setattr(torch.cuda, "mem_get_info", lambda device: (1, 1))
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        table = Engine(RefinementProblem.of(structure), data, iam, device="cuda").kernel.table
    assert table.location == "host"
    refused = [r.getMessage() for r in caplog.records if r.name == table_module.log.name]
    assert refused == [
        "pinned host memory refused for 0.0 GB of the form-factor table; keeping it in pageable "
        "memory, which slows the transfers to the GPU"
    ]
    for a, b in zip(table.rows(slice(0, len(hkl))), rows, strict=True):
        np.testing.assert_array_equal(a.cpu().numpy(), b)
