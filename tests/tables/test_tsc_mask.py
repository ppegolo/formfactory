"""``formfactory tsc`` fills the resolution sphere when the input shows an Olex2 solvent mask."""

import shutil

import numpy as np
import pytest
import torch
from helpers import DATA, StoredDensity, olex2_cif

import formfactory.model.model as density
import formfactory.tables.factory as factory
from formfactory._cli.cli import main
from formfactory.core.errors import InputError
from formfactory.structure.cell import Cell
from formfactory.structure.experiment import load
from formfactory.structure.shelx import read_shelx
from formfactory.tables.read import read_tsc
from formfactory.tables.tsc import complete_sphere, expand_hkl, solvent_mask_evidence

VOIDS = (
    "_smtbx_masks_special_details ?\nloop_\n_smtbx_masks_void_nr\n"
    "_smtbx_masks_void_volume\n 1 53.3\n"
)
SENTENCE = (
    "formfactory tsc: filling the resolution sphere, because {} and Olex2's solvent mask "
    "asks for every index in it\n"
)


def _stub_model(tmp_path, monkeypatch):
    """Zero form factors from a model that is only a checkpoint file ``w.pt``."""
    (tmp_path / "w.pt").write_bytes(b"weights")
    monkeypatch.setattr(
        density, "load_density_model", lambda path, device: StoredDensity(tmp_path / "w.pt")
    )
    monkeypatch.setattr(
        factory,
        "form_factors",
        lambda spec, structure, hkl, model, **kwargs: (
            lambda q: torch.zeros((len(q), len(structure.atoms)))
        ),
    )


def _table_indices(tmp_path, monkeypatch, capsys, inputs, *flags):
    _stub_model(tmp_path, monkeypatch)
    out = tmp_path / "m.tsc"
    main(["tsc", *map(str, inputs), str(out), "--device", "cpu", *flags])
    hkl, _, _ = read_tsc(out)
    return {tuple(row) for row in hkl.tolist()}, capsys.readouterr().out


def _sphere(experiment):
    structure = experiment.structure
    measured = experiment.require_data().hkl
    d_min = float((2 * np.pi / np.linalg.norm(structure.cell.q(measured), axis=1)).min())
    return {tuple(row) for row in complete_sphere(structure.cell, d_min).tolist()}


def test_a_complete_table_needs_a_measured_reflection():
    structure = read_shelx(DATA / "m.ins")
    with pytest.raises(InputError, match="^no reflections to fill the resolution sphere from$"):
        expand_hkl(structure, np.zeros((3, 3), dtype=int), complete=True)


def test_a_cif_shows_a_mask_by_its_embedded_fab_or_its_void_table(tmp_path):
    plain = olex2_cif(tmp_path / "plain.cif")
    with_fab = olex2_cif(tmp_path / "fab.cif", mask=(DATA / "mask.fab").read_text())
    with_voids = tmp_path / "voids.cif"
    with_voids.write_text(plain.read_text() + VOIDS)
    assert solvent_mask_evidence(plain, load(plain)) is None
    assert solvent_mask_evidence(with_fab, load(with_fab)) == "the CIF embeds a solvent-mask .fab"
    assert solvent_mask_evidence(with_voids, load(with_voids)) == (
        "the CIF lists solvent-mask voids"
    )


def test_a_cif_without_a_void_table_is_not_taken_for_a_mask(tmp_path):
    cif = tmp_path / "none.cif"
    cif.write_text(
        olex2_cif(tmp_path / "plain.cif").read_text() + "_smtbx_masks_special_details ?\n"
    )
    assert solvent_mask_evidence(cif, load(cif)) is None


@pytest.mark.parametrize("name", ["m.fab", "m.mask.fab"])
def test_an_ins_shows_a_mask_by_a_fab_of_its_name_beside_it(tmp_path, name):
    shutil.copy(DATA / "m.ins", tmp_path / "m.ins")
    experiment = load(tmp_path / "m.ins")
    assert solvent_mask_evidence(tmp_path / "m.ins", experiment) is None
    shutil.copy(DATA / "mask.fab", tmp_path / name)
    assert solvent_mask_evidence(tmp_path / "m.ins", experiment) == f"{name} is beside the .ins"


def test_a_fab_written_by_formfactory_is_not_a_mask(tmp_path, monkeypatch, capsys):
    for name in ("m.ins", "m08.hkl"):
        shutil.copy(DATA / name, tmp_path / name)
    shutil.copy(DATA / "mask.fab", tmp_path / "m.fab")
    (tmp_path / "m.fab.json").write_text("{}\n")
    inputs = [tmp_path / "m.ins", tmp_path / "m08.hkl"]
    experiment = load(*inputs)
    assert solvent_mask_evidence(inputs[0], experiment) is None
    hkl, out = _table_indices(tmp_path, monkeypatch, capsys, inputs)
    expanded = expand_hkl(experiment.structure, experiment.require_data().hkl)
    assert hkl == {tuple(row) for row in expanded.tolist()}
    assert "resolution sphere" not in out


def test_the_sphere_is_filled_when_the_cif_has_a_mask(tmp_path, monkeypatch, capsys):
    cif = olex2_cif(tmp_path / "m.cif", mask=(DATA / "mask.fab").read_text())
    hkl, out = _table_indices(tmp_path, monkeypatch, capsys, [cif])
    assert hkl == _sphere(load(cif))
    assert out.startswith(SENTENCE.format("the CIF embeds a solvent-mask .fab"))


def test_the_sphere_is_filled_when_a_fab_is_beside_the_ins(tmp_path, monkeypatch, capsys):
    for name in ("m.ins", "m08.hkl"):
        shutil.copy(DATA / name, tmp_path / name)
    shutil.copy(DATA / "mask.fab", tmp_path / "m.fab")
    inputs = [tmp_path / "m.ins", tmp_path / "m08.hkl"]
    hkl, out = _table_indices(tmp_path, monkeypatch, capsys, inputs)
    assert hkl == _sphere(load(*inputs))
    assert out.startswith(SENTENCE.format("m.fab is beside the .ins"))


def test_without_a_mask_only_the_measured_indices_and_their_mates_are_tabulated(
    tmp_path, monkeypatch, capsys
):
    cif = olex2_cif(tmp_path / "m.cif")
    experiment = load(cif)
    hkl, out = _table_indices(tmp_path, monkeypatch, capsys, [cif])
    expanded = expand_hkl(experiment.structure, experiment.require_data().hkl)
    assert hkl == {tuple(row) for row in expanded.tolist()}
    assert hkl != _sphere(experiment)
    assert "resolution sphere" not in out


def test_complete_forces_the_sphere_without_a_mask(tmp_path, monkeypatch, capsys):
    cif = olex2_cif(tmp_path / "m.cif")
    hkl, out = _table_indices(tmp_path, monkeypatch, capsys, [cif], "--complete")
    assert hkl == _sphere(load(cif))
    assert "resolution sphere" not in out


def test_the_table_title_names_the_version_model_and_settings(tmp_path, monkeypatch):
    import hashlib
    from importlib import metadata

    _stub_model(tmp_path, monkeypatch)
    shutil.copy(DATA / "m.ins", tmp_path / "m.ins")
    (tmp_path / "m.formfactory.yaml").write_text("unit: molecule\ncharge: -1\n")
    main(
        [
            "tsc",
            str(tmp_path / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "m.tsc"),
            "--device",
            "cpu",
        ]
    )
    with (tmp_path / "m.tsc").open() as handle:
        assert handle.readline() == (
            f"TITLE: m, formfactory {metadata.version('formfactory')}, w.pt sha256 "
            f"{hashlib.sha256(b'weights').hexdigest()}, xray, partition=hirshfeld, "
            "unit=molecule, charge=-1, multiplicity=1 | columns exchanged for Olex2: H5=H6 H8=H9\n"
        )


def test_a_res_alone_takes_the_hkl_of_its_name_beside_it(tmp_path, monkeypatch):
    _stub_model(tmp_path, monkeypatch)
    shutil.copy(DATA / "m.ins", tmp_path / "m.res")
    shutil.copy(DATA / "m08.hkl", tmp_path / "m.hkl")
    main(["tsc", str(tmp_path / "m.res"), str(tmp_path / "beside.tsc"), "--device", "cpu"])
    main(
        [
            "tsc",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "given.tsc"),
            "--device",
            "cpu",
        ]
    )
    np.testing.assert_array_equal(
        read_tsc(tmp_path / "beside.tsc")[0], read_tsc(tmp_path / "given.tsc")[0]
    )


def test_an_hklf_transformation_matrix_is_refused(tmp_path, monkeypatch):
    _stub_model(tmp_path, monkeypatch)
    ins = tmp_path / "m.ins"
    ins.write_text((DATA / "m.ins").read_text().replace("HKLF 4", "HKLF 4 1 0 1 0 1 0 0 0 0 -1"))
    with pytest.raises(
        SystemExit,
        match="^formfactory tsc: HKLF with a transformation matrix reindexes the reflections",
    ):
        main(["tsc", str(ins), str(DATA / "m08.hkl"), str(tmp_path / "m.tsc"), "--device", "cpu"])
    assert not (tmp_path / "m.tsc").exists()


def test_an_output_name_without_extension_gets_tsc(tmp_path, monkeypatch):
    _stub_model(tmp_path, monkeypatch)
    main(
        [
            "tsc",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "out"),
            "--device",
            "cpu",
        ]
    )
    main(
        [
            "tsc",
            str(DATA / "m.ins"),
            str(DATA / "m08.hkl"),
            str(tmp_path / "given.tsc"),
            "--device",
            "cpu",
        ]
    )
    assert not (tmp_path / "out").exists()
    assert (tmp_path / "out.tsc").read_text() == (tmp_path / "given.tsc").read_text()


def test_the_sphere_of_an_oblique_cell_holds_every_index_within_the_resolution():
    lattice = np.array([[6.0, 0.0, 0.0], [0.0, 7.0, 0.0], [-9.0, 0.0, 3.0]])
    d_min = 1.1
    grid = np.mgrid[-30:31, -30:31, -30:31].reshape(3, -1).T
    grid = grid[np.any(grid != 0, axis=1)]
    d = 2 * np.pi / np.linalg.norm(Cell(lattice).q(grid), axis=1)
    inside = {tuple(row) for row in grid[d >= d_min * (1 - 1e-9)].tolist()}
    assert {tuple(row) for row in complete_sphere(lattice, d_min).tolist()} == inside


def test_a_complete_table_holds_the_twin_components_of_the_sphere():
    from formfactory.structure.shelx import read_shelx

    structure = read_shelx(DATA / "abin_twin.ins")
    hkl = np.array([[1, 2, 3], [2, 1, -4], [3, 0, 5]])
    table = {tuple(row) for row in expand_hkl(structure, hkl, complete=True).tolist()}
    law = np.array([[-1, 0, 0], [0, -1, 0], [0, 0, 1]])
    images = {tuple((np.array(h) @ law.T).tolist()) for h in table}
    assert images <= table
