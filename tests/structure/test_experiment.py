"""The loader: a structure with its reflections from a ``.ins`` and ``.hkl``, or an Olex2 CIF."""

import re
import shutil

import numpy as np
import pytest
from helpers import DATA, olex2_cif

from formfactory.core.errors import InputError
from formfactory.structure.experiment import load, load_source
from formfactory.structure.shelx import read_hkl
from formfactory.structure.source import read_source


def test_a_ins_with_its_hkl_loads_as_both_files_read_them():
    experiment, source = load_source(DATA / "m.ins", DATA / "m08.hkl")
    assert source.text == read_source(DATA / "m.ins").text
    assert source.path == str(DATA / "m.ins")
    reference = read_hkl(DATA / "m08.hkl")
    np.testing.assert_array_equal(experiment.require_data().hkl, reference.hkl)
    np.testing.assert_array_equal(experiment.require_data().fo2, reference.fo2)
    assert experiment.mask is None


def test_a_ins_without_an_hkl_has_no_data():
    experiment = load(DATA / "m.ins")
    assert experiment.data is None
    with pytest.raises(InputError, match="^an .hkl is required with a .ins$"):
        experiment.require_data()


@pytest.mark.parametrize("text", ["", "   0   0   0    0.00    0.00\n"])
def test_an_hkl_without_reflections_is_refused(tmp_path, text):
    (tmp_path / "m.hkl").write_text(text)
    with pytest.raises(InputError, match="^m.hkl: no reflections$"):
        load(DATA / "m.ins", tmp_path / "m.hkl")


def test_a_res_without_an_hkl_reads_the_hkl_of_its_name_beside_it(tmp_path):
    shutil.copy(DATA / "m.ins", tmp_path / "m.res")
    shutil.copy(DATA / "m08.hkl", tmp_path / "m.hkl")
    experiment = load(tmp_path / "m.res")
    reference = read_hkl(DATA / "m08.hkl")
    np.testing.assert_array_equal(experiment.require_data().hkl, reference.hkl)
    np.testing.assert_array_equal(experiment.require_data().fo2, reference.fo2)


def test_a_cif_gives_the_reflections_of_the_block_that_embeds_the_instructions(tmp_path):
    cif = olex2_cif(tmp_path / "m.cif", limit=3)
    other = (
        "data_other\nloop_\n_refln_index_h\n_refln_index_k\n_refln_index_l\n"
        "_refln_intensity_net\n_refln_intensity_u\n1 0 0 111.0 1.0\n"
    )
    cif.write_text(other + cif.read_text())
    np.testing.assert_array_equal(load(cif).require_data().hkl, read_hkl(DATA / "m08.hkl").hkl[:3])


def test_an_olex2_cif_carries_instructions_reflections_and_mask(tmp_path):
    cif = olex2_cif(tmp_path / "m.cif", mask="1 0 0 0.5 0.25")
    experiment, source = load_source(cif)
    reference, written = load_source(DATA / "m.ins", DATA / "m08.hkl")
    assert source.text.strip() == written.text.strip() and source.path == ""
    np.testing.assert_array_equal(experiment.require_data().hkl, reference.require_data().hkl)
    np.testing.assert_array_equal(experiment.require_data().sigma, reference.require_data().sigma)
    assert experiment.mask.strip() == "1 0 0 0.5 0.25"


def test_a_cif_without_instructions_is_refused(tmp_path):
    (tmp_path / "x.cif").write_text("data_x\n_cell_length_a 5.0\n")
    with pytest.raises(InputError, match="^the CIF embeds no refinement instructions$"):
        load(tmp_path / "x.cif")


@pytest.mark.parametrize("missing", ["nope.ins", "nope.hkl", "nope.cif"])
def test_a_missing_file_is_named(tmp_path, missing):
    ins = DATA / "m.ins" if missing == "nope.hkl" else tmp_path / missing
    hkl = tmp_path / missing if missing == "nope.hkl" else None
    with pytest.raises(InputError, match=f"^{re.escape(str(tmp_path / missing))} not found$"):
        load(ins, hkl)


def test_the_hkl_given_with_a_cif_is_ignored(tmp_path):
    cif = olex2_cif(tmp_path / "m.cif", limit=3)
    np.testing.assert_array_equal(
        load(cif, tmp_path / "nope.hkl").require_data().hkl, load(cif).require_data().hkl
    )


def test_a_model_without_atoms_is_refused(tmp_path):
    (tmp_path / "e.ins").write_text("CELL 0.71073 6 7 8 90 90 90\nLATT 1\nSFAC C\nUNIT 1\nHKLF 4\n")
    with pytest.raises(InputError, match="^the model has no atoms$"):
        load(tmp_path / "e.ins")
