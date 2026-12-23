"""Form-factor tables and the electron branch, end to end without the density model."""

import re
import sys
from pathlib import Path

import numpy as np
import pytest
from helpers import DATA, StoredDensity

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.engine.refinement.core import Engine
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.structure.reflections import Reflections, merge_reflections
from formfactory.structure.shelx import parse_shelx, read_hkl, read_shelx
from formfactory.tables.read import table_form_factors


def test_table_route_reproduces_the_engine_iam(tmp_path, monkeypatch):
    import torch

    import formfactory.tables.factory as factory
    import formfactory.tables.tsc as tsc

    st = read_shelx(DATA / "m.ins")
    spherical = iam_form_factors(st, anomalous=False)

    def fake_ml(spec, structure, hkl, model, **kwargs):
        return lambda q: torch.as_tensor(spherical(q))

    monkeypatch.setattr(factory, "form_factors", fake_ml)
    raw = read_hkl(DATA / "m08.hkl")
    table = tmp_path / "iam.tscb"
    tsc.write_ml_tsc(table, st, raw.hkl, StoredDensity(), binary=True)
    data = merge_reflections(raw.hkl, raw.fo2, raw.sigma, RefinementProblem.of(st).merge_group)
    fc = []
    for ff in (iam_form_factors(st), table_form_factors(table, st)):
        eng = Engine(RefinementProblem.of(st), data, ff, device="cpu", solvent=None)
        fc.append(eng.fc())
    np.testing.assert_allclose(fc[1], fc[0], rtol=1e-5, atol=1e-5)


@pytest.mark.parametrize("anomalous", [False, True])
def test_the_engine_reads_an_index_from_its_friedel_mate_unless_the_table_holds_dispersion(
    tmp_path, anomalous
):
    from formfactory.tables.tsc import expand_hkl, table_labels, write_tsc

    st = read_shelx(DATA / "m.ins")
    raw = read_hkl(DATA / "m08.hkl")
    data = merge_reflections(raw.hkl, raw.fo2, raw.sigma, RefinementProblem.of(st).merge_group)
    images = expand_hkl(st, data.hkl)
    first = images[np.arange(len(images)), (images != 0).argmax(axis=1)]
    half = images[first > 0]
    values = iam_form_factors(st, anomalous=anomalous)(st.cell.q(half))
    write_tsc(tmp_path / "t.tscb", half, values, table_labels(st), binary=True, anomalous=anomalous)
    table = table_form_factors(tmp_path / "t.tscb", st)
    if anomalous:
        with pytest.raises(InputError, match="reflection images missing from the table, at"):
            Engine(RefinementProblem.of(st), data, table, device="cpu", solvent=None)
        return
    fc = [
        Engine(RefinementProblem.of(st), data, ff, device="cpu", solvent=None).fc()
        for ff in (iam_form_factors(st), table)
    ]
    np.testing.assert_allclose(fc[1], fc[0], rtol=1e-5, atol=1e-5)


def test_text_and_binary_tables_read_the_same_form_factors(tmp_path):
    from formfactory.tables.tsc import expand_hkl, table_labels, write_tsc

    st = read_shelx(DATA / "m.ins")
    hkl = read_hkl(DATA / "m08.hkl").hkl
    images = expand_hkl(st, hkl)
    q = st.cell.q(images)
    iam = iam_form_factors(st)
    provided = []
    for name, binary in (("t.tsc", False), ("t.tscb", True)):
        write_tsc(
            tmp_path / name,
            images,
            iam_form_factors(st, anomalous=False)(q),
            table_labels(st),
            binary=binary,
        )
        provided.append(table_form_factors(tmp_path / name, st).by_hkl(images))
    np.testing.assert_allclose(provided[1], iam(q), rtol=1e-6, atol=1e-6)
    np.testing.assert_allclose(provided[0], provided[1], rtol=1e-7, atol=1e-7)


def test_table_labels_append_the_part_to_a_label_shared_by_alternates(tmp_path):
    from formfactory.tables.tsc import table_labels, write_tsc

    text = (DATA / "m.ins").read_text()
    text = (
        text.replace("\nO1  1", "\nPART 1\nO1  1")
        .replace("\nO2  1", "\nPART 2\nO1  1")
        .replace("\nN3  2", "\nPART 0\nN3  2")
    )
    path = tmp_path / "alternates.ins"
    path.write_text(text)
    st = read_shelx(path)
    labels = table_labels(st)
    assert labels[:2] == ["O1_1", "O1_2"]
    assert len(set(labels)) == len(labels)
    hkl = np.array([[1, 0, 0], [0, 1, 1]])
    columns = np.tile(np.arange(len(labels), dtype=float) + 1.0, (len(hkl), 1))
    write_tsc(tmp_path / "t.tscb", hkl, columns, labels, binary=True)
    values = table_form_factors(tmp_path / "t.tscb", st, anomalous=False).by_hkl(hkl)
    np.testing.assert_allclose(values.real, columns)


def test_a_streamed_table_is_the_binary_table_of_the_whole_array(tmp_path):
    from formfactory.tables.tsc import write_tsc

    hkl = np.array([[1, 0, 0], [0, 2, -1], [-3, 1, 1]])
    values = np.arange(6).reshape(3, 2) * (1 + 0.5j)
    whole, streamed = tmp_path / "whole.tscb", tmp_path / "streamed.tscb"
    write_tsc(whole, hkl, values, ["O1", "H1"], binary=True)
    write_tsc(streamed, hkl, lambda start, stop: values[start:stop], ["O1", "H1"], binary=True)
    assert whole.read_bytes() == streamed.read_bytes()
    message = "a streaming provider needs binary=True; the text table has no block form"
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        write_tsc(tmp_path / "t.tsc", hkl, lambda start, stop: values[start:stop], ["O1", "H1"])


def test_a_binary_table_looks_up_the_rows_of_its_file_in_any_order(tmp_path, monkeypatch):
    import formfactory.tables.lookup as lookup
    from formfactory.tables.read import tscb_record
    from formfactory.tables.tsc import table_labels, write_tsc

    st = read_shelx(DATA / "m.ins")
    labels = table_labels(st)
    rng = np.random.default_rng(0)
    n = np.arange(3000)
    hkl = np.stack([n % 30 + 1, n // 30 % 10, n // 300], axis=1)
    values = rng.normal(size=(3000, len(labels))) + 1j * rng.normal(size=(3000, len(labels)))
    write_tsc(tmp_path / "t.tscb", hkl, values, labels, binary=True)
    # windows of 20 records, a gap of 2 read through
    size = tscb_record(len(labels)).itemsize
    monkeypatch.setattr(lookup, "_SPAN", 20 * size)
    monkeypatch.setattr(lookup, "_GAP", 2 * size)
    rows = rng.choice(3000, 2000)
    found = table_form_factors(tmp_path / "t.tscb", st, anomalous=False).by_hkl(hkl[rows])
    np.testing.assert_array_equal(found, values[rows])


@pytest.mark.skipif(sys.platform != "linux", reason="reads the memory use in /proc/self/status")
def test_a_binary_table_keeps_none_of_its_file_in_memory(tmp_path):
    from formfactory.tables.read import tscb_record
    from formfactory.tables.tsc import table_labels, write_tsc

    def mapped_file_kb():
        status = Path("/proc/self/status").read_text()
        return int(re.search(r"RssFile:\s+(\d+)", status).group(1))

    st = read_shelx(DATA / "m.ins")
    labels = table_labels(st) * 400
    n = (64 << 20) // tscb_record(len(labels)).itemsize
    hkl = np.stack([np.arange(n) % 30 + 1, np.arange(n) // 30 % 30, np.arange(n) // 900], axis=1)
    write_tsc(tmp_path / "t.tscb", hkl, np.ones((n, len(labels))), labels, binary=True)
    before = mapped_file_kb()
    table = table_form_factors(tmp_path / "t.tscb", st, anomalous=False)
    for start in range(0, n, 500):
        table.by_hkl(hkl[start : start + 500])
    assert mapped_file_kb() - before < 8 << 10


def test_the_text_table_is_written_block_by_block_as_the_whole_table_would_be(
    tmp_path, monkeypatch
):
    import torch

    import formfactory.tables.factory as factory
    import formfactory.tables.tsc as tsc

    st = read_shelx(DATA / "m.ins")
    hkl = np.stack(
        [np.arange(35000) % 40 - 20, np.arange(35000) % 7, np.arange(35000) // 40 % 9], axis=1
    )
    columns = np.arange(len(st.atoms)) + 1.0
    calls = []

    def fake_ml(spec, structure, hkl, model, **kwargs):
        def provider(q):
            calls.append(len(q))
            return torch.as_tensor((q[:, :1] + columns) * (1 + 0.5j))

        return provider

    monkeypatch.setattr(factory, "form_factors", fake_ml)
    monkeypatch.setattr(tsc, "expand_hkl", lambda *args, **kwargs: hkl)
    monkeypatch.setattr(tsc, "_block_rows", lambda natm: 10000)
    streamed, whole = tmp_path / "streamed.tsc", tmp_path / "whole.tsc"
    tsc.write_ml_tsc(streamed, st, hkl, StoredDensity(), title="t", olex2_labels=False)
    assert len(calls) > 1
    assert max(calls) == 10000
    values = (st.cell.q(hkl)[:, :1] + columns) * (1 + 0.5j)
    tsc.write_tsc(whole, hkl, values, tsc.table_labels(st), title="t")
    assert streamed.read_bytes() == whole.read_bytes()


def test_table_labels_keep_the_sign_of_a_residue_number():
    from formfactory.tables.tsc import table_labels

    st = read_shelx(Path(__file__).parents[2] / "docs" / "tutorials_data" / "pdb-3ui4" / "m.ins")
    labels = table_labels(st)
    assert len(set(labels)) == len(st.atoms) == 2120
    assert labels[:2] == ["N_-4", "H_-4"]


def test_a_label_shared_within_one_part_is_refused():
    from dataclasses import replace

    from formfactory.tables.tsc import table_labels

    structure = read_shelx(DATA / "m.ins")
    atoms = [replace(a, label="O1") if a.label == "O2" else a for a in structure.atoms]
    with pytest.raises(InputError, match=r"^atom keys not unique even with PART: \['O1_0'\]$"):
        table_labels(replace(structure, atoms=tuple(atoms)))


def test_a_table_without_the_atoms_of_the_model_is_refused(tmp_path):
    from formfactory.tables.tsc import write_tsc

    st = read_shelx(DATA / "m.ins")
    write_tsc(tmp_path / "t.tsc", np.array([[1, 0, 0]]), np.ones((1, 1), complex), ["O1"])
    missing = [a.label.upper() for a in st.atoms if a.label.upper() != "O1"]
    message = f"{len(missing)} atoms not in the table, e.g. {missing[:5]}"
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        table_form_factors(tmp_path / "t.tsc", st)


def test_a_truncated_tsc_is_refused(tmp_path):
    from formfactory.tables.read import read_tsc

    path = tmp_path / "t.tsc"
    path.write_text("SCATTERERS: O1\nDATA:\n1 0 0 1.0 0.0\n1 0 0\n")
    message = (
        f"{path}: its 2 rows do not hold 5 numbers each; a row is short or has an entry "
        "that is not a number"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        read_tsc(path)


def test_a_tsc_with_an_entry_that_is_not_a_number_is_refused(tmp_path):
    from formfactory.tables.read import read_tsc

    path = tmp_path / "t.tsc"
    path.write_text("SCATTERERS: O1\nDATA:\n1 0 0 1.0,0.0\n0 1 0 nan?,0.0\n0 0 1 2.0,0.0\n")
    with pytest.raises(InputError, match="its 3 rows do not hold 5 numbers each; a row is short"):
        read_tsc(path)


def test_a_truncated_tscb_is_refused(tmp_path):
    from formfactory.tables.tsc import write_tsc

    st = read_shelx(DATA / "m.ins")
    path = tmp_path / "t.tscb"
    labels = [a.label for a in st.atoms]
    write_tsc(
        path,
        np.array([[1, 0, 0], [0, 1, 0]]),
        np.ones((2, len(labels)), complex),
        labels,
        binary=True,
    )
    path.write_bytes(path.read_bytes()[:-8])
    with pytest.raises(InputError, match=f"^{re.escape(str(path))} is not a complete .tscb table$"):
        table_form_factors(path, st)


def test_labels_that_differ_only_in_case_are_keyed_apart_by_their_part():
    from formfactory.structure.shelx import parse_shelx
    from formfactory.tables.tsc import table_labels

    text = (DATA / "m.ins").read_text()
    text = (
        text.replace("\nO1  1", "\nPART 1\nO1  1")
        .replace("\nO2  1", "\nPART 2\no1  1")
        .replace("\nN3  2", "\nPART 0\nN3  2")
    )
    labels = table_labels(parse_shelx(text))
    assert labels[:2] == ["O1_1", "o1_2"]
    assert len({k.upper() for k in labels}) == len(labels)


def test_a_cif_with_several_data_blocks_is_refused_naming_them(tmp_path):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    cif.write_text("data_a\n_cell_length_a 1\ndata_b\n_cell_length_a 2\n")
    with pytest.raises(InputError, match=r"holds 2 data blocks \(a, b\)"):
        prepare_cif(cif, tmp_path / "prep")


def test_an_interrupted_table_leaves_the_one_that_was_there(tmp_path):
    from formfactory.tables.tsc import write_tsc

    hkl = np.array([[1, 0, 0], [0, 1, 0]])
    table = tmp_path / "m.tscb"
    write_tsc(table, hkl, np.ones((2, 1), complex), ["C1"], binary=True)
    before = table.read_bytes()

    def interrupted(start, stop):
        raise MemoryError

    with pytest.raises(MemoryError):
        write_tsc(table, hkl, interrupted, ["C1"], binary=True)
    assert table.read_bytes() == before
    assert [p.name for p in tmp_path.iterdir()] == ["m.tscb"]


def test_write_ml_tsc_logs_the_warnings_of_the_structure(tmp_path, monkeypatch, caplog):
    import logging

    import torch

    import formfactory.tables.factory as factory
    from formfactory.core.settings import Settings
    from formfactory.formfactors.scattering.domain import structure_warnings
    from formfactory.structure.shelx import parse_shelx
    from formfactory.tables.tsc import write_ml_tsc

    text = (DATA / "m.ins").read_text().replace("SFAC  O  N  C  H", "SFAC  O  N  Fe  H")
    st = parse_shelx(text.replace("DISP $C 0.0033 0.0016 0\n", ""))
    monkeypatch.setattr(
        factory,
        "form_factors",
        lambda build, structure, hkl, model, **kwargs: (
            lambda q: torch.zeros((len(q), len(structure.atoms)), dtype=torch.complex128)
        ),
    )
    expected = structure_warnings(st, Settings.resolve())
    with caplog.at_level(logging.WARNING, logger="formfactory"):
        write_ml_tsc(tmp_path / "t.tsc", st, np.array([[1, 0, 0]]), StoredDensity())
    assert expected and [r.getMessage() for r in caplog.records] == expected


def test_merg_3_takes_the_friedel_mean_of_a_table_without_dispersion_and_refuses_one_with_it(
    tmp_path,
):
    from formfactory.tables.tsc import table_labels, write_tsc

    st = parse_shelx(
        "CELL 0.71073 10 10 10 90 90 90\nLATT -1\nSFAC C ZN\nDISP $ZN 0.28 1.43 0\nUNIT 1 1\n"
        "MERG 3\nFVAR 1\nC1 1 0 0 0 11 0.02\nZN1 2 0.25 0 0 11 0.02\nHKLF 4\n"
    )
    hkl = np.array([[1, 0, 0], [-1, 0, 0]])
    t = np.exp(-8 * np.pi**2 * 0.02 * 0.01 / 4)
    f = [6 * t + (25.28 + 1.43j) * t * np.exp(0.5j * np.pi * h) for h in (1, -1)]
    for name, values, anomalous in (("plain", [6, 25], False), ("ad", [6, 25.28 + 1.43j], True)):
        write_tsc(
            tmp_path / f"{name}.tsc",
            hkl,
            np.array([values] * 2),
            table_labels(st),
            anomalous=anomalous,
        )
    fc2 = [
        Engine(
            RefinementProblem.of(st),
            Reflections(h[None], np.ones(1), np.ones(1)),
            table_form_factors(tmp_path / "plain.tsc", st),
            device="cpu",
            solvent=None,
        ).fc2()[0]
        for h in hkl
    ]
    np.testing.assert_allclose(fc2, np.mean(np.abs(f) ** 2), rtol=1e-6)
    with pytest.raises(UnsupportedModel, match=r"ad.tsc holds its own dispersion \(AD: TRUE\)"):
        Engine(
            RefinementProblem.of(st),
            Reflections(hkl[:1], np.ones(1), np.ones(1)),
            table_form_factors(tmp_path / "ad.tsc", st),
            device="cpu",
            solvent=None,
        )
