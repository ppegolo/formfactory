"""``formfactory tsc`` writes the columns of riding hydrogens that Olex2 pairs with each other's
under each other's labels, and warns where it cannot."""

import logging

import numpy as np
import pytest
import torch
from helpers import DATA, StoredDensity

import formfactory.model.model as density
import formfactory.tables.factory as factory
from formfactory._cli.cli import main
from formfactory.structure.shelx import read_shelx
from formfactory.tables.read import read_tsc, table_form_factors
from formfactory.tables.tsc import write_tsc

RIDERS = DATA.parent / "riders"
WARNING = (
    "Olex2 may pair the hydrogens of riding groups with each other's table columns "
    "({}): write the table from the file Olex2 saves after one refinement cycle, or remove the "
    "AFIX cards"
)


def _table(tmp_path, monkeypatch, caplog, ins, *flags):
    """The messages of ``formfactory tsc`` and ``{label: column}`` of the table, where the form
    factor of atom ``k`` is ``k``."""
    (tmp_path / "w.pt").write_bytes(b"weights")
    monkeypatch.setattr(
        density, "load_density_model", lambda path, device: StoredDensity(tmp_path / "w.pt")
    )
    monkeypatch.setattr(
        factory,
        "form_factors",
        lambda spec, structure, hkl, model, **kwargs: (
            lambda q: torch.tile(torch.arange(len(structure.atoms), dtype=float), (len(q), 1))
        ),
    )
    with caplog.at_level(logging.INFO, logger="formfactory"):
        main(
            [
                "tsc",
                str(ins),
                str(DATA / "m08.hkl"),
                str(tmp_path / "m.tsc"),
                "--device",
                "cpu",
                *flags,
            ]
        )
    _, values, labels = read_tsc(tmp_path / "m.tsc")
    messages = [
        (r.levelno, r.getMessage())
        for r in caplog.records
        if r.name == "formfactory" or r.name.startswith("formfactory.tables")
    ]
    return messages, {label: int(values[0, k].real) for k, label in enumerate(labels)}


def test_the_columns_of_the_groups_olex2_exchanges_are_written_under_each_others_labels(
    tmp_path, monkeypatch, caplog
):
    messages, column = _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins")
    assert (
        logging.INFO,
        "columns exchanged as Olex2 pairs the riding hydrogens (AFIX 137 on "
        "N: H1 H2 H3; AFIX 23 on C2: H4 H5)",
    ) in messages
    assert not [m for level, m in messages if level == logging.WARNING]
    labels = [a.label for a in read_shelx(RIDERS / "GLY.ins").atoms]
    own = {label: k for k, label in enumerate(labels)}
    assert {label: column[label] for label in labels if column[label] != own[label]} == {
        "H2": own["H3"],
        "H3": own["H2"],
        "H4": own["H5"],
        "H5": own["H4"],
    }


def test_the_note_on_the_exchanged_columns_follows_the_write(tmp_path, monkeypatch, caplog):
    import formfactory.tables.tsc as tsc
    from formfactory.core.errors import FormfactoryError

    def failing(*args):
        raise FormfactoryError("no space left")

    monkeypatch.setattr(tsc, "_write_blocks", failing)
    with pytest.raises(SystemExit, match="^formfactory tsc: no space left$"):
        _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins")
    assert not [r for r in caplog.records if "columns exchanged" in r.getMessage()]


def test_the_command_logs_one_warning_naming_the_groups_without_olex2_labels(
    tmp_path, monkeypatch, caplog
):
    messages, column = _table(
        tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins", "--no-olex2-labels"
    )
    assert [m for level, m in messages if level == logging.WARNING] == [
        WARNING.format("AFIX 137 on N: H1 H2 H3; AFIX 23 on C2: H4 H5")
    ]
    assert (tmp_path / "m.tsc").is_file()
    labels = [a.label for a in read_shelx(RIDERS / "GLY.ins").atoms]
    assert column == {label: k for k, label in enumerate(labels)}


def test_afix_33_groups_are_still_warned_about(tmp_path, monkeypatch, caplog):
    messages, column = _table(tmp_path, monkeypatch, caplog, RIDERS / "ALA_afix33.ins")
    assert [m for level, m in messages if level == logging.WARNING] == [
        "Olex2 moves the hydrogens of AFIX 33 groups (AFIX 33 on N1: H1 H2 H3; AFIX 33 on C2: "
        "H5 H6 H7), so the table cannot be made right by relabelling: write it from the file "
        "Olex2 saves after one refinement cycle, or remove the AFIX cards"
    ]
    labels = [a.label for a in read_shelx(RIDERS / "ALA_afix33.ins").atoms]
    assert column == {label: k for k, label in enumerate(labels)}


def test_the_command_is_silent_and_unchanged_for_a_file_olex2_saved(tmp_path, monkeypatch, caplog):
    messages, column = _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY_olex2.res")
    assert not [m for level, m in messages if level >= logging.INFO and "Olex2" in m]
    labels = [a.label for a in read_shelx(RIDERS / "GLY_olex2.res").atoms]
    assert column == {label: k for k, label in enumerate(labels)}


def _own_columns(tmp_path, ins):
    """For each atom of ``ins``, the atom whose form factor the engine reads from ``m.tsc``."""
    structure = read_shelx(ins)
    table = table_form_factors(tmp_path / "m.tsc", structure, anomalous=False)
    return [int(v.real) for v in np.asarray(table.values)[0, table.columns]]


def test_the_engine_reads_each_atoms_own_column_from_a_table_in_olex2s_order(
    tmp_path, monkeypatch, caplog
):
    _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins")
    assert "columns exchanged for Olex2: H2=H3 H4=H5" in (tmp_path / "m.tsc").read_text()
    n = len(read_shelx(RIDERS / "GLY.ins").atoms)
    assert _own_columns(tmp_path, RIDERS / "GLY.ins") == list(range(n))


def test_the_engine_reads_a_table_in_olex2s_order_by_label_for_a_file_in_olex2s_order(
    tmp_path, monkeypatch, caplog
):
    _, column = _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins")
    lines = (RIDERS / "GLY.ins").read_text().splitlines()
    at = {line.split()[0]: k for k, line in enumerate(lines) if line.startswith("H")}
    for a, b in (("H2", "H3"), ("H4", "H5")):
        lines[at[a]], lines[at[b]] = (a + lines[at[b]][len(b) :], b + lines[at[a]][len(a) :])
    (tmp_path / "olex2.ins").write_text("\n".join(lines) + "\n")
    labels = [a.label for a in read_shelx(tmp_path / "olex2.ins").atoms]
    assert _own_columns(tmp_path, tmp_path / "olex2.ins") == [column[label] for label in labels]


def test_the_binary_table_carries_the_exchanged_labels(tmp_path, monkeypatch, caplog):
    _table(tmp_path, monkeypatch, caplog, RIDERS / "GLY.ins")
    structure = read_shelx(RIDERS / "GLY.ins")
    hkl, values, labels = read_tsc(tmp_path / "m.tsc")
    title = (tmp_path / "m.tsc").read_text().splitlines()[0].removeprefix("TITLE: ")
    write_tsc(tmp_path / "m.tscb", hkl, values, labels, title=title, binary=True)
    table = table_form_factors(tmp_path / "m.tscb", structure, anomalous=False)
    own = [int(v) for v in table.by_hkl(hkl[:1])[0].real]
    assert own == list(range(len(structure.atoms)))
