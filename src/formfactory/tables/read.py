"""NoSpherA2 ``.tsc``/``.tscb`` tables read back, with the labels and records their writers share.

A table is read by index (:class:`~formfactory.tables.lookup.IndexedTable`), its columns matched
to the atoms by the labels Olex2 gives them.
"""

from __future__ import annotations

import struct
from collections import Counter
from pathlib import Path

import numpy as np

from formfactory.core.errors import InputError
from formfactory.formfactors.scattering.iam import electron_radiation
from formfactory.formfactors.scattering.provider import FormFactorProvider
from formfactory.structure.cards import is_int
from formfactory.structure.cell import Cell
from formfactory.structure.structure import Structure
from formfactory.tables.lookup import IndexedTable, RecordRows
from formfactory.tables.riders import olex2_order

#: What the title line of a table holds before the labels exchanged for Olex2.
OLEX2_MARK = " | columns exchanged for Olex2: "


def _residue_labels(structure: Structure) -> list[str]:
    """Each atom's label, with the number of its residue appended when it has one."""
    labels = []
    for atom in structure.atoms:
        number = next((tok for tok in atom.residue.split("_") if is_int(tok)), "")
        labels.append(f"{atom.label}_{number}" if number else atom.label)
    return labels


def table_labels(structure: Structure) -> list[str]:
    """The keys a form-factor table is written with, and the site labels of an engine run.

    NoSpherA2 matches the table to the structure by label string, and Olex2 renames on load: in
    a file with ``RESI`` blocks the SHELX label repeats between residues, so the residue number
    is appended with its sign (``N_1``, ``CA_-4``). The labels that still repeat get their
    ``PART`` appended (``CA_1_2``), since alternates in a SHELX model often share names, which
    NoSpherA2 cannot key; formfactory's engine reads the table with these same keys and labels
    the sites of its CIF, geometry, map peaks and ``refined.npz`` with them. Labels repeat when
    they agree up to case, as in SHELX.

    Args:
        structure: Parsed SHELX model.

    Returns:
        One label per atom, in atom order.

    Raises:
        InputError: Two atoms still share a key, ignoring case, after the ``PART`` suffix.
    """
    labels = _residue_labels(structure)
    counts = Counter(lab.upper() for lab in labels)
    keyed = [
        f"{lab}_{atom.part}" if counts[lab.upper()] > 1 else lab
        for lab, atom in zip(labels, structure.atoms, strict=True)
    ]
    if len({k.upper() for k in keyed}) != len(keyed):
        repeated = sorted(x for x, n in Counter(k.upper() for k in keyed).items() if n > 1)
        raise InputError(f"atom keys not unique even with PART: {repeated[:5]}")
    return keyed


def tscb_record(natm: int) -> np.dtype:
    """One packed ``.tscb`` record: 3 int32 indices then ``natm`` (re, im) float64 pairs.

    Args:
        natm: The number of atoms of the table.

    Returns:
        The numpy record type.
    """
    return np.dtype(
        {
            "names": ["hkl", "ff"],
            "formats": [("<i4", (3,)), ("<f8", (natm, 2))],
            "offsets": [0, 12],
            "itemsize": 12 + natm * 16,
        }
    )


def table_form_factors(
    path: str | Path,
    structure: Structure,
    *,
    anomalous: bool = True,
    radiation: str | None = None,
    zero: FormFactorProvider | None = None,
) -> IndexedTable:
    """Form factors from a NoSpherA2 ``.tsc`` or ``.tscb`` table (databank, HAR, ML), by index.

    The table must hold every symmetry image ``h R`` of the refined reflections (Olex2 needs the
    same); its columns are matched to the atoms by Olex2 label (``table_labels``). Where the
    title line says that :func:`write_ml_tsc` exchanged the columns of two riding hydrogens for
    Olex2, and ``structure`` has these hydrogens in the order Olex2 exchanges, each atom gets its
    own column. ``DISP`` dispersion is added unless the table says ``AD: TRUE`` or the radiation
    is electrons (by default, a ``CELL`` wavelength below 0.1 Å), which have none. An index
    missing from the table is read from its Friedel mate, conjugated, unless the table holds the
    dispersion (``AD: TRUE``); F(000) is taken from ``zero``, and any other missing index is
    refused when it is looked up (:class:`~formfactory.tables.lookup.IndexedTable`). The form
    factors of a ``.tscb`` are read from the file as they are looked up; a text ``.tsc`` is
    parsed whole by :func:`read_tsc`.

    Args:
        path: NoSpherA2 ``.tsc`` (text) or ``.tscb`` (binary) file.
        structure: Parsed SHELX model the table's labels are matched against.
        anomalous: Add ``DISP`` dispersion unless the table header says ``AD: TRUE`` or the
            structure is for electrons.
        radiation: ``"xray"`` or ``"electron"``; ``None`` follows the ``CELL`` wavelength.
        zero: Provider of F(000) where the table lacks it (the spherical atoms); ``None``
            refuses it when looked up.

    Returns:
        An ``formfactory.tables.lookup.IndexedTable``, looked up with
        ``formfactory.tables.lookup.IndexedTable.by_hkl``.

    Raises:
        InputError: An atom of ``structure`` has no column in the table.
    """
    values: np.ndarray | RecordRows
    if Path(path).suffix.lower() == ".tscb":
        header, labels, hkl, values = _read_tscb(path)
    else:
        header = _tsc_header(path)
        hkl, values, labels = read_tsc(path)
    wanted = [w.upper() for w in table_labels(structure)]
    column = {lab.upper(): k for k, lab in enumerate(labels)}
    order = olex2_order(structure)
    exchanged = {frozenset((wanted[k], wanted[j])) for k, j in enumerate(order) if k != j}
    for a, b in _olex2_pairs(header):
        if frozenset((a, b)) in exchanged and a in column and b in column:
            column[a], column[b] = column[b], column[a]
    missing = [w for w in wanted if w not in column]
    if missing:
        raise InputError(f"{len(missing)} atoms not in the table, e.g. {missing[:5]}")
    disp = np.zeros(len(structure.atoms), dtype=complex)
    electron = electron_radiation(structure, radiation)
    if anomalous and not electron and "AD: TRUE" not in header:
        d = structure.dispersion
        disp = np.array([d.get(a.element.upper(), 0.0) for a in structure.atoms])
    return IndexedTable(
        hkl,
        values,
        columns=np.array([column[w] for w in wanted]),
        disp=disp,
        cell=structure.cell,
        zero=zero,
        friedel="AD: TRUE" not in header,
        source=str(path),
    )


def _olex2_pairs(header: str) -> list[tuple[str, str]]:
    """The label pairs a table header says were exchanged for Olex2, in upper case."""
    _, mark, pairs = header.partition(OLEX2_MARK)
    if not mark:
        return []
    return [
        (a, b)
        for a, _, b in (pair.upper().partition("=") for pair in pairs.splitlines()[0].split())
    ]


def _tsc_header(path: str | Path) -> str:
    """The lines of a text ``.tsc`` before ``DATA:``."""
    lines = []
    with Path(path).open() as handle:
        for line in handle:
            if line.startswith("DATA:"):
                break
            lines.append(line)
    return "".join(lines)


def _read_tscb(path: str | Path) -> tuple[str, list[str], np.ndarray, RecordRows]:
    """Header, labels, indices and ``(n, natm, 2)`` form factors, read on lookup, of a ``.tscb``.

    The indices are read in blocks of at most 64 MB of records.
    """
    try:
        with open(path, "rb") as handle:
            header = handle.read(struct.unpack("<i", handle.read(4))[0]).decode()
            labels = handle.read(struct.unpack("<i", handle.read(4))[0]).decode().split()
            n_refl = struct.unpack("<i", handle.read(4))[0]
            offset = handle.tell()
        record = tscb_record(len(labels))
        complete = Path(path).stat().st_size == offset + n_refl * record.itemsize
    except (struct.error, ValueError, OverflowError):
        complete = False
    if not complete or n_refl < 0:
        raise InputError(f"{path} is not a complete .tscb table")
    hkl = np.empty((n_refl, 3), dtype="<i4")
    block = max(1, (1 << 26) // record.itemsize)
    with open(path, "rb") as handle:
        handle.seek(offset)
        for start in range(0, n_refl, block):
            count = min(block, n_refl - start)
            hkl[start : start + count] = np.fromfile(handle, dtype=record, count=count)["hkl"]
    return header, labels, hkl, RecordRows(path, offset, record, "ff", n_refl)


def directional_table_form_factors_from_arrays(
    hkl: np.ndarray,
    values: np.ndarray,
    cell: Cell,
    *,
    zero: FormFactorProvider | None = None,
) -> IndexedTable:
    """Aspherical form factors of a table in memory, one column per atom in the model's order.

    A missing index is read from its Friedel mate, F(000) from ``zero``, and any other is
    refused when it is looked up (:class:`~formfactory.tables.lookup.IndexedTable`).

    Args:
        hkl: Miller indices of every tabulated row, shape ``(n_rows, 3)``.
        values: Complex form factors, shape ``(n_rows, n_atoms)``.
        cell: The cell of the structure.
        zero: Provider of F(000) where the table lacks it.

    Returns:
        An ``formfactory.tables.lookup.IndexedTable``.
    """
    return IndexedTable(hkl, np.asarray(values), cell=cell, zero=zero, source="the table in memory")


def read_tsc(path: str | Path) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Parse a text ``.tsc`` table (written by :func:`write_tsc` or NoSpherA2) in one C-level pass.

    Args:
        path: The ``.tsc`` file.

    Returns:
        ``(hkl, form_factors, labels)``: Miller indices ``(n, 3)``, complex form factors
        ``(n, natm)``, and the ``natm`` atom labels.

    Raises:
        InputError: A row has fewer than ``3 + 2 * len(labels)`` numbers, or an entry that is
            not a number.
    """
    raw = Path(path).read_bytes()
    head, _, data = raw.partition(b"DATA:")
    labels: list[str] = []
    for line in head.decode().splitlines():
        if line.startswith("SCATTERERS:"):
            labels = line.split(":", 1)[1].split()
    width = 3 + 2 * len(labels)
    rows = sum(1 for line in data.split(b"\n") if line.strip())
    try:
        flat = np.fromstring(data.replace(b",", b" "), sep=" ", dtype=np.float64)
    except ValueError:
        flat = np.empty(0)
    if flat.size != rows * width:
        raise InputError(
            f"{path}: its {rows} rows do not hold {width} numbers each; a row is "
            "short or has an entry that is not a number"
        )
    values = flat.reshape(-1, width)
    hkl = values[:, :3].astype(int)
    ff = values[:, 3::2] + 1j * values[:, 4::2]
    return hkl, ff, labels
