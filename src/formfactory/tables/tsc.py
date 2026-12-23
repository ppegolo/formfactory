"""NoSpherA2 ``.tsc``/``.tscb`` form-factor tables written, and the reflections a table must hold.

The format is Olex2's, and also the interchange format of the engine and the dynamical
refinement; :mod:`formfactory.tables.read` reads it back.
"""

from __future__ import annotations

import logging
import re
import struct
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, cast

import numpy as np

from formfactory.core.device import Comm
from formfactory.core.errors import InputError
from formfactory.core.settings import Settings, given_settings
from formfactory.core.textfile import replacing
from formfactory.formfactors.scattering.domain import check_prediction, structure_warnings
from formfactory.structure.cards import twin_laws
from formfactory.structure.cell import Cell
from formfactory.structure.reflections import given_hkl
from formfactory.structure.structure import Structure, given_structure
from formfactory.structure.symmetry import equivalent_hkl
from formfactory.tables import factory
from formfactory.tables.read import OLEX2_MARK, table_labels, tscb_record
from formfactory.tables.riders import exchange_risk, olex2_order

if TYPE_CHECKING:
    from torch import Tensor

    from formfactory.model.model import DensityModel
    from formfactory.structure.experiment import Experiment

log = logging.getLogger(__name__)


def complete_sphere(cell: Cell | np.ndarray, d_min: float) -> np.ndarray:
    """Every reflection out to ``d_min``, not only the measured ones.

    Olex2's solvent mask is computed on a grid and transformed, so it asks the form-factor
    table for every index inside the resolution sphere, including ones the experiment never
    measured, and smtbx stops at an index the table lacks.

    Args:
        cell: The cell, or its lattice vectors as rows, Å.
        d_min: Resolution limit, Å.

    Returns:
        Miller indices, ``(n, 3)``.
    """
    # h_i = a_i . q / 2 pi, so |h_i| <= |a_i| / d_min whatever the cell angles
    cell = cell if isinstance(cell, Cell) else Cell(cell)
    lengths = np.linalg.norm(cell.matrix, axis=1)
    limit = np.ceil(lengths / d_min).astype(int) + 1
    grid = (
        np.mgrid[-limit[0] : limit[0] + 1, -limit[1] : limit[1] + 1, -limit[2] : limit[2] + 1]
        .reshape(3, -1)
        .T
    )
    grid = grid[np.any(grid != 0, axis=1)]
    spacing = 2 * np.pi / np.linalg.norm(cell.q(grid), axis=1)
    # symmetry mates of the d_min reflection differ from it in the last bits
    return grid[spacing >= d_min * (1 - 1e-9)]


def with_twin_components(hkl: np.ndarray, laws: Sequence[np.ndarray]) -> np.ndarray:
    """``hkl`` followed by the indices of every twin component.

    Args:
        hkl: Miller indices, ``(n, 3)``.
        laws: Twin matrices, as :func:`~formfactory.structure.cards.twin_laws` gives them.

    Returns:
        Indices, ``((1 + len(laws)) n, 3)``.
    """
    return np.vstack([hkl, *(np.rint(hkl @ law.T).astype(int) for law in laws)])


def expand_hkl(structure: Structure, hkl: np.ndarray, *, complete: bool = False) -> np.ndarray:
    """Every reflection a form-factor table for ``structure`` must hold.

    The symmetry expansion of the measured list (default), or the full resolution sphere when
    ``complete`` (Olex2's solvent mask needs it; see ``complete_sphere``). Either list also gets
    the indices of every twin component (:func:`~formfactory.structure.cards.twin_laws`), whether or
    not the model has ``BASF``.

    Rows ``(0, 0, 0)`` of ``hkl`` (omitted/free-R placeholders) are dropped first.

    Args:
        structure: Parsed SHELX model.
        hkl: Measured Miller indices, ``(n, 3)``.
        complete: Fill the resolution sphere instead of expanding the measured list.

    Returns:
        The indices to tabulate, ``(m, 3)``.

    Raises:
        InputError: ``complete`` is set and ``hkl`` holds no reflection, or
            :func:`~formfactory.structure.cards.twin_laws` refuses the ``TWIN`` card.
    """
    hkl = np.asarray(hkl)
    measured = hkl[np.any(hkl != 0, axis=1)]
    if not complete:
        components = with_twin_components(measured, twin_laws(structure)[0])
        return equivalent_hkl(components, structure.operations)
    if not len(measured):
        raise InputError("no reflections to fill the resolution sphere from")
    d_min = float((2 * np.pi / np.linalg.norm(structure.cell.q(measured), axis=1)).min())
    sphere = complete_sphere(structure.cell, d_min)
    laws = twin_laws(structure)[0]
    return np.unique(with_twin_components(sphere, laws), axis=0) if laws else sphere


def write_tsc(
    path: str | Path,
    hkl: np.ndarray,
    form_factors: np.ndarray | Callable[[int, int], np.ndarray],
    labels: list[str],
    *,
    title: str = "formfactory",
    binary: bool = False,
    anomalous: bool = False,
) -> None:
    r"""Write atomic form factors in NoSpherA2 text (``.tsc``) or binary (``.tscb``) format.

    Supply all symmetry equivalents explicitly (``SYMM: expanded``). Each row contains
    ``h k l`` followed by the form factors in ``labels`` order. For large structures,
    the compact binary format supports streaming and faster reads. Its little-endian
    layout matches NoSpherA2's ``tsc_block<int, cdouble>`` in ``Src/core/tsc_block.h``::

        int32   header_size
        bytes   header            # "TITLE: <t>\nSYMM: expanded\nAD: FALSE"
        int32   scatterer_bytes   # byte length of the space-joined labels
        bytes   "l0 l1 ... lN"    # space-separated labels (no SCATTERER_IDS marker)
        int32   reflection_count
        per reflection: int32 h, k, l ; then per scatterer complex128 (re, im)

    Args:
        path: Output file.
        hkl: Miller indices, ``(n, 3)``.
        form_factors: Complex array ``(n, natm)`` in ``labels`` order. For binary output,
            you can supply a function that returns rows ``[start:stop]`` as an array
            of shape ``(stop - start, natm)``.
        labels: Atom labels as in the refinement model, length ``natm``.
        title: Free-text title (goes in the header).
        binary: Write ``.tscb`` instead of the text ``.tsc``.
        anomalous: Writes ``AD: TRUE`` instead of ``AD: FALSE``.

    Raises:
        InputError: The array shape does not match ``hkl`` and ``labels``, or a callable
            was supplied for text output.
    """
    hkl = given_hkl(hkl)
    if callable(form_factors):
        if not binary:
            raise InputError(
                "a streaming provider needs binary=True; the text table has no block form"
            )
        block_of = form_factors
    else:
        ff = np.asarray(form_factors, dtype=complex)
        if ff.shape != (len(hkl), len(labels)):
            raise InputError(
                f"form_factors shape {ff.shape} does not match {len(hkl)} reflections "
                f"× {len(labels)} atoms"
            )

        def block_of(start: int, stop: int) -> np.ndarray:
            return ff[start:stop]

    _write_blocks(path, hkl, block_of, labels, title, binary, anomalous)


def _write_blocks(
    path: str | Path,
    hkl: np.ndarray,
    block_of: Callable[[int, int], np.ndarray],
    labels: list[str],
    title: str,
    binary: bool,
    anomalous: bool,
) -> None:
    """The header and the table of ``write_tsc``, the form factors taken block by block."""
    header = f"TITLE: {title}\nSYMM: expanded\nAD: {'TRUE' if anomalous else 'FALSE'}"
    if binary:
        _write_binary(path, hkl, block_of, labels, header)
    else:
        _write_text(path, hkl, block_of, labels, header)


def _block_rows(natm: int) -> int:
    """Reflections per block of a streamed table: ~2 GB of form factors, at least 20000.

    Stream so a protein table never lands in RAM whole; the |q| bins of a block-wise source stay
    large enough to be GEMMs.
    """
    return max(20000, int(2e9 // (16 * max(natm, 1))))


def _write_text(
    path: str | Path,
    hkl: np.ndarray,
    block_of: Callable[[int, int], np.ndarray],
    labels: list[str],
    header: str,
) -> None:
    """The text ``.tsc``: the header, the scatterers and one line per reflection."""
    # one C-level format call per reflection, written as it is formatted
    template = "%d %d %d " + " ".join(["%.8e,%.8e"] * len(labels)) + "\n"
    interleaved = np.empty(2 * len(labels))
    with replacing(path) as part, part.open("w") as handle:
        handle.write(header + "\nSCATTERERS: " + " ".join(labels) + "\nDATA:\n")
        chunk = _block_rows(len(labels))
        for start in range(0, len(hkl), chunk):
            stop = min(start + chunk, len(hkl))
            ff = np.asarray(block_of(start, stop))
            for (h, k, l_), row in zip(hkl[start:stop], ff, strict=True):
                interleaved[0::2] = row.real
                interleaved[1::2] = row.imag
                handle.write(template % (int(h), int(k), int(l_), *interleaved))


def _write_binary(
    path: str | Path,
    hkl: np.ndarray,
    block_of: Callable[[int, int], np.ndarray],
    labels: list[str],
    header: str,
) -> None:
    """The binary ``.tscb``: the header, the labels and one packed record per reflection."""
    natm = len(labels)
    head = header.encode()
    scatterers = " ".join(labels).encode()
    record = tscb_record(natm)
    hkl32 = hkl.astype("<i4", copy=False)
    with replacing(path) as part, part.open("wb") as handle:
        handle.write(struct.pack("<i", len(head)))
        handle.write(head)
        handle.write(struct.pack("<i", len(scatterers)))
        handle.write(scatterers)
        handle.write(struct.pack("<i", len(hkl)))
        chunk = _block_rows(natm)
        for start in range(0, len(hkl), chunk):
            stop = min(start + chunk, len(hkl))
            block = np.empty(stop - start, dtype=record)
            block["hkl"] = hkl32[start:stop]
            values = np.asarray(block_of(start, stop), dtype=np.complex128)
            block["ff"][:, :, 0] = values.real
            block["ff"][:, :, 1] = values.imag
            block.tofile(handle)


def solvent_mask_evidence(path: Path, experiment: Experiment) -> str | None:
    """What in the input shows an Olex2 solvent mask, if anything.

    An Olex2 CIF shows it by the mask's void table (``_smtbx_masks_void_nr``) or by the
    embedded mask ``.fab`` (``_shelx_fab_file``); a ``.ins``, by a ``.fab`` of the same name
    (``<name>.fab``, or ``<name>.mask.fab`` as ``formfactory-shelxl`` keeps it) beside it; a
    ``<name>.fab`` with a ``<name>.fab.json`` is formfactory's own table, not a mask.

    Args:
        path: The structure file given to the command.
        experiment: The experiment loaded from it.

    Returns:
        A short description of the evidence, or ``None`` when the input shows no mask.
    """
    if path.suffix.lower() == ".cif":
        if experiment.mask is not None:
            return "the CIF embeds a solvent-mask .fab"
        if re.search(r"^_smtbx_masks_void_nr\b", path.read_text(errors="replace"), re.M):
            return "the CIF lists solvent-mask voids"
        return None
    for suffix in (".fab", ".mask.fab"):
        fab = path.with_suffix(suffix)
        if fab.is_file() and not fab.with_name(fab.name + ".json").exists():
            return f"{fab.name} is beside the .ins"
    return None


def write_ml_tsc(
    path: str | Path,
    structure: Structure,
    hkl: np.ndarray,
    model: DensityModel,
    *,
    settings: Settings | None = None,
    title: str = "formfactory",
    complete: bool = False,
    binary: bool = False,
    olex2_labels: bool = True,
    dist: Comm | None = None,
) -> None:
    """Write ML form factors for Olex2 and NoSpherA2.

    Each row corresponds to a reflection, including symmetry equivalents and twin
    components. The writer processes the table in blocks to limit memory use.

    Olex2 may reorder riding hydrogens in ``AFIX 137`` and ``AFIX 23`` groups. By default,
    formfactory swaps the affected labels and records each pair in ``TITLE``. For
    ``AFIX 33``, Olex2 changes the positions and a warning names the groups. Generate the
    table from the model saved after one refinement cycle or remove the constraints.
    Structures where the density model is weak are logged as warnings.

    Invalid inputs raise ``InputError`` as in :func:`formfactory.expansion_form_factors`.

    Args:
        path: Output ``.tsc`` or ``.tscb`` file.
        structure: Crystal structure at the current geometry.
        hkl: Measured Miller indices, ``(n, 3)``.
        model: Loaded density model.
        settings: Prediction and radiation settings. With ``"auto"``, the radiation depends
            on the ``CELL`` wavelength. The default, ``Settings.resolve()``, excludes
            structure-specific YAML settings.
        title: Free-text title in the header.
        complete: Include unmeasured indices throughout the resolution sphere.
            Use this for an Olex2 solvent mask.
        binary: Write a binary ``.tscb`` table.
        olex2_labels: Adjust hydrogen labels for Olex2. Set to ``False`` to preserve
            the original atom labels.
        dist: Process group for a distributed calculation. Only rank 0 writes the file.
            Use ``None`` for one process.
    """
    from formfactory.model.model import given_model

    structure, hkl, model = given_structure(structure), given_hkl(hkl), given_model(model)
    settings = given_settings(settings).at(structure.wavelength)
    check_prediction(settings, structure)
    for warning in structure_warnings(structure, settings):
        log.warning(warning)
    labels = table_labels(structure)
    if olex2_labels:
        order = olex2_order(structure)
        pairs = [f"{labels[k]}={labels[j]}" for k, j in enumerate(order) if k < j]
        labels = [labels[k] for k in order]
        if pairs:
            title = f"{title}{OLEX2_MARK}{' '.join(pairs)}"
    exchanged: list[str] = []
    if dist is None or not dist.rank:
        groups = exchange_risk(structure)
        rebuilt = [g for g in groups if g.startswith("AFIX 33 ")] if olex2_labels else []
        exchanged = [g for g in groups if g not in rebuilt] if olex2_labels else []
        if rebuilt:
            log.warning(
                f"Olex2 moves the hydrogens of AFIX 33 groups ({'; '.join(rebuilt)}), so the "
                "table cannot be made right by relabelling: write it from the file Olex2 saves "
                "after one refinement cycle, or remove the AFIX cards"
            )
        elif groups and not olex2_labels:
            log.warning(
                f"Olex2 may pair the hydrogens of riding groups with each other's table columns "
                f"({'; '.join(groups)}): write the table from the file Olex2 saves after one "
                "refinement cycle, or remove the AFIX cards"
            )
    hkl_all = expand_hkl(structure, hkl, complete=complete)
    provider = cast(
        "Callable[[np.ndarray], Tensor]",
        factory.form_factors(
            factory.FormFactorBuild(settings), structure, hkl_all, model, dist=dist
        ),
    )

    def block(start: int, stop: int) -> np.ndarray:
        return provider(structure.cell.q(hkl_all[start:stop])).cpu().numpy()

    if dist is not None and dist.rank:
        return
    _write_blocks(path, hkl_all, block, labels, title, binary, False)
    if exchanged:
        log.info(f"columns exchanged as Olex2 pairs the riding hydrogens ({'; '.join(exchanged)})")
