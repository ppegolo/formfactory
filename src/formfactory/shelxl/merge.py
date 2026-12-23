"""SHELXL's own merged reflection list, for ``formfactory refine kinematical --merge shelxl``."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import FormfactoryError
from formfactory.core.textfile import read_text, write_text
from formfactory.shelxl.program import read_fcf_list, run_shelxl, shelxl_complaint
from formfactory.structure.reflections import Reflections, merge_reflections
from formfactory.structure.scan import (
    Card,
    check_includes,
    instruction_cards,
    resolve_includes,
    rewrite,
)
from formfactory.structure.shelx import read_hkl, write_hkl

if TYPE_CHECKING:
    from formfactory.structure.symmetry import SymOps

log = logging.getLogger(__name__)


def shelxl_merge(ins: str | Path, hkl: str | Path, group: SymOps) -> Reflections:
    """SHELXL's merged reflection list for an ``.ins``/``.hkl`` pair.

    SHELXL rejects the systematic absences and merges equivalents (Friedel opposites apart
    unless ``MERG 3``) by its own rule, which ``merge_reflections`` follows for two
    equivalents and approximates for more. The ``R(int)`` and ``R(sigma)`` of its listing are in
    ``r_int`` and ``r_sigma``. This runs ``L.S. 0`` with ``LIST 4``
    and ``EXTI 0`` (LIST 4 prints F_o^2 corrected for extinction) on a scratch copy of the
    instructions, with its ``+name`` includes in place (an include missing next to ``ins`` is an
    ``InputError``, as it stops SHELXL). The values are on SHELXL's absolute scale, a constant
    factor from the input, which the refined scale absorbs. Reflections with ``sigma <= 0`` are
    left out of the copy SHELXL reads, as ``merge_reflections`` drops them (SHELXL would give
    them an uncertainty of its own and R(int) would show it). SHELXL runs on one thread: its
    multithreaded sums give merged values that differ from run to run in the last digits
    (up to 3.6e-4 relative on weak F_o^2), and the merge, at zero cycles, takes about 40 s on one
    thread for half a million reflections.

    Args:
        ins: The instruction file.
        hkl: The reflection file.
        group: The group the model merges the data under
            (:attr:`~formfactory.refine.engine.refinement.problem.RefinementProblem.merge_group`),
            against whose merge of ``hkl`` SHELXL's list is scaled.

    Returns:
        SHELXL's merged list, with its calculated ``F^2``.

    Raises:
        FormfactoryError: SHELXL wrote no ``.fcf``, or one without reflections.
    """
    text = merge_input(Path(ins))
    with tempfile.TemporaryDirectory() as tmp:
        write_text(Path(tmp) / "m.ins", text)
        raw = read_hkl(hkl)
        bad = ~(raw.sigma > 0)
        if bad.any():
            log.warning(f"{int(bad.sum())} reflection(s) with sigma <= 0 dropped")
            write_hkl(
                Path(tmp) / "m.hkl",
                raw.hkl[~bad],
                raw.fo2[~bad],
                raw.sigma[~bad],
                None if raw.batch is None else raw.batch[~bad],
            )
        else:
            shutil.copy(hkl, Path(tmp) / "m.hkl")
        run_shelxl(
            Path(tmp) / "m.ins", Path(tmp) / "shelxl.log", max_atoms=10000, deterministic=True
        )
        fcf = Path(tmp) / "m.fcf"
        if not fcf.exists():
            raise FormfactoryError(
                "SHELXL wrote no .fcf: " + shelxl_complaint(read_text(Path(tmp) / "shelxl.log"))
            )
        r = read_fcf_list(fcf)  # h k l Fc^2 Fo^2 sigma
        if not len(r):
            raise FormfactoryError(
                "SHELXL listed no reflections: "
                + shelxl_complaint(read_text(Path(tmp) / "shelxl.log"))
            )
        lst = Path(tmp) / "m.lst"
        found = (
            re.search(
                r"R\(int\) = ([\d.]+)\s+R\(sigma\) = ([\d.]+)", lst.read_text(errors="replace")
            )
            if lst.exists()
            else None
        )
    own = merge_reflections(raw.hkl, raw.fo2, raw.sigma, group)
    _, i, j = np.intersect1d(
        group.orbit_key(own.hkl), group.orbit_key(r[:, :3].astype(int)), return_indices=True
    )
    weight = 1 / own.sigma[i] ** 2
    scale = np.sum(weight * own.fo2[i] * r[j, 4]) / np.sum(weight * r[j, 4] ** 2)
    return Reflections(
        r[:, :3].astype(int),
        r[:, 4] * scale,
        r[:, 5] * scale,
        r[:, 3] * scale,
        r_int=float(found[1]) if found else None,
        r_sigma=float(found[2]) if found else None,
    )


def _merge_instructions(text: str) -> str:
    """``text`` for a run without refinement that prints SHELXL's merged reflection list.

    ``L.S. 0``, ``LIST 4`` (``F_o^2`` corrected for extinction) and ``EXTI 0``; ``ABIN``,
    ``ACTA``, ``WPDB``, ``FMAP`` and ``PLAN`` are commented out.
    """
    has_list = any(card.key == "LIST" for card in instruction_cards(text))
    inserted = has_list

    def edit(card: Card) -> list[str] | None:
        nonlocal inserted
        if not card.instruction:
            return None
        if card.key in ("L.S.", "CGLS") and len(card.tokens) > 1:
            return ["L.S. 0"]
        if card.key == "LIST" and len(card.tokens) > 1:
            return ["LIST 4"]
        if card.key == "EXTI":
            return ["EXTI 0"]
        if card.key in ("ABIN", "ACTA", "WPDB", "FMAP", "PLAN"):
            return ["REM " + card.raw[0], *card.raw[1:]]
        if card.key == "FVAR" and not inserted:
            inserted = True
            return ["LIST 4", *card.raw]
        return None

    return rewrite(text, edit)


def merge_input(ins: Path) -> str:
    """The instructions of ``ins`` for a SHELXL run that refines nothing and lists the merged data.

    The include files are put in place, so that the run can be made in another directory. An
    include of ``ins`` not found next to it, or one that SHELXL refuses, is an ``InputError``.

    Args:
        ins: The instruction file.

    Returns:
        The text, edited as ``_merge_instructions`` says.
    """
    text = read_text(ins)
    check_includes(text, ins)
    return _merge_instructions(resolve_includes(text, ins))
