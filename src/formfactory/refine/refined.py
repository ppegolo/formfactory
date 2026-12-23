"""A refined model as plain arrays, its SHELX ``.res``, and the warning on atoms moved far."""

from __future__ import annotations

import logging
import shutil
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.core.errors import InputError
from formfactory.refine.run import RUN_FILES, STAGING
from formfactory.structure.cell import adp_cartesian_to_cif

if TYPE_CHECKING:
    from collections.abc import Callable

    from formfactory.refine.run import Run
    from formfactory.structure.source import Source
    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)


@dataclass(frozen=True)
class RefinedModel:
    """The result of a refinement: the input model with its refined values.

    Built by :meth:`~formfactory.refine.engine.refinement.core.Engine.snapshot` and
    :meth:`~formfactory.refine.dynamical.model.DynamicalModel.snapshot`; the writers of
    :mod:`formfactory.refine.engine.outputs` and :func:`formfactory.refine.refined.write_res` read
    nothing else. The entries that only one kind of refinement has are ``None`` or empty for the
    other.

    Attributes:
        structure: The input model, whose atom order, cell and symmetry the outputs keep.
        frac: Refined fractional coordinates, ``(n_atoms, 3)``.
        u_cart: Refined Cartesian ``U``, ``(n_atoms, 3, 3)``.
        occupancy: Site occupancies with the free variables and special positions applied,
            ``(n_atoms,)``.
        riding: Indices of the atoms that ride on a pivot, which have no standard uncertainty.
        n_parameters: Number of refined parameters.
        n_restraints: Number of restraints, as SHELXL counts them.
        weight_ab: The SHELX ``WGHT a b`` the refinement used.
        osf: The overall scale factor ``sqrt(k)``.
        exti: The refined ``EXTI``.
        free_variables: Refined ``FVAR`` values by index (2, 3, ...).
        swat: Refined diffuse-solvent ``(g, U)``.
        basf: Refined twin fractions.
    """

    structure: Structure
    frac: np.ndarray
    u_cart: np.ndarray
    occupancy: np.ndarray
    riding: tuple[int, ...] = ()
    n_parameters: int = 0
    n_restraints: int = 0
    weight_ab: tuple[float, float] | None = None
    osf: float | None = None
    exti: float | None = None
    free_variables: dict[int, float] = field(default_factory=dict)
    swat: tuple[float, float] | None = None
    basf: tuple[float, ...] | None = None


def _lattice_translations(model: RefinedModel) -> np.ndarray:
    """The whole lattice vectors that bring every coordinate of 5 or more in magnitude into [0, 1).

    SHELX reads such a coordinate as a code, not a position. A rider takes the translation of
    its pivot and an atom of a rigid group that of the group's first atom, which keeps them
    beside it.

    Args:
        model: The refined model.

    Returns:
        The translations in fractional coordinates, ``(n_atoms, 3)``, zero for most atoms.
    """
    shift = np.where(np.abs(model.frac) >= 5, np.floor(model.frac), 0.0)
    riding = set(model.riding)
    for i, atom in enumerate(model.structure.atoms):
        leader = atom.group if atom.group not in (None, i) else atom.pivot if i in riding else None
        if leader is not None and shift[leader].any():
            shift[i] = shift[leader]
    return shift


def _edit_model(
    source: Source,
    card: Callable[[str, list[str]], list[str] | None],
    atom: Callable[[int, list[str]], list[str]],
    n_atoms: int,
) -> str:
    """The text with instruction cards and the lines of the first ``n_atoms`` atoms replaced.

    Args:
        source: The text to edit.
        card: Called with the name and the tokens of every logical line in file order; the
            lines it returns replace it, ``None`` keeps it.
        atom: Called with the place among the atoms and the tokens of the line of each of the
            first ``n_atoms`` atoms that ``card`` keeps (fragment coordinates are not atoms);
            the lines it returns replace it.
        n_atoms: How many atom lines ``atom`` edits.

    Returns:
        The edited text, which ends with a newline; the lines not replaced are the text's own.
    """
    k = 0

    def edit(line: Any) -> list[str] | None:  # a scanned card of ``source``
        nonlocal k
        replaced = card(line.key, line.tokens)
        if replaced is not None or not line.is_atom or line.frag or k >= n_atoms:
            return replaced
        k += 1
        return atom(k - 1, line.tokens)

    text = source.rewrite(edit)
    return text if text.endswith("\n") else text + "\n"


def write_res(model: RefinedModel, source: Source) -> str:
    """The refined model written back as a SHELX ``.res``, for viewers and for SHELXL/Olex2.

    Coordinates, ``U`` (CIF convention), free variables and overall scale are updated, as far as
    the model has them. The weights used replace any earlier ``WGHT`` card (a model without
    weights keeps the input's), written before ``FVAR`` where SHELXL and the engine read them;
    ``SWAT``, ``EXTI`` and ``BASF`` take their refined values. The ``CELL`` card gives the cell of
    ``model.structure``, which the coordinates refer to, where it differs from the input's (the
    dynamical route refines in the cell of the data). Coordinates and displacement
    parameters the input holds are written held again (``10 + value``), and a coordinate of 5 or
    more in magnitude, which SHELX would read as a code, is translated by whole lattice vectors
    into [0, 1).

    Args:
        model: The refined model.
        source: The text ``model.structure`` was read from, whose tokens the ``.res`` copies.

    Returns:
        The ``.res`` text.
    """
    structure, frac, free_variables = model.structure, model.frac, model.free_variables
    u_cart, exti, swat, basf = model.u_cart, model.exti, model.swat, model.basf
    u_cif = adp_cartesian_to_cif(u_cart, structure.cell)
    cell = np.concatenate([structure.cell.lengths, structure.cell.angles])
    wght = None if model.weight_ab is None else "WGHT {:.4f} {:.4f}".format(*model.weight_ab)
    riding = set(model.riding)
    frac = frac - _lattice_translations(model)
    n_fvar = 0

    def card(key: str, tokens: list[str]) -> list[str] | None:
        nonlocal n_fvar
        if key == "CELL" and not np.allclose(
            [float(t) for t in tokens[2:8]], cell, rtol=1e-9, atol=0
        ):
            return [f"CELL {tokens[1]} " + " ".join(f"{v:.5f}" for v in cell)]
        if key == "WGHT":
            return None if wght is None else []
        if key == "EXTI" and exti is not None:  # the refined value, so a restart keeps it
            return [
                "EXTI " + np.format_float_positional(exti, precision=6, fractional=False, trim="0")
            ]
        if key == "SWAT" and swat is not None:
            return []
        if key == "BASF" and basf is not None:
            return ["BASF " + " ".join(f"{v:.5f}" for v in basf)]
        if key == "FVAR":
            first = n_fvar == 0
            values = [
                (float(v) if model.osf is None else model.osf)
                if n == 1
                else free_variables.get(n, float(v))
                for n, v in enumerate(tokens[1:], start=n_fvar + 1)
            ]
            n_fvar += len(values)
            return (
                ([] if wght is None or not first else [wght])
                + ([f"SWAT {swat[0]:.6f} {swat[1]:.4f}"] if swat is not None and first else [])
                + ["FVAR " + " ".join(f"{v:.5f}" for v in values)]
            )
        return None

    def atom(i: int, tokens: list[str]) -> list[str]:
        a = structure.atoms[i]
        x, y, z = frac[i] + (10.0 if a.frac_fixed and i not in riding else 0.0)
        head = (
            f"{tokens[0]} {tokens[1]} {x:.6f} {y:.6f} {z:.6f} "
            f"{tokens[5] if len(tokens) > 5 else '11.0'}"
        )
        hold = 10.0 if a.adp_fixed and not a.ride_u else 0.0
        if a.aniso is not None:
            uc = u_cif[i] + hold
            return [
                f"{head} {uc[0, 0]:.5f} {uc[1, 1]:.5f} =",
                f"    {uc[2, 2]:.5f} {uc[1, 2]:.5f} {uc[0, 2]:.5f} {uc[0, 1]:.5f}",
            ]
        if a.uiso is not None and a.uiso < 0:
            return [f"{head} {a.uiso:.5f}"]
        return [f"{head} {float(np.trace(u_cart[i]) / 3) + hold:.5f}"]

    return _edit_model(source, card, atom, len(structure.atoms))


def copy_includes(source: Source, run: Run) -> None:
    """Check the paths the run writes and copy the include files of ``source`` into ``run.dir``.

    The ``.res`` that :func:`write_res` writes keeps the include lines, so that beside these
    files it reads as ``source`` does. Those already in ``run.out`` are read there; the others
    are copied, on rank 0, and :meth:`~formfactory.refine.run.Run.claim` refuses a copy that
    would replace a file of no earlier run. Identical includes already at the destination are
    used in place unless the earlier run recorded them as its own copies.

    Args:
        source: The text of the model the run refines.
        run: The run.

    Raises:
        InputError: An include has the name of a file the run writes, a copy would replace
            another file of ``run.out`` (:meth:`~formfactory.refine.run.Run.claim`), or an
            include :attr:`~formfactory.structure.source.Source.includes` refuses.
    """
    base = Path(source.path).parent
    for name in source.includes:
        top = Path(name).parts[0]
        if top.startswith(STAGING) or any(fnmatch(top, pattern) for pattern in RUN_FILES):
            raise InputError(
                f"{Path(source.path).name} includes {name}, the name of a file the run writes; "
                "rename the include file"
            )
    shadows = {name: name for name, file in source.include_references if name != file}
    shadows.update(
        {f"{name}.rests": name for name, file in source.include_references if file is None}
    )
    names = run.claim({name: base / name for name in source.includes}, [source.path], shadows)
    if not run.comm.is_root:
        return
    for name in names:
        (run.dir / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(base / name, run.dir / name)


def warn_displaced(structure: Structure, delta: np.ndarray, limit: float = 5.0) -> list[str]:
    """Warn once, naming every atom that a refinement moved farther than ``limit`` Å.

    An atom the data do not place can drift far along a flat direction of the objective.

    Args:
        structure: The model the run started from, whose cell and atoms ``delta`` belongs to.
        delta: The displacement of each atom from its starting position over the whole run, in
            fractional coordinates, ``(n_atoms, 3)``.
        limit: The distance in Å beyond which an atom is named.

    Returns:
        The names of the atoms (``label_residue`` as SHELX writes them), none without a warning.
    """
    distance = np.linalg.norm(delta @ structure.cell.matrix, axis=1)
    far = [
        (f"{a.label}_{a.residue}" if a.residue else a.label, float(d))
        for a, d in zip(structure.atoms, distance, strict=True)
        if d > limit
    ]
    if far:
        log.warning(
            f"{len(far)} atoms moved more than {limit:g} Å from their position at the "
            "start: "
            + ", ".join(f"{name} ({d:.1f} Å)" for name, d in far)
            + "; the data do not place them, hold them with SHELX fixed codes "
            "(10 + value)"
        )
    return [name for name, _ in far]
