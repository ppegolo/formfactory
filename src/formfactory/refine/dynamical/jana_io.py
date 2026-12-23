"""Readers for Jana2006/2020 dynamical-refinement files.

``.m42`` zone geometry, ``.m50`` cell, ``.m90`` frame-reflections, to place a PETS2-reduced
:class:`~formfactory.refine.dynamical.data.EDData` on Jana's own forward-model footing instead of a
re-processed ``cif_pets`` export.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

from formfactory.core.errors import InputError
from formfactory.refine.dynamical.data import EDData
from formfactory.structure.cell import Cell

_NUM = re.compile(r"[+-]?\d*\.\d+(?:[eE][+-]?\d+)?")


@dataclass
class JanaZone:
    """One ``.m42`` zone block: Jana's own refined frame geometry and orientation correction."""

    zone_axis: np.ndarray  # direct-space [u v w], Jana's refined values
    alpha: float  # degrees
    used: bool  # flag T, scale > 0 in Jana's refinement
    phi: float  # EDPhi, degrees
    theta: float  # EDTheta, degrees


def read_m42_blocks(path: str | Path) -> dict[str, list[JanaZone]]:
    """Parse every zone block of a Jana ``.m42`` file, grouped by crystal (``Refblock``).

    Each zone is four lines: the header (``# Zone N <R>``), the geometry line (``u v w alpha
    beta precession``, then the used flag ``T``/``F``), the scale/thickness/``EDXNorm``/
    ``EDYNorm`` line, and the ``EDPhi``/``EDTheta`` line. A multi-crystal file repeats this
    once per crystal under its own ``Refblock <name>`` marker, each restarting zone numbering at
    1. The later ``----- s.u. block -----`` section (two lines per zone) is skipped: its zone
    header has no trailing R-factor and its following line never has six numbers.

    Args:
        path: The ``.m42`` file.

    Returns:
        One list of ``JanaZone``, in zone order, per ``Refblock`` name; single-crystal files
        with no ``Refblock`` marker come back as ``{"": [...]}``.

    Raises:
        InputError: A zone before the last one of its block has no geometry line of six decimal
            numbers or no ``EDPhi``/``EDTheta`` line of two.
    """
    lines = Path(path).read_text(errors="ignore").splitlines()
    blocks: dict[str, dict[int, JanaZone]] = {}
    block = ""
    for i, line in enumerate(lines):
        if line.startswith("Refblock "):
            block = line.split()[1]
            continue
        m = re.match(r"# Zone (\d+) ", line)
        if not m or i + 3 >= len(lines):
            continue
        nums = _NUM.findall(lines[i + 1])[:6]
        angles = _NUM.findall(lines[i + 3])[:2]
        if len(nums) != 6 or len(angles) != 2:
            continue
        u, v, w, alpha = (float(x) for x in nums[:4])
        phi, theta = (float(x) for x in angles)
        blocks.setdefault(block, {})[int(m.group(1)) - 1] = JanaZone(
            zone_axis=np.array([u, v, w]),
            alpha=alpha,
            used=lines[i + 1].split()[-2] == "T",
            phi=phi,
            theta=theta,
        )
    for name, zones in blocks.items():
        if missing := sorted(set(range(max(zones) + 1)) - set(zones)):
            raise InputError(
                f"{path}: zone {missing[0] + 1}"
                + (f" of Refblock {name}" if name else "")
                + " has no geometry line of six decimal numbers or no "
                "EDPhi/EDTheta line of two"
            )
    return {name: [zones[i] for i in range(len(zones))] for name, zones in blocks.items()}


def read_m42_zones(path: str | Path) -> list[JanaZone]:
    """Parse every zone block of a single-crystal Jana ``.m42`` file, in zone order.

    Args:
        path: The ``.m42`` file.

    Returns:
        One ``JanaZone`` per zone.

    Raises:
        InputError: If the file has more than one ``Refblock``; use ``read_m42_blocks``.
    """
    blocks = read_m42_blocks(path)
    if len(blocks) > 1:
        raise InputError(f"{path} has {len(blocks)} Refblocks; use read_m42_blocks")
    return next(iter(blocks.values()), [])


def read_m50_cell(path: str | Path) -> Cell:
    """Read the ``cell a b c alpha beta gamma`` line of a Jana ``.m50``.

    Args:
        path: The ``.m50`` file.

    Returns:
        The cell.

    Raises:
        InputError: If the file has no ``cell`` line.
    """
    for line in Path(path).read_text().splitlines():
        if line.startswith("cell "):
            return Cell.from_parameters(*(float(x) for x in line.split()[1:7]))
    raise InputError(f"no 'cell' line in {path}")


def apply_jana_geometry(
    data: EDData,
    zones: list[JanaZone],
    cell: Cell | None = None,
) -> EDData:
    """Rebuild every frame's beam direction from Jana's own geometry.

    The crystal's rotation axis is fitted once, from ``data``'s own (unperturbed) frame
    directions, and frozen: the corrected directions do not lie on a common cone. Each frame's
    beam direction is then the ``.m42`` zone axis, tilted by ``EDTheta`` towards the azimuth
    ``EDPhi`` measured from the fitted axis (projected perpendicular to that frame's own beam)
    through the axis-beam cross product. The orientation correction is Jana2020's (Petříček et
    al., Z. Kristallogr. 238, 271 (2023); Palatinus, Petříček & Corrêa, Acta Cryst. A71, 235
    (2015), section 2.6), with the signs that reproduce Jana's reflection selection.

    Args:
        data: The data set of one crystal, in either basis (frame count and order must match
            ``zones``).
        zones: One ``JanaZone`` per frame, in frame order (``read_m42_zones``).
        cell: Override the cell (Jana's own import cell, ``read_m50_cell``); ``None`` keeps
            ``data.cell``.

    Returns:
        A new :class:`~formfactory.refine.dynamical.data.EDData` with corrected direct-space
        ``zone_axis``, ``alpha`` and cell; its ``EDData.rotation_axis`` is frozen at
        the axis fitted here.

    Raises:
        InputError: ``data`` holds several crystals (the geometry is applied to each crystal
            before they are merged), or the number of zones is not the number of frames.
    """
    if data.crystal is not None:
        raise InputError(
            "apply_jana_geometry takes the data of one crystal; apply it to each "
            "crystal before merge_ed_data"
        )
    if len(zones) != data.n_frames:
        raise InputError(f"the .m42 has {len(zones)} zones for {data.n_frames} frames")
    new_cell = data.cell if cell is None else cell
    axis = replace(data, cell=new_cell).rotation_axis()
    a, a_inv = new_cell.matrix.T, new_cell.inverse.T
    new_frames = []
    for frame, zone in zip(data.frames, zones, strict=True):
        beam0 = a @ zone.zone_axis
        beam0 /= np.linalg.norm(beam0)
        y = np.cross(beam0, axis)
        y /= np.linalg.norm(y)
        x_perp = axis - (axis @ beam0) * beam0
        x_perp /= np.linalg.norm(x_perp)
        phi, theta = np.radians(zone.phi), np.radians(zone.theta)
        direction = np.cos(theta) * beam0 + np.sin(theta) * (np.cos(phi) * x_perp + np.sin(phi) * y)
        new_frames.append(
            replace(
                frame,
                zone_axis=a_inv @ direction,
                alpha=zone.alpha,
            )
        )
    return replace(
        data, cell=new_cell, frames=new_frames, frozen_axis=axis, zone_axis_basis="direct"
    )


def read_m90_intensities(path: str | Path) -> dict[tuple[int, int, int, int], tuple[float, float]]:
    """Read Jana's per-frame intensities from a ``.m90``.

    Args:
        path: The ``.m90`` file.

    Returns:
        ``(h, k, l, zone)`` (zone 0-based) to ``(intensity, sigma)``.

    Raises:
        InputError: The file holds more than one data block (``datblock``), whose zone numbers
            cannot be told apart.
    """
    lines = Path(path).read_text(errors="ignore").splitlines()
    blocks = {line.split()[1] for line in lines if line.startswith("datblock ")}
    if len(blocks) > 1:
        raise InputError(
            f"{path} holds {len(blocks)} data blocks; only an .m90 of one data block can be read"
        )
    out = {}
    for line in lines:
        tok = line.split()
        if len(tok) >= 18 and tok[0].lstrip("-").isdigit() and "." in tok[3]:
            key = (int(tok[0]), int(tok[1]), int(tok[2]), int(tok[5]) - 1)
            out[key] = (float(tok[3]), float(tok[4]))
    return out


def remap_m90_intensities(
    data: EDData,
    m90: dict[tuple[int, int, int, int], tuple[float, float]],
) -> tuple[EDData, int]:
    """Replace ``intensity``/``sigma`` with Jana's own ``.m90`` values.

    The ``(hkl, zone)`` key must match; reflections absent from ``m90`` keep the ``cif_pets``
    values.

    Args:
        data: The data set to patch.
        m90: Jana's intensities, from ``read_m90_intensities``.

    Returns:
        The patched data set, and how many of its reflections were replaced.
    """
    intensity, sigma = data.intensity.copy(), data.sigma.copy()
    hit = 0
    for i, (h, k, l, f) in enumerate(  # noqa: E741
        zip(data.hkl[:, 0], data.hkl[:, 1], data.hkl[:, 2], data.frame_index, strict=True)
    ):
        value = m90.get((int(h), int(k), int(l), int(f)))
        if value is not None:
            intensity[i], sigma[i] = value
            hit += 1
    return replace(data, intensity=intensity, sigma=sigma), hit
