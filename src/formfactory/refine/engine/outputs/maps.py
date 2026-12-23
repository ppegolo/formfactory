"""Fourier maps on the unit-cell grid: coefficients, Q peaks as SHELXL lists them, cube files.

The coefficients of a refined model come from :func:`map_coefficients`, the grids from
:meth:`formfactory.refine.synthesis.MapCoefficients.map`:
``rho[i, j, l]`` in e/Å^3 at fractional ``(i/n_a, j/n_b, l/n_c)``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from formfactory.refine.synthesis import MapCoefficients
from formfactory.structure.constants import BOHR
from formfactory.structure.symmetry import SymOps, hkl_code
from formfactory.tables.read import table_labels

if TYPE_CHECKING:
    from formfactory.refine.engine.refinement.kernel import Kernel
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.structure import Structure


def map_coefficients(kernel: Kernel) -> MapCoefficients:
    """``|F_o|`` and ``F_c`` on every distinct reciprocal point reached by symmetry.

    ``F_o`` is on the scale of the model, ``F_o^2 / k`` with the extinction taken back out, as in
    the void iteration; ``F_c`` is evaluated once, whatever maps are made of the result. As in
    SHELXL's ``LIST 6``, ``F_c`` is that of ``f0 + f'``, without the ``f''`` of ``DISP``, so that
    ``F_c(-h) = F_c(h)*``, and ``F_o^2`` is multiplied by ``|F_c|^2`` over the ``F_c^2`` the
    refinement compares with it: it is corrected for the dispersion, for one hand or for the
    Friedel mean of ``MERG 3``. With twin components ``F_c`` is that of the first component, so
    ``F_o^2`` is detwinned: shared out in proportion to the components' calculated
    contributions, on the scale of a single domain.

    Args:
        kernel: The kernel of the model, holding every reflection.

    Returns:
        The coefficients, on the host.
    """
    import torch

    p = kernel.params
    fc = kernel.fc_all(fpp=False)
    with torch.no_grad():
        model = p.unpack()
        fo2 = torch.clamp(kernel.fo2, min=0) / torch.exp(model.logk)
        fc2 = kernel.fc2_all()
        if p.has_exti:
            fo2 = fo2 / kernel.extinction(model, fc2)
        fo2 = fo2 * torch.where(fc2 > 0, fc.abs() ** 2 / fc2, 0.0)
        fo = torch.sqrt(fo2)
        # F(h R) = F(h) e^{-2 pi i h.t} and F(-k) = F(k)*: every image of every measured h
        # and its Friedel mate, reduced to distinct integer points (a centric or special
        # reflection, a merged Friedel pair or a set of measured equivalents would otherwise
        # enter the sum several times)
        k = kernel.images.h.reshape(-1, 3)
        k = np.concatenate([k, -k])
        _, first = np.unique(hkl_code(k), return_index=True)
        images = fc[None, :] * torch.exp(-1j * kernel.tensors.shift)  # (S, n)
        at = torch.as_tensor(first, device=p.device)
        fc_all = torch.cat([images.reshape(-1), images.reshape(-1).conj()])[at]
        fo_all = fo.expand(images.shape).reshape(-1).repeat(2)[at]
    return MapCoefficients(
        np.asarray(k[first], dtype=int),
        fo_all.cpu().numpy(),
        fc_all.cpu().numpy(),
        p.structure.cell.matrix,
    )


def write_maps(
    model: RefinedModel,
    coefficients: MapCoefficients,
    out: Path,
    *,
    spacing: float,
    label: str,
) -> dict:
    """Write residual.cube, fo.cube, peaks.json and coefficients.npz of a refined model.

    Args:
        model: The refined model.
        coefficients: Its map coefficients (:func:`map_coefficients`).
        out: Run directory.
        spacing: Grid spacing of the maps, Å.
        label: Named in the title of the cubes.

    Returns:
        A summary of the written maps, with file names, shapes, rms and extrema.
    """
    structure = model.structure
    coefficients.save(out / "coefficients.npz")
    info: dict[str, object] = {"coefficients": "coefficients.npz"}
    for kind, name in (("difference", "residual"), ("fo", "fo")):
        grid = coefficients.map(kind, spacing)
        write_map(
            out / f"{name}.cube", grid, structure, model.frac, f"formfactory {kind} map, {label}"
        )
        info[name] = {
            "file": f"{name}.cube",
            "shape": list(grid.shape),
            "rms": map_rms(grid),
            "min": float(grid.min()),
            "max": float(grid.max()),
        }
        if kind == "difference":
            atoms = (table_labels(structure), model.frac, structure.operations)
            cell = coefficients.cell
            (out / "peaks.json").write_text(
                json.dumps(
                    {
                        "peaks": peaks(grid, cell, atoms, n=20),
                        "holes": peaks(grid, cell, atoms, n=10, holes=True),
                        "rms": map_rms(grid),
                    },
                    indent=1,
                )
            )
    return info


def write_map(
    path: str | Path,
    grid: np.ndarray,
    structure: Structure,
    frac: np.ndarray,
    title: str,
) -> None:
    """Write a unit-cell map as a cube file with the atoms of a model.

    Args:
        path: Output file.
        grid: The map on the unit-cell grid, e/Å^3.
        structure: The model, whose cell and elements the file carries.
        frac: Fractional coordinates of its atoms.
        title: Title line.
    """
    cell = structure.cell.matrix
    write_cube(path, grid, cell, tuple(structure.numbers.tolist()), frac @ cell, title=title)


def map_rms(grid: np.ndarray) -> float:
    """Root-mean-square value of a map grid.

    Args:
        grid: The map grid.

    Returns:
        The root-mean-square value.
    """
    return float(np.sqrt(np.mean(np.asarray(grid) ** 2)))


def peaks(
    grid: np.ndarray,
    cell: np.ndarray,
    atoms: tuple[list[str], np.ndarray, SymOps] | None = None,
    *,
    n: int = 20,
    holes: bool = False,
) -> list[dict]:
    """List the highest peaks (or deepest holes) of a periodic map.

    The ``n`` highest local maxima (``holes``: deepest minima), highest first, each with its
    height (e/Å^3, and over the rms of the map as ``height_rms``), fractional and Cartesian
    position and, given ``atoms``, the nearest atom and its distance over the symmetry images
    and lattice translations. With symmetry operations, peaks equivalent to a higher one are
    dropped (one per orbit, as SHELXL lists them). Labels ``Q1``, ``Q2``, ... (holes ``Hole1``,
    ...).

    Args:
        grid: Periodic map on the unit-cell grid.
        cell: Unit cell, shape (3, 3), rows the lattice vectors (Cartesian = fractional @
            cell).
        atoms: ``(labels, fractional positions, symmetry operations)``. If None, no nearest
            atom is reported and no peaks are dropped as symmetry duplicates.
        n: Maximum number of peaks to return.
        holes: Report the deepest minima instead of the highest maxima.

    Returns:
        One dict per peak, highest first, with label, height, positions and the nearest atom.
    """
    from scipy.ndimage import maximum_filter

    grid = np.asarray(grid, dtype=float)
    cell = np.asarray(cell, dtype=float)
    sign = -1.0 if holes else 1.0
    g = sign * grid  # a minimum of the map is a maximum of its negative
    extreme = maximum_filter(g, size=3, mode="wrap")
    idx = np.argwhere((g == extreme) & (g > 0))
    heights = g[tuple(idx.T)]
    order = np.argsort(-heights)
    shape = np.array(grid.shape)
    rms = map_rms(grid)
    ops = atoms[2] if atoms is not None else SymOps.from_pairs([(np.eye(3), np.zeros(3))])
    rots = ops.rot.astype(float)
    trans = ops.trans
    kept: list[np.ndarray] = []
    out: list[dict] = []
    for k in order:
        if len(out) >= n:
            break
        frac = idx[k] / shape
        # a symmetry image (within one grid step) of a peak already listed is the same peak
        images = frac @ rots.transpose(0, 2, 1) + trans
        if any(
            np.min(np.linalg.norm(((images - f + 0.5) % 1.0 - 0.5) @ cell, axis=1))
            < 1.5 * float(np.max(np.linalg.norm(cell, axis=1) / shape))
            for f in kept
        ):
            continue
        kept.append(frac)
        rank = len(out) + 1
        entry = {
            "label": f"{'Hole' if holes else 'Q'}{rank}",
            "height": float(sign * heights[k]),
            "height_rms": float(sign * heights[k] / rms) if rms else None,
            "frac": frac.tolist(),
            "xyz": (frac @ cell).tolist(),
        }
        if atoms is not None:
            label, dist, near = _nearest_image(frac, cell, atoms[0], atoms[1], ops)
            entry["nearest"], entry["distance"] = label, dist
            entry["frac_near"], entry["xyz_near"] = near.tolist(), (near @ cell).tolist()
        out.append(entry)
    return out


def _nearest_image(
    frac: np.ndarray,
    cell: np.ndarray,
    labels: list[str],
    positions: np.ndarray,
    ops: SymOps,
) -> tuple[str, float, np.ndarray]:
    """The nearest atom to a fractional point, its distance in Å, and the point's image nearest it.

    The image is the one next to the listed atoms, where SHELXL draws the peak.
    """
    images = np.array(
        [np.asarray(r, dtype=float) @ frac + np.asarray(t, dtype=float) for r, t in ops]
    )
    positions = np.asarray(positions, dtype=float)
    d = positions[None, :, :] - images[:, None, :]
    shift = np.round(d)
    r = np.linalg.norm((d - shift) @ cell, axis=2)
    i, j = np.unravel_index(int(np.argmin(r)), r.shape)
    return labels[j], float(r[i, j]), images[i] + shift[i, j]


def write_cube(
    path: str | Path,
    grid: np.ndarray,
    cell: np.ndarray,
    numbers: tuple = (),
    positions: tuple | np.ndarray = (),
    *,
    title: str = "formfactory map",
) -> None:
    """Write a Gaussian cube file of a unit-cell map.

    The origin is at the cell origin and the last grid index runs fastest.

    Args:
        path: Output file.
        grid: The map, e/Å^3 (converted to e/bohr^3 on writing).
        cell: Unit cell, Å, rows the lattice vectors.
        numbers: Atomic numbers of the atoms to include.
        positions: Their Cartesian positions, Å.
        title: Title line, truncated to 80 characters.
    """
    grid = np.asarray(grid, dtype=float)
    axes = np.asarray(cell, dtype=float) / np.array(grid.shape)[:, None]
    Path(path).write_text(
        _cube(
            grid,
            np.zeros(3),
            axes,
            numbers,
            positions,
            title,
            "fractional grid over the unit cell; values in e/bohr^3",
        )
    )


def _cube(
    values: np.ndarray,
    origin: np.ndarray,
    axes: np.ndarray,
    numbers: tuple,
    positions: tuple | np.ndarray,
    title: str,
    comment: str,
) -> str:
    """Cube file text of a grid: the voxel vectors ``axes`` (rows) and ``origin`` in Å."""
    o = origin / BOHR
    lines = [title[:80], comment, f"{len(numbers):5d} {o[0]:12.6f} {o[1]:12.6f} {o[2]:12.6f}"]
    for n_i, v in zip(values.shape, axes / BOHR, strict=True):
        lines.append(f"{n_i:5d} {v[0]:12.6f} {v[1]:12.6f} {v[2]:12.6f}")
    for z, xyz in zip(numbers, np.asarray(positions, dtype=float).reshape(-1, 3), strict=True):
        b = xyz / BOHR
        lines.append(f"{int(z):5d} {float(z):12.6f} {b[0]:12.6f} {b[1]:12.6f} {b[2]:12.6f}")
    return "\n".join(lines) + "\n" + _cube_values(values * BOHR**3)


def _cube_values(values: np.ndarray) -> str:
    """Cube body: each z-line of the grid on lines of six values."""
    import io

    nz = values.shape[-1]
    rows = np.asarray(values, dtype=float).reshape(-1, nz)
    width = -(-nz // 6) * 6
    padded = np.full((len(rows), width), np.nan)
    padded[:, :nz] = rows
    buf = io.StringIO()
    np.savetxt(buf, padded.reshape(-1, 6), fmt="%13.5e")
    text = buf.getvalue().replace(" " + "nan".rjust(13), "")
    return text.replace("\n" + "nan".rjust(13), "\n")  # a line of padding only (nz % 6 == 0)
