"""Write the data of the interactive 3D maps of the L-alanine example.

    python maps3d.py RUNS_DIR [OUT_DIR] [--model MODEL]

``RUNS_DIR`` holds the run directories ``iam_free`` and ``ml_free`` of ``alanine-shelxl`` (each with
``ALA.res`` and ``ALA.fcf``). The script writes two files into OUT_DIR (the current
directory by default), which ``docs/src/_static/maps3d.js`` draws with 3Dmol.js. ``MODEL`` is a
model name or a checkpoint file; without it the script takes the ``model`` setting, like the
``formfactory`` commands:

* ``ala-deformation.json``: the density of the density model minus the spherical-atom promolecule, around
  one molecule of the refined ML structure;
* ``ala-residual.json``: the Fo - Fc maps of the spherical-atom and the ML refinement around the
  same molecule.

Each file holds the atoms and the isosurface meshes at +/- the contour level. Needs scikit-image.
"""

import argparse
import base64
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates
from scipy.spatial import cKDTree
from skimage.measure import marching_cubes

from formfactory import Settings, Structure, load_density_model
from formfactory.formfactors.partition.atoms import free_atom_density
from formfactory.formfactors.partition.grid_density import LocalDensity
from formfactory.model.model import DensityModel, build_system
from formfactory.structure.constants import BOHR, ELEMENTS
from formfactory.structure.geometry import cell_system, molecule_components
from formfactory.structure.shelx import read_shelx

SPACING = 0.1  # Å, grid of the maps
MARGIN = 3.0  # Å, box around the molecule
REACH = 1.3  # Å, density further than this from every atom of the molecule is dropped
CORE = 0.35  # Å, density closer than this to a hydrogen nucleus is dropped
DEFORMATION_LEVEL = 0.10  # e/Å^3
RESIDUAL_LEVEL = 0.12  # e/Å^3
TITLE = {"iam_free": "Spherical atoms", "ml_free": "ML"}
POS, NEG = "#3987e5", "#eb6834"


def molecule(structure: Structure) -> tuple[list[str], np.ndarray]:
    """Element symbols and Cartesian positions (Å) of the first molecule of a structure."""
    indices, positions = molecule_components(structure)[0]
    return [ELEMENTS[z] for z in structure.numbers[indices]], positions


def box(positions: np.ndarray) -> tuple[np.ndarray, tuple[int, int, int]]:
    """Lower corner (Å) and shape of the grid around the atoms."""
    lo = positions.min(axis=0) - MARGIN
    return lo, tuple(np.ceil((positions.max(axis=0) + MARGIN - lo) / SPACING).astype(int) + 1)


def points(lo: np.ndarray, shape: tuple[int, int, int]) -> np.ndarray:
    """Cartesian points of the grid, shape ``(*shape, 3)``."""
    axes = [lo[i] + SPACING * np.arange(n) for i, n in enumerate(shape)]
    return np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1)


def smooth(x: np.ndarray) -> np.ndarray:
    """Smoothstep from 0 to 1 for ``x`` from 0 to 1."""
    x = np.clip(x, 0.0, 1.0)
    return x * x * (3 - 2 * x)


def window(
    structure: Structure, grid_points: np.ndarray, positions: np.ndarray, *, inner: bool,
) -> np.ndarray:
    """Weight of the grid points: 1 near the molecule, where one of its atoms is the nearest.

    The weight falls to 0 over 0.2 Å at ``REACH``, and with ``inner`` also towards the nuclei
    (to 0 at ``CORE`` Å from a hydrogen and ``CORE`` + 0.15 Å from another atom, over 0.1 Å), where
    the maps are not meaningful.
    """
    matrix = structure.cell.matrix
    cell = cell_system(structure, list(range(len(structure.atoms))))
    cells = np.stack(np.meshgrid(*[np.arange(-2, 3)] * 3, indexing="ij"), axis=-1).reshape(-1, 3)
    shifts = cells @ matrix
    atoms = (cell.positions[None] + shifts[:, None]).reshape(-1, 3)
    numbers = np.tile(cell.numbers, len(shifts))
    own = cKDTree(positions).query(atoms)[0] < 0.05
    distance, nearest = cKDTree(atoms).query(grid_points.reshape(-1, 3))
    weight = own[nearest] * smooth((REACH - distance) / 0.2)
    if inner:
        core = CORE + 0.15 * (numbers[nearest] > 1)
        weight = weight * smooth((distance - core) / 0.1)
    return weight.reshape(grid_points.shape[:-1])


def deformation(
    structure: Structure, model: DensityModel, grid_points: np.ndarray,
) -> np.ndarray:
    """Predicted density minus the spherical-atom promolecule on the grid, e/Å^3."""
    matrix = structure.cell.matrix
    cell = cell_system(structure, list(range(len(structure.atoms))))
    system = build_system(cell.numbers, cell.positions, matrix)
    density = model.predict_systems(system)[0].with_periodic_images(matrix, 2)
    local = LocalDensity(density.basis, density.positions, density.coeffs, "cpu")
    flat = grid_points.reshape(-1, 3)
    rho = np.zeros(len(flat))
    for start in range(0, len(flat), 20000):
        chunk = flat[start : start + 20000]
        rho[start : start + len(chunk)] = local(chunk, chunk.min(axis=0), chunk.max(axis=0))
    tree = cKDTree(flat)
    pro = np.zeros(len(flat))
    for z, position in zip(density.numbers, density.positions, strict=True):
        near_atom = np.asarray(tree.query_ball_point(position, 8.0), dtype=int)
        distance = np.linalg.norm(flat[near_atom] - position, axis=1)
        pro[near_atom] += free_atom_density(int(z), distance / BOHR)
    return ((rho - pro) / BOHR**3).reshape(grid_points.shape[:-1])


def read_fcf(path: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Indices, Fo - Fc and the phase of Fc (radians) of an SHELXL ``.fcf`` list 6 file."""
    rows = []
    for line in path.read_text().splitlines():
        fields = line.split()
        if len(fields) == 7 and fields[0].lstrip("-").isdigit():
            rows.append([float(x) for x in fields])
    table = np.array(rows)
    fo = np.sqrt(np.maximum(table[:, 3], 0.0))
    return table[:, :3].astype(int), fo - table[:, 5], np.radians(table[:, 6])


def residual(run: Path, grid_points: np.ndarray) -> np.ndarray:
    """The Fo - Fc density of a run on the grid, e/Å^3, summed over the symmetry equivalents."""
    structure = read_shelx(run / "ALA.res")
    hkl, delta, phase = read_fcf(run / "ALA.fcf")
    matrix = structure.cell.matrix
    shape = tuple(int(np.ceil(np.linalg.norm(v) / SPACING)) for v in matrix)
    coefficients = np.zeros(shape, dtype=complex)
    for rotation, translation in structure.operations:
        f = delta * np.exp(1j * (phase - 2 * np.pi * hkl @ translation))
        h = hkl @ rotation
        coefficients[tuple(h.T % np.array(shape)[:, None])] = f
        coefficients[tuple((-h).T % np.array(shape)[:, None])] = f.conj()
    volume = abs(np.linalg.det(matrix))
    density = np.fft.fftn(coefficients).real / volume
    frac = grid_points.reshape(-1, 3) @ np.linalg.inv(matrix)
    values = map_coordinates(density, (frac * shape).T, order=3, mode="grid-wrap")
    return values.reshape(grid_points.shape[:-1])


def encode(array: np.ndarray, dtype: str) -> str:
    """Base64 of the little-endian bytes of ``array``."""
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode()


def frame(positions: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Centre and rotation (rows: principal axes, longest first) that put the molecule face-on."""
    centre = positions.mean(axis=0)
    _, axes = np.linalg.eigh(np.cov((positions - centre).T))
    rotation = axes[:, ::-1].T
    rotation[2] *= np.linalg.det(rotation)
    return centre, rotation


def surface(grid: np.ndarray, level: float, lo: np.ndarray, origin: tuple, colour: str) -> dict:
    """Isosurface of ``grid`` at ``level`` as vertices (units of 5 mÅ) and triangles, base64."""
    centre, rotation = origin
    vertices, faces, _, _ = marching_cubes(grid, level, spacing=(SPACING,) * 3)
    vertices = np.round((vertices + lo - centre) @ rotation.T / 0.005)
    if len(vertices) > 65535:
        raise ValueError("surface has more than 65535 vertices")
    return {"colour": colour, "level": level, "vertices": encode(vertices, "<i2"),
            "faces": encode(faces, "<u2")}


def view(
    title: str, symbols: list[str], positions: np.ndarray, origin: tuple, grids: list[dict],
) -> dict:
    """One viewer: its title, an XYZ block and the surfaces."""
    framed = (positions - origin[0]) @ origin[1].T
    xyz = [str(len(symbols)), ""] + [
        f"{s} {x:.4f} {y:.4f} {z:.4f}" for s, (x, y, z) in zip(symbols, framed, strict=True)
    ]
    return {"title": title, "xyz": "\n".join(xyz), "surfaces": grids}


def main() -> None:
    """Write the two JSON files."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("runs", type=Path)
    parser.add_argument("out", type=Path, nargs="?", default=Path())
    parser.add_argument("--model", help="density model: a name or a .pt checkpoint (default: the "
                        "model setting)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    structure = read_shelx(args.runs / "ml_free" / "ALA.res")
    symbols, positions = molecule(structure)
    origin = frame(positions)
    lo, shape = box(positions)
    grid_points = points(lo, shape)

    def pair(grid: np.ndarray, level: float, *, inner: bool = False) -> list[dict]:
        grid = grid * window(structure, grid_points, positions, inner=inner)
        return [surface(grid, level, lo, origin, POS), surface(-grid, level, lo, origin, NEG)]

    model = load_density_model(Settings.resolve(model=args.model).model, device="cpu")
    maps = deformation(structure, model, grid_points)
    surfaces = pair(maps, DEFORMATION_LEVEL, inner=True)
    data = {"views": [view("", symbols, positions, origin, surfaces)]}
    (args.out / "ala-deformation.json").write_text(json.dumps(data, separators=(",", ":")))

    views = []
    for name in ("iam_free", "ml_free"):
        run = args.runs / name
        symbols, positions = molecule(read_shelx(run / "ALA.res"))
        grid = residual(run, grid_points)
        views.append(view(TITLE[name], symbols, positions, origin, pair(grid, RESIDUAL_LEVEL)))
    (args.out / "ala-residual.json").write_text(json.dumps({"views": views}, separators=(",", ":")))


if __name__ == "__main__":
    main()
