"""Reader of the unit-cell cube files, for the tests."""

from pathlib import Path

import numpy as np

from formfactory.structure.constants import BOHR


def read_cube(path: str | Path) -> tuple[np.ndarray, np.ndarray]:
    """Read a unit-cell cube written by :func:`formfactory.refine.engine.outputs.maps.write_cube`.

    Args:
        path: Cube file to read.

    Returns:
        ``(grid, cell)``: the map, e/Å^3, and the cell (rows, Å).
    """
    lines = Path(path).read_text().splitlines()
    n_atoms = abs(int(lines[2].split()[0]))
    shape, axes = [], []
    for line in lines[3:6]:
        t = line.split()
        shape.append(int(t[0]))
        axes.append([float(v) for v in t[1:4]])
    cell = np.array(axes) * np.array(shape)[:, None] * BOHR
    values = np.array(" ".join(lines[6 + n_atoms :]).split(), dtype=float)
    return values.reshape(shape) / BOHR**3, cell
