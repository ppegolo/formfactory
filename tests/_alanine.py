"""The alanine-like toy structure and the reflection lists and sums the engine tests share."""

from dataclasses import replace

import numpy as np

from formfactory.structure.reflections import Reflections

INS = """TITL alanine-like, one riding hydrogen
CELL 0.71073 5.9279 12.2597 5.7939 90 90 90
LATT -1
SYMM 0.5+X,0.5-Y,-Z
SYMM -X,0.5+Y,0.5-Z
SYMM 0.5-X,-Y,0.5+Z
SFAC C H N O
UNIT 12 28 4 8
FVAR 1.0
O1    4    0.726744  0.083786  0.624365  11.00000  0.01668  0.01708 =
  0.01579  0.00149 -0.00066  0.00248
N1    3    0.647131  0.137532  0.183030  11.00000  0.01561  0.01603 =
  0.01418 -0.00113  0.00048  0.00111
C1    1    0.570000  0.200000  0.380000  11.00000  0.02000
AFIX 43
H1    2    0.480000  0.270000  0.380000  11.00000 -1.20000
AFIX 0
HKLF 4
END
"""

DISORDER_INS = INS.replace("FVAR 1.0", "FVAR 1.0 {fv}").replace(
    "HKLF 4",
    "PART 1\nO2    4    0.300000  0.400000  0.200000  21.00000  0.02000\n"
    "PART 2\nO3    4    0.350000  0.450000  0.300000 -21.00000  0.02000\nPART 0\nHKLF 4",
)


def hkl(d_min=0.9):
    rng = np.arange(-6, 7)
    hkl = np.array(np.meshgrid(rng, rng, rng, indexing="ij")).reshape(3, -1).T
    cell = np.diag([5.9279, 12.2597, 5.7939])
    d = 1 / np.linalg.norm(hkl / np.diag(cell), axis=1).clip(1e-9)
    return hkl[(d > d_min) & np.any(hkl != 0, axis=1)]


def unit(hkl):
    return Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl)))


def with_atom(structure, index, **changes):
    """``structure`` with the fields of atom ``index`` replaced."""
    atoms = list(structure.atoms)
    atoms[index] = replace(atoms[index], **changes)
    return replace(structure, atoms=tuple(atoms))
