"""Single-centre atomic integration grids: radial (Gauss-Chebyshev) x Lebedev.

Reproduces, node for node, the grids ``pyscf.dft.gen_grid.gen_atomic_grids`` builds with its
defaults (``radi_method=gauss_chebyshev``, ``prune=nwchem_prune``): the quadrature used for a
Hirshfeld atom's own integral, which needs no Becke molecular partition because the stockholder
weight already confines the integrand to one centre.

``gauss_chebyshev``, ``nwchem_prune`` and the grid and radii tables are adapted from PySCF
(Copyright 2014-2024 The PySCF Developers), licensed under the Apache License, Version 2.0
(``LICENSES/Apache-2.0.txt``). They have been changed: shapes, names and signatures differ and
positions are returned in Angstrom. PySCF's NOTICE is reproduced in ``NOTICE``.
"""

from __future__ import annotations

from functools import cache

import numpy as np
from scipy.integrate import lebedev_rule

from formfactory.structure.constants import BOHR

#: Lebedev quadrature orders ``n`` (odd, algebraic degree) and the point count ``m`` each gives,
#: as accepted by :func:`scipy.integrate.lebedev_rule`.
_LEBEDEV_ORDERS = (
    1,
    3,
    5,
    7,
    9,
    11,
    13,
    15,
    17,
    19,
    21,
    23,
    25,
    27,
    29,
    31,
    35,
    41,
    47,
    53,
    59,
    65,
    71,
    77,
    83,
    89,
    95,
    101,
    107,
    113,
    119,
    125,
    131,
)
_LEBEDEV_NGRID = (
    1,
    6,
    14,
    26,
    38,
    50,
    74,
    86,
    110,
    146,
    170,
    194,
    230,
    266,
    302,
    350,
    434,
    590,
    770,
    974,
    1202,
    1454,
    1730,
    2030,
    2354,
    2702,
    3074,
    3470,
    3890,
    4334,
    4802,
    5294,
    5810,
)
_NGRID_TO_ORDER = dict(zip(_LEBEDEV_NGRID, _LEBEDEV_ORDERS, strict=True))

#: Radial grid-point counts per (``level``, element period), ``pyscf.dft.gen_grid.RAD_GRIDS``.
_RAD_GRIDS = np.array(
    (
        (10, 15, 20, 30, 35, 40, 50),
        (30, 40, 50, 60, 65, 70, 75),
        (40, 60, 65, 75, 80, 85, 90),
        (50, 75, 80, 90, 95, 100, 105),
        (60, 90, 95, 105, 110, 115, 120),
        (70, 105, 110, 120, 125, 130, 135),
        (80, 120, 125, 135, 140, 145, 150),
        (90, 135, 140, 150, 155, 160, 165),
        (100, 150, 155, 165, 170, 175, 180),
        (200, 200, 200, 200, 200, 200, 200),
    )
)

#: Angular grid-point counts per (``level``, element period), ``pyscf.dft.gen_grid.ANG_ORDER``
#: already resolved through ``LEBEDEV_ORDER`` to a point count.
_ANG_GRIDS = np.array(
    (
        (50, 86, 110, 110, 110, 110, 110),
        (110, 194, 194, 194, 194, 194, 194),
        (194, 302, 302, 302, 302, 302, 302),
        (302, 302, 434, 434, 434, 434, 434),
        (434, 590, 590, 590, 590, 590, 590),
        (590, 770, 770, 770, 770, 770, 770),
        (770, 974, 974, 974, 974, 974, 974),
        (974, 1202, 1202, 1202, 1202, 1202, 1202),
        (1202, 1202, 1202, 1202, 1202, 1202, 1202),
        (1454, 1454, 1454, 1454, 1454, 1454, 1454),
    )
)

#: Nuclear-charge cutoffs between periods 1-7 of the periodic table.
_PERIOD_CUTOFFS = (2, 10, 18, 36, 54, 86, 118)

#: Bragg radii in Bohr indexed by atomic number, index 0 the dummy/ghost entry
#: (``pyscf.dft.radi.BRAGG_RADII``).
BRAGG_RADII = np.array(
    (
        3.779450359403999,
        0.6614041435977716,
        2.645616574391086,
        2.7401028806193395,
        1.984212430793315,
        1.6062672058803025,
        1.322808287195543,
        1.2283219809672903,
        1.133835674739037,
        0.9448630622825309,
        2.8345891868475928,
        3.4015070242171115,
        2.8345891868475928,
        2.3621576557063273,
        2.0786987370215684,
        1.8897261245650618,
        1.8897261245650618,
        1.8897261245650618,
        3.4015070242171115,
        4.157397474043137,
        3.4015070242171115,
        3.0235617993040993,
        2.645616574391086,
        2.551130268162834,
        2.645616574391086,
        2.645616574391086,
        2.645616574391086,
        2.551130268162834,
        2.551130268162834,
        2.551130268162834,
        2.551130268162834,
        2.4566439619345806,
        2.3621576557063273,
        2.1731850432498208,
        2.1731850432498208,
        2.1731850432498208,
        3.590479636673617,
        4.440856392727896,
        3.7794522491301237,
        3.4015070242171115,
        2.929075493075846,
        2.7401028806193395,
        2.7401028806193395,
        2.551130268162834,
        2.4566439619345806,
        2.551130268162834,
        2.645616574391086,
        3.0235617993040993,
        2.929075493075846,
        2.929075493075846,
        2.7401028806193395,
        2.7401028806193395,
        2.645616574391086,
        2.645616574391086,
        3.96842486158663,
        4.913287923869161,
        4.062911167814883,
        3.6849659429018704,
        3.4959933304453648,
        3.4959933304453648,
        3.4959933304453648,
        3.4959933304453648,
        3.4959933304453648,
        3.4959933304453648,
        3.4015070242171115,
        3.307020717988858,
        3.307020717988858,
        3.307020717988858,
        3.307020717988858,
        3.307020717988858,
        3.307020717988858,
        3.307020717988858,
        2.929075493075846,
        2.7401028806193395,
        2.551130268162834,
        2.551130268162834,
        2.4566439619345806,
        2.551130268162834,
        2.551130268162834,
        2.551130268162834,
        2.8345891868475928,
        3.590479636673617,
        3.4015070242171115,
        3.0235617993040993,
        3.590479636673617,
        2.7401028806193395,
        3.96842486158663,
    )
)


def _period(charge: int) -> int:
    """Period (0-based) of the element, pyscf's own indexing."""
    return int(sum(charge > cutoff for cutoff in _PERIOD_CUTOFFS))


def _gauss_chebyshev(n: int) -> tuple[np.ndarray, np.ndarray]:
    """Gauss-Chebyshev radial grid of ``n`` points: radii in Bohr and ``dr`` weights."""
    ln2 = 1.0 / np.log(2.0)
    fac = 16.0 / 3.0 / (n + 1)
    x1 = np.arange(1, n + 1) * np.pi / (n + 1)
    xi = (n - 1 - np.arange(n) * 2) / (n + 1.0) + (1 + 2.0 / 3 * np.sin(x1) ** 2) * np.sin(
        2 * x1
    ) / np.pi
    xi = (xi - xi[::-1]) / 2
    r = 1 - np.log(1 + xi) * ln2
    dr = fac * np.sin(x1) ** 4 * ln2 / (1 + xi)
    return r, dr


def _nwchem_prune(charge: int, radii_bohr: np.ndarray, n_ang: int) -> np.ndarray:
    """Angular point count per radial shell, NWChem pruning scheme, ``(n_rad,)``."""
    alphas = np.array(
        (
            (0.25, 0.5, 1.0, 4.5),
            (0.1667, 0.5, 0.9, 3.5),
            (0.1, 0.4, 0.8, 2.5),
        )
    )
    leb_ngrid = np.array(_LEBEDEV_NGRID[4:])
    if n_ang < 50:
        return np.full(len(radii_bohr), n_ang)
    if n_ang == 50:
        leb_l = np.array([1, 2, 2, 2, 1])
    else:
        idx = int(np.flatnonzero(leb_ngrid == n_ang)[0])
        leb_l = np.array([1, 3, idx - 1, idx, idx - 1])
    r_atom = BRAGG_RADII[charge] + 1e-200
    if charge <= 2:
        row = alphas[0]
    elif charge <= 10:
        row = alphas[1]
    else:
        row = alphas[2]
    place = ((radii_bohr / r_atom).reshape(-1, 1) > row).sum(axis=1)
    return leb_ngrid[leb_l[place]]


def _lebedev_grid(n_ang: int) -> tuple[np.ndarray, np.ndarray]:
    """Unit directions ``(n_ang, 3)`` and weights summing to 1 of a Lebedev grid, as pyscf's."""
    points, weights = lebedev_rule(_NGRID_TO_ORDER[n_ang])
    return np.ascontiguousarray(points.T), weights / (4.0 * np.pi)


@cache
def atomic_grid(charge: int, level: int) -> tuple[np.ndarray, np.ndarray]:
    """Single-centre quadrature grid of one element, pyscf's ``gen_atomic_grids`` defaults.

    Cached per element and level: the arrays are shared, and read-only.

    Args:
        charge: Nuclear charge of the element.
        level: pyscf grid level (higher = denser).

    Returns:
        Offsets from the nucleus in Angstrom, shape ``(n, 3)``, and quadrature weights in
        Bohr^3, shape ``(n,)``.
    """
    period = _period(charge)
    n_rad = int(_RAD_GRIDS[level, period])
    n_ang = int(_ANG_GRIDS[level, period])
    rad, dr = _gauss_chebyshev(n_rad)
    rad_weight = 4.0 * np.pi * rad**2 * dr
    angs = _nwchem_prune(charge, rad, n_ang)

    offsets, weights = [], []
    for n in sorted(set(angs.tolist())):
        directions, leb_weights = _lebedev_grid(n)
        idx = np.flatnonzero(angs == n)
        offsets.append(np.einsum("i,jk->ijk", rad[idx], directions).reshape(-1, 3))
        weights.append(np.einsum("i,j->ij", rad_weight[idx], leb_weights).ravel())
    grid = np.concatenate(offsets) * BOHR, np.concatenate(weights)
    for array in grid:
        array.flags.writeable = False
    return grid
