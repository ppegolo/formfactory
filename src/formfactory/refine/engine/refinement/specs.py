"""The options of the engine by the part that owns them.

They are the arguments of :class:`~formfactory.refine.engine.refinement.core.Engine`.

:class:`TableSpec` and :class:`SolventSpec` configure the
:class:`~formfactory.refine.engine.refinement.kernel.Kernel`; :class:`RestraintSpec` and
:class:`Exact` the :class:`~formfactory.refine.engine.refinement.objective.Objective`.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import numpy as np

    from formfactory.refine.engine.refinement.density_response import DensityResponse


@dataclass(frozen=True)
class TableSpec:
    """Where the form-factor table is kept and in what precision.

    Attributes:
        dtype: ``"float32"`` or ``"float64"``, the dtype of the tabulated values; ``None``:
            ``"float64"`` under ``Precision.DOUBLE`` and ``"float32"`` otherwise.
        dir: Directory for the scratch file of a table too large for the device; ``None``: the
            system temporary directory.
    """

    dtype: str | None = None
    dir: str | Path | None = None


@dataclass(frozen=True)
class SolventSpec:
    """The bulk-solvent term of ``F_c``.

    SHELXL's diffuse solvent (``F_c`` times ``1 - g exp(-8 pi^2 U sin^2 theta / lambda^2)``, ``g``
    and ``U`` refined from the ``SWAT`` card) is refined when the
    :class:`~formfactory.refine.engine.refinement.problem.RefinementProblem` says so.

    Attributes:
        bounds: Whether the refinement holds ``g`` and ``U`` in the range of a solvent layer
            (``SWAT_G_RANGE`` and ``SWAT_U_RANGE`` of
            ``formfactory.refine.options``); SHELXL has no bounds.
        fab: ``(hkl, F)`` of a SHELXL ``.fab`` file (:func:`formfactory.tables.fab.read_fab`): a
            complex term per index (a solvent mask) added to ``F_c`` before the ``SWAT`` factor.
    """

    bounds: bool = True
    fab: tuple[np.ndarray, np.ndarray] | None = None


@dataclass(frozen=True)
class RestraintSpec:
    """The restraints of the objective.

    Attributes:
        geometry: Distance/planarity/equal-distance restraints
            (:mod:`formfactory.refine.engine.refinement.restraints`); ``None``: those of the
            problem's ``DFIX``/``DANG``/``SADI``/``FLAT`` cards, ``[]``: none.
        scaling: ``"goof"`` (restraints scaled by the mean weighted squared residual of the data,
            ``sum w dF^2 / n``, as SHELXL) or ``"none"`` (raw sum).
        adp: Whether the problem's ``RIGU``/``DELU``/``ISOR``/``SIMU`` restraints are made;
            ``False`` skips them.
    """

    geometry: list | None = None
    scaling: str = "goof"
    adp: bool = True


@dataclass(frozen=True)
class Exact:
    """The exact-gradient density term of the objective.

    Attributes:
        response: The
            :class:`~formfactory.refine.engine.refinement.density_response.DensityResponse` adding
            the density term; ``None``: no term.
        prox: Proximal esd (Å) on each macrocycle's move under ``response``.
    """

    response: DensityResponse | None = None
    prox: float = 0.01
