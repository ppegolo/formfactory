"""The physics and numerics of the dynamical calculation, which a ``DynamicalModel`` holds."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, fields
from typing import TYPE_CHECKING, Literal

import numpy as np

from formfactory.core.device import Precision
from formfactory.core.errors import InputError
from formfactory.refine.options import OPTIONS, D, check_option, default

if TYPE_CHECKING:
    from formfactory.refine.options import EngineSpec


@dataclass
class DynamicalSettings:
    """Cut-offs and integration of the dynamical calculation.

    The names follow Jana2020/Dyngo (and its ``.m42``) and the flags of ``formfactory refine
    dynamical``; the defaults are a ribbon thickness distribution, Jana's tilt law, a refined
    Gaussian beam spread and single precision:

    * ``g_max``: beams entering the Bloch matrix have ``|g| <= g_max`` (``gmax``);
    * ``sg_matrix``: ... and ``|S_g| <= sg_matrix`` at the integration point (``sgmax``);
    * ``sg_refine``: measured reflections are refined only if ``|S_g| <= sg_refine``
      (``sgmaxr``);
    * ``rsg_max``: ... and ``R_Sg = |S_g| / (|g_yz| phi_v) <= rsg_max`` (``csgmaxr``), with
      ``g_yz`` the component of ``g`` perpendicular to the rotation axis and ``phi_v`` the
      half-width of the frame. This is the criterion of Klar *et al.* (2023) that removes
      partially recorded reflections;
    * ``dsg_min``: ... and ``|g_yz| phi_v - |S_g| >= dsg_min`` (``dsgmin``);
    * ``steps_per_degree``: integration points across the frame's rotation range (Klar *et al.*
      recommend 25/deg to start and >= 50/deg as a final check);
    * ``absorption``: absorptive potential as a fraction ``a`` of the elastic one,
      ``U_g -> U_g (1 + i a)``; the default 0 (Jana's) keeps the structure matrix Hermitian.

    ``rsg_max``, ``dsg_min`` and ``g_max_refine`` are one number, or one per crystal when several
    crystals are merged; a list of one is the number.

    Raises:
        InputError: A field is not of the type or one of the choices of its option of
            ``formfactory refine dynamical``, or ``g_max_refine`` exceeds ``g_max``.
    """

    g_max: float = default("g_max", D)
    #: resolution cut-off of the reflections in the least squares (``None``: ``g_max``); one
    #: number, or one per crystal
    g_max_refine: float | Sequence[float] | None = default("g_max_refine", D)
    sg_matrix: float = default("sg_matrix", D)
    sg_refine: float = default("sg_refine", D)
    rsg_max: float | Sequence[float] = default("rsg_max", D)
    dsg_min: float | Sequence[float] = default("dsg_min", D)
    steps_per_degree: float = default("steps_per_degree", D)
    absorption: float = default("absorption", D)
    #: how the thickness varies from frame to frame. ``"crystal"``: one thickness per crystal;
    #: ``"tilt"``: Jana's ``thickcorr`` law for a plate tilted by the goniometer angle ``alpha``
    #: of the frame, ``t = t_c [C / cos(alpha) + (1 - C)]`` with one refinable ``C`` per crystal
    #: (``DynamicalModel.thickness_tilt``, 0 = no correction).
    thickness_model: Literal["crystal", "tilt"] = default("thickness_model", D)
    #: Gaussian angular spread of the incident beam, degrees, about the in-plane axis the frame
    #: rotation does not integrate over; 0 switches it off. Starting value of the refinable
    #: per-crystal ``DynamicalModel.mosaic``; two-node Gauss-Hermite quadrature (nodes
    #: ``+-sigma``, weights ``1/2``), so the cost doubles.
    mosaic: float = default("mosaic", D)
    #: The propagator, ``"eigh"`` (default, Hermitian eigendecomposition, fastest) or
    #: ``"matrix_exp"``, whose backward stays defined on the degenerate beam sets of a
    #: high-symmetry crystal (quartz), where ``eigh``'s eigenvector gauge is not.
    solver: Literal["eigh", "matrix_exp"] = default("solver", D)
    #: ``"flat"``, or the ribbon shape of the A71 Appendix A sampled by eq. (11),
    #: ``I = sum_i I(t_i) [F(t_i + d/2) - F(t_i - d/2)]``, over ``thickness_points`` intervals of
    #: ``[0, t]`` (lens cross-section, flatness f = t_max / D, eq. 18); ``t`` is the maximum
    #: thickness.
    thickness_profile: Literal["flat", "ribbon"] = default("thickness_profile", D)
    flatness: float = default("flatness", D)
    thickness_points: int = default("thickness_points", D)
    block: int = default("block", D)  # one (union) list
    #: every integration block's forward pass is gradient-checkpointed unless this is set (memory
    #: for compute: the full beam count needs the saving, but it triples wall time by recomputing
    #: every block's forward pass during backward);
    #: :meth:`~formfactory.refine.dynamical.model.DynamicalModel.intensities`/
    #: :meth:`~formfactory.refine.dynamical.model.DynamicalModel.residuals` accept a ``checkpoint``
    #: argument that overrides this per call.
    no_checkpoint: bool = default("no_checkpoint", D)
    #: the blocks are solved in batches of Bloch matrices
    #: (:class:`~formfactory.refine.dynamical.solver.BlochSolver`), each sized so that the
    #: estimated peak memory of its solve stays below this. The default is an eighth of the free
    #: device memory when the solver is built, and 2 GB on a CPU. The graph kept for the backward
    #: pass without checkpointing comes on top.
    gpu_memory: float | None = default("gpu_memory", D)
    precision: Precision = default("precision", D)

    @classmethod
    def of(cls, spec: EngineSpec) -> DynamicalSettings:
        """The settings of a run of ``formfactory refine dynamical`` that the class holds.

        Args:
            spec: The run.

        Returns:
            The settings.
        """
        return cls(**{f.name: spec[f.name] for f in fields(cls)})

    def __post_init__(self) -> None:
        """Coerce ``precision`` and a list of one cut-off to the number, and check every field.

        Raises:
            InputError: A field is refused by its option, or ``g_max_refine`` exceeds ``g_max``.
        """
        self.precision = Precision(self.precision)
        for field in fields(self):
            value = getattr(self, field.name)
            if value is None:
                continue
            per_crystal = OPTIONS[field.name].several is not None
            if per_crystal and not isinstance(value, Sequence):
                value = [value]
            check_option(field.name, value, D)
            if per_crystal and len(value) == 1:
                setattr(self, field.name, value[0])
        if self.g_max_refine is not None and np.max(self.g_max_refine) > self.g_max:
            raise InputError(
                f"g_max_refine {self.g_max_refine} exceeds g_max {self.g_max}: "
                "a refined reflection must be inside the beam cut-off"
            )
