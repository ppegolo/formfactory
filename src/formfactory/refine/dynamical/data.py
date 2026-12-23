"""Frame-wise 3D ED data: virtual frames, reflections, and the Jana/PETS2/CrysAlisPro readers.

:class:`~formfactory.refine.dynamical.data.EDData` is what
:class:`~formfactory.refine.dynamical.model.DynamicalModel` refines against; the readers turn a
PETS2 ``*_dyn.cif_pets`` or a CrysAlisPro ``*_dyn.cif_cap``/``*.cif_od`` into one.
"""

from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import NoReturn

import gemmi
import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.cell import Cell
from formfactory.structure.reflections import given_hkl

log = logging.getLogger(__name__)

#: the leading columns every reader takes from a reflection loop
_REFLECTION_TAGS = (
    "_refln_intensity_meas",
    "_refln_intensity_sigma",
    "_refln_index_h",
    "_refln_index_k",
    "_refln_index_l",
)


def index_sphere(b: np.ndarray, radius: float) -> tuple[np.ndarray, np.ndarray]:
    """Every Miller index ``h`` with ``|B h| <= radius`` (Å^-1), and the index box half-widths.

    Args:
        b: Reciprocal Cartesian cell matrix, vectors as columns (``Cell.inverse``).
        radius: Cut-off, Å^-1.

    Returns:
        ``(hkl, limit)``: indices ``(n, 3)`` and the per-axis half-width of the box searched.
    """
    limit = np.ceil(radius * np.linalg.norm(np.linalg.inv(b), axis=1)).astype(int) + 1
    mesh = (
        np.mgrid[-limit[0] : limit[0] + 1, -limit[1] : limit[1] + 1, -limit[2] : limit[2] + 1]
        .reshape(3, -1)
        .T
    )
    return mesh[np.linalg.norm(mesh @ b.T, axis=1) <= radius], limit


def fit_rotation_axis(directions: np.ndarray, alpha: np.ndarray) -> np.ndarray:
    """Unit rotation axis from beam directions lying on a cone about it.

    The axis is normal to the plane of the differences between consecutive directions. When
    the differences span one line (two frames), the directions are taken to lie on a great
    circle, as they do when the axis is normal to the beam.

    Args:
        directions: Unit beam directions, one per frame, ``(n, 3)``.
        alpha: The frames' goniometer angle, degrees, ``(n,)``; it fixes the sign of the axis.

    Returns:
        The fitted unit rotation axis, ``(3,)``.

    Raises:
        InputError: The frames have one beam direction, which fixes no axis.
    """
    directions = np.asarray(directions, dtype=float)
    d = np.diff(directions, axis=0)
    _, singular, vh = np.linalg.svd(d, full_matrices=False)
    rank = int(np.sum(singular > singular.max(initial=0.0) * max(d.shape) * np.finfo(float).eps))
    if rank == 0:
        raise InputError(
            f"the {len(directions)} frames have one beam direction and fix no rotation axis"
        )
    axis = np.cross(vh[0], vh[1]) if rank > 1 else np.cross(directions.mean(axis=0), vh[0])
    sense = np.cross(directions[:-1], directions[1:]) @ axis
    if float(np.sum(sense * np.sign(np.diff(alpha)))) < 0:
        axis = -axis
    return axis / np.linalg.norm(axis)


@dataclass
class Frame:
    """One PETS2 virtual frame ("zone")."""

    index: int
    zone_axis: np.ndarray  # direct-space [u v w]
    precession: float  # half-width of the rotation interval, degrees
    alpha: float


@dataclass
class EDData:
    """Frame-wise (unmerged) 3D ED intensities, as a dynamical refinement needs them.

    ``zone_axis_basis`` says how each frame's direction triple is to be read: PETS2 writes a
    *direct*-space zone axis ``[u v w]``, CrysAlisPro a *reciprocal* triple ``(h k l)``. The two
    describe the same beam direction through different metrics, so the basis has to travel with
    the data. Merged crystals each have their own cell and basis, so their beam directions are
    stored in ``directions`` instead.
    """

    cell: Cell
    wavelength: float
    frames: list[Frame]
    hkl: np.ndarray  # (N, 3) int
    intensity: np.ndarray  # (N,)
    sigma: np.ndarray  # (N,)
    frame_index: np.ndarray  # (N,) 0-based index into ``frames``
    zone_axis_basis: str = "direct"
    #: which reflections share a scale factor.  Normally one scale per virtual frame (the
    #: default, ``frame_index``); a reduction that gives every reflection its own rocking range
    #: -- and so its own "frame" -- must group them differently or the scales absorb the data.
    scale_group: np.ndarray | None = None
    #: which crystal each *frame* belongs to.  Several crystals are routinely merged into one
    #: dynamical refinement (Klar *et al.* do it for carbamazepine, limaspermidine and albite);
    #: they share the structure but each has its own thickness.
    crystal: np.ndarray | None = None
    #: override ``rotation_axis``, for a data set whose frame directions were perturbed after
    #: the axis was fitted (e.g. ``formfactory.refine.dynamical.jana_io.apply_jana_geometry``): the
    #: perturbed directions no longer lie on one cone, so re-fitting from them is meaningless.
    #: One axis ``(3,)``, or one per crystal ``(n_crystals, 3)``.
    frozen_axis: np.ndarray | None = None
    #: unit beam direction per frame, Cartesian, ``(n_frames, 3)``; ``None`` reads each frame's
    #: ``zone_axis`` in ``cell`` and ``zone_axis_basis``.
    directions: np.ndarray | None = None
    #: per frame, ``True`` where the measured intensities are Lorentz-corrected integrated
    #: intensities (a CrysAlisPro ``.cif_od``), not raw per-frame integrals. The calculated
    #: intensity of such a reflection is the rotation integral times the Lorentz factor
    #: ``|g_yz|``, with ``g_yz`` perpendicular to the rotation axis; a per-frame scale cannot
    #: absorb this per-reflection factor. ``None``: no frame is.
    lorentz: np.ndarray | None = None

    @property
    def groups(self) -> np.ndarray:
        """Scale factor of each reflection, from ``scale_group`` if set, else ``frame_index``."""
        return self.frame_index if self.scale_group is None else self.scale_group

    @property
    def crystals(self) -> np.ndarray:
        """Which crystal each frame belongs to (``crystal``, else all zero)."""
        return np.zeros(len(self.frames), dtype=int) if self.crystal is None else self.crystal

    @property
    def n_frames(self) -> int:
        """Number of virtual frames."""
        return len(self.frames)

    def beam_directions(self) -> np.ndarray:
        """Unit beam direction per frame, Cartesian crystal frame.

        Returns:
            Unit beam directions, ``(n_frames, 3)``.
        """
        if self.directions is not None:
            return self.directions
        basis = self.cell.matrix.T if self.zone_axis_basis == "direct" else self.cell.inverse
        n = np.array([basis @ f.zone_axis for f in self.frames])
        return n / np.linalg.norm(n, axis=1)[:, None]

    def rotation_axis(self, crystal: int = 0) -> np.ndarray:
        """Goniometer axis, fitted from the frame directions of one crystal.

        Merged crystals sit on the holder in different orientations, so their frame directions
        do not lie on a common cone: the axis is fitted per crystal.

        Args:
            crystal: Which crystal's frames to fit.

        Returns:
            The crystal's ``frozen_axis`` if set, else the fitted unit rotation axis, shape
            ``(3,)``.
        """
        if self.frozen_axis is not None:
            return np.atleast_2d(self.frozen_axis)[crystal]
        mask = self.crystals == crystal
        alpha = np.array([f.alpha for f in self.frames])
        return fit_rotation_axis(self.beam_directions()[mask], alpha[mask])


def merge_ed_data(parts: list[EDData]) -> EDData:
    """One data set from several crystals of the same structure, one thickness each.

    The frames are concatenated and renumbered; ``crystal`` records which file each frame came
    from, and each part keeps its own scale groups, numbered after those of the parts before it.
    Each part's beam directions, rotation axis and Lorentz flags are taken in its own cell and
    basis. If any part has a ``frozen_axis``, the merged data freeze one axis per crystal.
    The structure factors and excitation errors use the cell of the first part (Jana likewise
    refines all crystals against one model); a warning names the cells when a parameter differs
    by more than 1e-4 relative.

    Args:
        parts: One :class:`~formfactory.refine.dynamical.data.EDData` per crystal.

    Returns:
        The merged data set; the part itself when there is one.

    Raises:
        InputError: The parts were measured at different wavelengths.
    """
    if len({p.wavelength for p in parts}) > 1:
        raise InputError(
            "the crystals were measured at different wavelengths "
            f"({', '.join(str(p.wavelength) for p in parts)}); one refinement needs "
            "one wavelength"
        )
    if len(parts) == 1:
        return parts[0]
    cells = np.array([np.r_[p.cell.lengths, p.cell.angles] for p in parts])
    if not np.allclose(cells, cells[0], rtol=1e-4, atol=0.0):
        log.warning(
            "the cells of the crystals differ, "
            + "; ".join(" ".join(f"{v:.4f}" for v in cell) for cell in cells)
            + ": the structure factors and excitation errors of every crystal are "
            "calculated in the cell of the first"
        )
    frames: list[Frame] = []
    hkl, intensity, sigma, index, crystal, groups = [], [], [], [], [], []
    group_offset = 0
    for which, part in enumerate(parts):
        offset = len(frames)
        groups.append(part.groups + group_offset)
        group_offset += int(part.groups.max()) + 1
        frames.extend(part.frames)
        crystal.extend([which] * len(part.frames))
        hkl.append(part.hkl)
        intensity.append(part.intensity)
        sigma.append(part.sigma)
        index.append(part.frame_index + offset)
    return EDData(
        cell=parts[0].cell,
        wavelength=parts[0].wavelength,
        frames=frames,
        hkl=np.concatenate(hkl),
        intensity=np.concatenate(intensity),
        sigma=np.concatenate(sigma),
        frame_index=np.concatenate(index),
        zone_axis_basis=parts[0].zone_axis_basis,
        scale_group=np.concatenate(groups),
        frozen_axis=(
            None
            if all(p.frozen_axis is None for p in parts)
            else np.array([p.rotation_axis() for p in parts])
        ),
        crystal=np.array(crystal),
        directions=np.concatenate([p.beam_directions() for p in parts]),
        lorentz=(
            None
            if all(p.lorentz is None for p in parts)
            else np.concatenate(
                [np.zeros(p.n_frames, bool) if p.lorentz is None else p.lorentz for p in parts]
            )
        ),
    )


class _DataFile:
    """The CIF block of a data file, whose refusals name the file and the format it was read as.

    Args:
        path: The file.
        kind: The format, as a refusal names it.

    Raises:
        InputError: The file is not a CIF of one data block.
    """

    def __init__(self, path: str | Path, kind: str) -> None:
        self.path, self.kind = path, kind
        try:
            self.block = gemmi.cif.read_file(str(path)).sole_block()
        except (RuntimeError, ValueError) as err:
            raise InputError(f"{path} is not a {kind} file: {err}") from None

    def refuse(self, what: str) -> NoReturn:
        """Refuse the file, which lacks something of its format.

        Args:
            what: The value or loop it lacks.

        Raises:
            InputError: Naming the file and its format.
        """
        raise InputError(f"{self.path} has no {what}: is it a {self.kind} file?")

    def number(self, tag: str) -> float:
        """The number of a value.

        Args:
            tag: The tag of the value.

        Returns:
            The number; the file is refused if it has none.
        """
        value = self.block.find_value(tag)
        if value is None:
            self.refuse(tag)
        return gemmi.cif.as_number(value)

    def cell(self, prefix: str = "_cell") -> Cell:
        """The cell of the values ``prefix_length_a`` ... ``prefix_angle_gamma``.

        Args:
            prefix: The prefix of the tags.

        Returns:
            The cell.
        """
        names = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
        return Cell.from_parameters(*(self.number(f"{prefix}_{n}") for n in names))

    def loop(self, *tags: str) -> np.ndarray:
        """The numeric columns of the loop that holds some tags, in the order of the tags.

        Args:
            *tags: Tags of one loop.

        Returns:
            One column per tag, ``(rows, len(tags))``; the file is refused if no loop holds the
            first tag or that loop lacks another.
        """
        loop = self.block.find_loop(tags[0]).get_loop()
        if loop is None:
            self.refuse(f"loop of {tags[0]}")
        written = [t.lower() for t in loop.tags]
        missing = [t for t in tags if t not in written]
        if missing:
            self.refuse(f"{', '.join(missing)} in the loop of {tags[0]}")
        values = np.array([gemmi.cif.as_number(v) for v in loop.values])
        return values.reshape(-1, loop.width())[:, [written.index(t) for t in tags]]


def read_pets_dyn(path: str | Path) -> EDData:
    """Read a PETS2 ``*_dyn.cif_pets`` (virtual frames + per-frame reflections).

    Args:
        path: The ``*_dyn.cif_pets`` file.

    Returns:
        The frame-wise data set.

    Raises:
        InputError: The file lacks a value or loop of the format, contains invalid Miller indices,
            or the ``data collection geometry`` of ``_diffrn_measurement_details`` is not
            continuous rotation.
    """
    cif = _DataFile(path, "PETS2 _dyn.cif_pets")
    details = gemmi.cif.as_string(cif.block.find_value("_diffrn_measurement_details") or "")
    geometry = re.search(r"data collection geometry:\s*(.*\S)", details)
    if geometry and geometry.group(1).lower() != "continuous rotation":
        raise InputError(
            f"{path}: the data collection geometry is {geometry.group(1)}; only "
            "continuous rotation data can be refined"
        )
    cell = cif.cell()
    wavelength = cif.number("_diffrn_radiation_wavelength")
    zone = cif.loop(
        *(f"_diffrn_zone_axis_{n}" for n in ("u", "v", "w", "id", "precession_angle", "alpha"))
    )
    refl = cif.loop(*_REFLECTION_TAGS, "_refln_zone_axis_id")
    frames = [
        Frame(
            index=int(row[3]),
            zone_axis=row[:3].copy(),
            precession=float(row[4]),
            alpha=float(row[5]),
        )
        for row in zone
    ]
    ids = {f.index: k for k, f in enumerate(frames)}
    return EDData(
        cell=cell,
        wavelength=wavelength,
        frames=frames,
        hkl=given_hkl(refl[:, 2:5], f"{path}: Miller indices"),
        intensity=refl[:, 0].copy(),
        sigma=refl[:, 1].copy(),
        frame_index=np.array([ids[int(z)] for z in refl[:, 5]]),
    )


def read_crysalis_od(path: str | Path) -> EDData:
    """Read a CrysAlisPro ``*.cif_od`` -- the file Olex2's N-beam module actually refines against.

    This is the raw reduction: a ``_diffrn_frame_*`` loop of the individual 0.1 deg frames
    (direction as a reciprocal triple, start/end angle, scale) and a reflection loop in which
    every reflection carries its own rocking range (``_refln_diffraction_start_angle``/
    ``_end_angle``) and a scale factor. Each reflection is modelled as its own one-reflection
    "frame", integrated over exactly that range, with its intensity divided by the reduction's
    scale so that one global scale is left to fit (``scale_group`` all zero). The beam direction
    at the mid-angle is interpolated from the frame table.

    Args:
        path: The ``*.cif_od`` file.

    Returns:
        The frame-wise data set, one "frame" per reflection.

    Raises:
        InputError: The file lacks a value or loop of the format, contains invalid Miller indices,
            or a reflection's mid-angle is outside the angles of the frame table.
    """
    cif = _DataFile(path, "CrysAlisPro .cif_od")
    cell = cif.cell()
    raw = cif.loop(*(f"_diffrn_frame_{n}" for n in ("start_angle", "end_angle", "h", "k", "l")))
    refl = cif.loop(
        *_REFLECTION_TAGS,
        "_refln_diffraction_start_angle",
        "_refln_diffraction_end_angle",
        "_refln_intensity_scale_factor",
    )
    mid = (raw[:, 0] + raw[:, 1]) / 2
    order = np.argsort(mid)
    mid, triples = mid[order], raw[order, 2:5]
    triples = triples / np.linalg.norm(triples, axis=1)[:, None]

    start, end = refl[:, 5], refl[:, 6]
    centre = (start + end) / 2
    covered = raw[:, :2]
    outside = (centre < covered.min()) | (centre > covered.max())
    if outside.any():
        raise InputError(
            f"{path}: {int(outside.sum())} reflections lie outside the "
            f"{covered.min()} to {covered.max()} deg of the frame table"
        )
    # linear interpolation of the (unit) frame directions, renormalised
    direction = np.empty((len(centre), 3))
    for i, a in enumerate(centre):
        j = int(np.clip(np.searchsorted(mid, a) - 1, 0, len(mid) - 2))
        w = (a - mid[j]) / (mid[j + 1] - mid[j])
        direction[i] = (1 - w) * triples[j] + w * triples[j + 1]
    direction /= np.linalg.norm(direction, axis=1)[:, None]

    scale = refl[:, 7]
    frames = [
        Frame(
            index=i + 1,
            zone_axis=direction[i],
            precession=float(abs(end[i] - start[i]) / 2),
            alpha=float(centre[i]),
        )
        for i in range(len(centre))
    ]
    return EDData(
        cell=cell,
        wavelength=cif.number("_diffrn_radiation_wavelength"),
        frames=frames,
        hkl=given_hkl(refl[:, 2:5], f"{path}: Miller indices"),
        intensity=refl[:, 0] / scale,
        sigma=refl[:, 1] / scale,
        frame_index=np.arange(len(centre)),
        zone_axis_basis="reciprocal",
        scale_group=np.zeros(len(centre), dtype=int),
        lorentz=np.ones(len(centre), dtype=bool),
    )


def read_crysalis_dyn(path: str | Path) -> EDData:
    """Read a CrysAlisPro ``*_dyn.cif_cap`` (virtual frames + per-frame reflections).

    Same content as a PETS2 ``*_dyn.cif_pets``, two differences: the frame direction is a
    *reciprocal* triple ``_diffrn_frame_h/k/l`` rather than a direct zone axis, and the
    geometry belongs to the ``_cell_oxdiff_*`` cell, not the refined ``_cell_*`` one.

    A file with missing format data or invalid Miller indices raises ``InputError``.

    Args:
        path: The ``*_dyn.cif_cap`` file.

    Returns:
        The frame-wise data set.
    """
    cif = _DataFile(path, "CrysAlisPro _dyn.cif_cap")
    cell = cif.cell("_cell_oxdiff" if cif.block.find_value("_cell_oxdiff_length_a") else "_cell")
    zone = cif.loop(
        *(f"_diffrn_frame_{n}" for n in ("h", "k", "l", "id", "precession_angle", "alpha"))
    )
    refl = cif.loop(*_REFLECTION_TAGS, "_refln_frame_id")
    frames = [
        Frame(
            index=int(row[3]),
            zone_axis=row[:3].copy(),
            precession=float(row[4]),
            alpha=float(row[5]),
        )
        for row in zone
    ]
    ids = {f.index: k for k, f in enumerate(frames)}
    return EDData(
        cell=cell,
        wavelength=cif.number("_diffrn_radiation_wavelength"),
        frames=frames,
        hkl=given_hkl(refl[:, 2:5], f"{path}: Miller indices"),
        intensity=refl[:, 0].copy(),
        sigma=refl[:, 1].copy(),
        frame_index=np.array([ids[int(z)] for z in refl[:, 5]]),
        zone_axis_basis="reciprocal",
    )
