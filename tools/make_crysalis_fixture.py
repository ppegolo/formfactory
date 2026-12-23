"""Build the CrysAlisPro reader fixtures ``tests/data/crysalis`` from Zenodo record 16752042.

The record (Kumar, Suresh, Lanza, Wojciechowski, Trzybinski, Brazda, Palatinus & Dominiak,
CC-BY-4.0) holds the PETS2 reduction of a 3D electron-diffraction data set of L-tyrosine and its
Jana2020 refinements, no CrysAlisPro file. The two fixtures write numbers of the record in the
layout of the CrysAlisPro files that ``read_crysalis_od`` and ``read_crysalis_dyn`` read:

- ``tyr.cif_od`` (``data_xcalibur``): the first ``N_OD`` frames of ``tyrosine_f13_6.cif_pets``
  (0.3 deg each, from ``alpha - 0.15`` to ``alpha + 0.15``) and, for each frame, the reflection
  of highest I/sigma that PETS2 integrates on it among those that cross the Ewald sphere inside
  the table, with the rocking range ``crossing +- 0.15`` deg and the scale of its frame;
- ``tyr_dyn.cif_cap`` (``data_cap``): the first three virtual frames of
  ``tyrosine_f13_6_dyn.cif_pets`` and the three reflections of highest I/sigma of each, with the
  excitation error at the frame's angle and the crossing angle.

``_cell_*`` is the refined cell of the record's ``dynamical_IAM.cif`` (rounded to two decimals in
the ``.cif_cap``), ``_cell_oxdiff_*`` the cell of the PETS2 orientation matrix. A frame direction is
the PETS2 zone axis ``[uvw]`` as a reciprocal triple (``G [uvw]``, largest component 1). The Ewald
crossings follow from the orientation matrix of the ``.cif_pets`` files with the beam along ``-z``
and the rotation about ``+x`` by the frame angle, the geometry under which the PETS2 zone axes of
the record lie along the beam to within 0.35 deg.

Run from the repository, with the record unpacked in ``DIR`` (the folder ``L-tyrosine``):

    python tools/make_crysalis_fixture.py DIR
"""

import argparse
from pathlib import Path

import gemmi
import numpy as np

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "crysalis"
N_OD = 5
N_CAP = 3
HALF_WIDTH = 0.15
#: sample thickness (A) of the deposited dynamical refinement, ``dynamical_IAM.ref``
THICKNESS = 3000.6
CELL = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")


def _pets(path: Path) -> tuple[gemmi.cif.Block, np.ndarray, np.ndarray, np.ndarray]:
    """Block, orientation matrix, zone-axis rows and reflection rows of a ``.cif_pets`` file."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    ub = np.array(
        [
            [float(block.find_value(f"_diffrn_orient_matrix_UB_{i}{j}")) for j in (1, 2, 3)]
            for i in (1, 2, 3)
        ]
    )
    zones, refl = (
        np.array([[gemmi.cif.as_number(v) for v in row] for row in block.find(prefix, tags)])
        for prefix, tags in (
            (
                "_diffrn_zone_axis_",
                ["id", "u", "v", "w", "precession_angle", "alpha", "beta", "omega", "scale"],
            ),
            (
                "_refln_",
                [
                    "index_h",
                    "index_k",
                    "index_l",
                    "intensity_meas",
                    "intensity_sigma",
                    "zone_axis_id",
                ],
            ),
        )
    )
    return block, ub, zones, refl


def _reciprocal_triple(block: gemmi.cif.Block, uvw: np.ndarray) -> np.ndarray:
    """The direction ``[uvw]`` in the reciprocal basis, largest component 1."""
    cell = gemmi.UnitCell(*(gemmi.cif.as_number(block.find_value(f"_cell_{n}")) for n in CELL))
    a = np.array(cell.orth.mat.tolist())
    triple = a.T @ a @ uvw
    return triple / np.abs(triple).max()


def _rotated(ub: np.ndarray, hkl: np.ndarray, alpha: float) -> np.ndarray:
    """The reciprocal vector of ``hkl`` at frame angle ``alpha`` (deg), rotated about ``+x``."""
    c, s = np.cos(np.radians(alpha)), np.sin(np.radians(alpha))
    return np.array([[1, 0, 0], [0, c, -s], [0, s, c]]) @ ub @ hkl


def _crossing(ub: np.ndarray, hkl: np.ndarray, wavelength: float, near: float) -> float:
    """The frame angle (deg) closest to ``near`` at which ``hkl`` lies on the Ewald sphere."""
    g = ub @ hkl
    # beam along -z: g_z(alpha) = g_y sin(alpha) + g_z cos(alpha) = wavelength |g|^2 / 2
    r, phase = np.hypot(g[1], g[2]), np.arctan2(g[1], g[2])
    angles = np.degrees(phase + np.array([1, -1]) * np.arccos(wavelength * (g @ g) / 2 / r))
    angles = (angles + 180) % 360 - 180
    return float(angles[np.argmin(np.abs(angles - near))])


def _excitation_error(ub: np.ndarray, hkl: np.ndarray, wavelength: float, alpha: float) -> float:
    """``(k^2 - |k + g|^2) / 2k`` (1/A) of ``hkl`` at frame angle ``alpha``, beam along -z."""
    k = np.array([0.0, 0.0, -1.0 / wavelength])
    kg = k + _rotated(ub, hkl, alpha)
    return float((k @ k - kg @ kg) / (2 / wavelength))


def _strongest(refl: np.ndarray, n: int) -> np.ndarray:
    """The ``n`` rows of highest I/sigma, in file order."""
    return refl[np.sort(np.argsort(-refl[:, 3] / refl[:, 4], kind="stable")[:n])]


def _header(name: str, cell: list[str], oxdiff: list[str], extra: list[str]) -> list[str]:
    return [
        f"data_{name}",
        *(f"_cell_{n:<27s}{v} " for n, v in zip(CELL, cell[:6], strict=True)),
        *cell[6:],
        *(f"_cell_oxdiff_{n:<20s}{v} " for n, v in zip(CELL, oxdiff[:6], strict=True)),
        *oxdiff[6:],
        *extra,
    ]


def main() -> None:
    """Write the two fixture files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("record", type=Path, help="the unpacked folder L-tyrosine of the record")
    args = parser.parse_args()
    reduction = args.record / "Data_reduction&processing"
    kin, ub, frames, refl = _pets(reduction / "tyrosine_f13_6.cif_pets")
    dyn, ub_dyn, vframes, vrefl = _pets(reduction / "tyrosine_f13_6_dyn.cif_pets")
    refined = gemmi.cif.read_file(str(args.record / "CIF_files" / "dynamical_IAM.cif"))
    refined = refined.find_block("I")
    wavelength = gemmi.cif.as_number(kin.find_value("_diffrn_radiation_wavelength"))
    cell = [refined.find_value(f"_cell_{n}") for n in CELL]
    pets_cell = [kin.find_value(f"_cell_{n}") for n in CELL]
    oxdiff = [f"{gemmi.cif.as_number(v):.5f}" for v in pets_cell]
    used, low, high = (
        kin.find_value(f"_cell_measurement_{n}") for n in ("reflns_used", "theta_min", "theta_max")
    )
    measurement = [
        f"_cell_measurement_theta_min     {float(low):.4f}",
        f"_cell_measurement_theta_max     {float(high):.4f}",
    ]

    frames = frames[:N_OD]
    start, end = frames[:, 5] - HALF_WIDTH, frames[:, 5] + HALF_WIDTH
    rows = []
    for frame in frames:
        on = refl[refl[:, 5] == frame[0]]
        inside = [start[0] <= _crossing(ub, row[:3], wavelength, frame[5]) <= end[-1] for row in on]
        rows += list(_strongest(on[inside], 1))
    lines = _header(
        "xcalibur",
        [
            *cell,
            f"_cell_volume                    {refined.find_value('_cell_volume')} ",
            "_cell_formula_units_Z           4",
            f"_cell_measurement_reflns_used   {used}",
            *measurement,
        ],
        [
            *oxdiff,
            f"_cell_oxdiff_volume                    "
            f"{gemmi.cif.as_number(kin.find_value('_cell_volume')):.2f} ",
            f"_cell_oxdiff_measurement_reflns_used   {used}",
        ],
        [
            f"_diffrn_radiation_wavelength {wavelength:.5f}",
            "loop_",
            *(
                f"_diffrn_frame_{t}"
                for t in ("id", "h", "k", "l", "start_angle", "end_angle", "scale")
            ),
        ],
    )
    for frame, a, b in zip(frames, start, end, strict=True):
        triple = " ".join(f"{v:8.5f}" for v in _reciprocal_triple(kin, frame[1:4]))
        lines.append(f"{int(frame[0]):4d} {triple} {a:8.3f} {b:8.3f} {frame[8]:8.3f}")
    lines += [
        "loop_",
        *(
            f"_refln_{t}"
            for t in (
                "index_h",
                "index_k",
                "index_l",
                "intensity_meas",
                "intensity_sigma",
                "frame_id",
                "diffraction_start_angle",
                "diffraction_end_angle",
                "intensity_scale_factor",
            )
        ),
    ]
    for row in rows:
        frame = frames[int(row[5]) - 1]
        centre = _crossing(ub, row[:3], wavelength, frame[5])
        lines.append(
            f"{int(row[0]):4d} {int(row[1]):3d} {int(row[2]):3d} {row[3]:11.2f} "
            f"{row[4]:11.2f} {int(row[5]):5d} {centre - HALF_WIDTH:8.3f} "
            f"{centre + HALF_WIDTH:8.3f} {frame[8]:8.3f}"
        )
    (OUT / "tyr.cif_od").write_text("\n".join(lines) + "\n")

    vframes = vframes[:N_CAP]
    lines = _header(
        "cap",
        [f"{gemmi.cif.as_number(v):.2f}" for v in cell]
        + [
            "_cell_volume                    "
            f"{gemmi.cif.as_number(refined.find_value('_cell_volume')):.0f} ",
            "_cell_formula_units_Z           4",
            *measurement,
        ],
        [
            *oxdiff,
            f"_cell_oxdiff_volume                    "
            f"{gemmi.cif.as_number(dyn.find_value('_cell_volume')):.2f} ",
            f"_cell_oxdiff_measurement_reflns_used   {used}",
        ],
        [
            "_exptl_absorpt_correction_type            none",
            f"_oxdiff_exptl_crystal_thickness             {THICKNESS:.1f}",
            "_diffrn_source 'transmission electron microscope'",
            "_diffrn_radiation_probe electron",
            "_diffrn_radiation_type 'transmission electron microscope'",
            f"_diffrn_radiation_wavelength {wavelength:.5f}",
            "loop_",
            *(
                f"_diffrn_frame_{t}"
                for t in (
                    "id",
                    "h",
                    "k",
                    "l",
                    "precession_angle",
                    "alpha",
                    "beta",
                    "omega",
                    "scale",
                )
            ),
        ],
    )
    for frame in vframes:
        triple = " ".join(f"{v:8.5f}" for v in _reciprocal_triple(dyn, frame[1:4]))
        lines.append(
            f"{int(frame[0]):4d} {triple} {frame[4]:8.3f} "
            f"{frame[5]:8.3f} {frame[6]:8.3f} {frame[7]:8.3f} {frame[8]:8.3f}"
        )
    lines += [
        "loop_",
        *(
            f"_refln_{t}"
            for t in (
                "index_h",
                "index_k",
                "index_l",
                "intensity_meas",
                "intensity_sigma",
                "frame_id",
                "excitation_error_sg",
                "diffraction_angle_rad",
            )
        ),
    ]
    for frame in vframes:
        for row in _strongest(vrefl[vrefl[:, 5] == frame[0]], N_CAP):
            sg = _excitation_error(ub_dyn, row[:3], wavelength, frame[5])
            angle = _crossing(ub_dyn, row[:3], wavelength, frame[5])
            lines.append(
                f"{int(row[0]):4d} {int(row[1]):3d} {int(row[2]):3d} {row[3]:11.2f} "
                f"{row[4]:11.2f} {int(row[5]):5d} {sg:8.5f} {angle:8.3f}"
            )
    (OUT / "tyr_dyn.cif_cap").write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
