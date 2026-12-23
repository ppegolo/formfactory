"""Toy crystal and PETS2 file shared by the dynamical tests."""

from __future__ import annotations

from dataclasses import replace

import numpy as np
import torch
from helpers import electron_sfac, electron_sfac_cards

from formfactory.refine.dynamical.data import EDData, Frame
from formfactory.refine.dynamical.model import DynamicalModel
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.structure.cell import Cell
from formfactory.structure.structure import Atom, Structure
from formfactory.structure.symmetry import SymOps

WAVELENGTH = 0.0251

#: the values the toy tests rely on, which are not the defaults of DynamicalSettings
TOY_SETTINGS = dict(
    steps_per_degree=25.0,
    block=8,
    mosaic=0.0,
    thickness_model="crystal",
    thickness_profile="flat",
    thickness_points=1,
    precision="double",
)

PETS_FILE = """data_pets
_cell_length_a 10.00000
_cell_length_b 11.00000
_cell_length_c 12.00000
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_diffrn_radiation_wavelength 0.02510

loop_
_diffrn_zone_axis_id
_diffrn_zone_axis_u
_diffrn_zone_axis_v
_diffrn_zone_axis_w
_diffrn_zone_axis_precession_angle
_diffrn_zone_axis_alpha
_diffrn_zone_axis_beta
_diffrn_zone_axis_omega
_diffrn_zone_axis_scale
  1 0.00000 0.00000 1.00000 1.000 -1.000 0.0 0.0 1.0
  2 0.03000 0.00000 1.00000 1.000  1.000 0.0 0.0 1.0

loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_intensity_meas
_refln_intensity_sigma
_refln_zone_axis_id
  1 0 0 100.0 5.0 1
  0 1 0  80.0 4.0 1
  1 1 0  50.0 4.0 2
"""


def toy_structure() -> Structure:
    """One P1 cell with two atoms."""
    return Structure(
        cell=Cell(np.diag([10.0, 11.0, 12.0])),
        operations=SymOps.from_pairs([(np.eye(3), np.zeros(3))]),
        atoms=[
            Atom("C1", "C", np.array([0.1, 0.2, 0.3]), uiso=0.01),
            Atom("O1", "O", np.array([0.6, 0.4, 0.8]), uiso=0.02),
        ],
        sfac=("C", "O"),
        sfac_cards=electron_sfac_cards("SFAC C O\n"),
    )


def toy_data() -> EDData:
    """Two virtual frames with the same four reflections each, about the bisector of their beams."""
    hkl = np.array([[1, 0, 0], [0, 1, 0], [1, 1, 0], [2, 0, 0]])
    data = EDData(
        cell=Cell.from_parameters(10.0, 11.0, 12.0, 90.0, 90.0, 90.0),
        wavelength=WAVELENGTH,
        frames=[
            Frame(1, np.array([0.0, 0.0, 1.0]), 1.0, -1.0),
            Frame(2, np.array([0.03, 0.0, 1.0]), 1.0, 1.0),
        ],
        hkl=np.vstack([hkl, hkl]),
        intensity=np.full(8, 100.0),
        sigma=np.full(8, 5.0),
        frame_index=np.array([0, 0, 0, 0, 1, 1, 1, 1]),
    )
    axis = data.beam_directions().sum(0)
    return replace(data, frozen_axis=axis / np.linalg.norm(axis))


def toy_model(
    thickness: float,
    steps: float = 4.0,
    dtype: torch.dtype = torch.float64,
    structure: Structure | None = None,
    data: EDData | None = None,
    device: str = "cpu",
    **settings,
) -> DynamicalModel:
    """The toy crystal; ``settings`` override the :class:`DynamicalSettings` fields."""
    fields = dict(
        g_max=0.6,
        rsg_max=10.0,
        sg_refine=1.0,
        precision="double" if dtype == torch.float64 else "single",
    )
    return DynamicalModel(
        structure or toy_structure(),
        data or toy_data(),
        settings=DynamicalSettings(
            **{**TOY_SETTINGS, **fields, "steps_per_degree": steps, **settings}
        ),
        device=device,
        thickness=thickness,
    )


CLI_INS = electron_sfac("""TITL toy
CELL 0.0251 10.0 11.0 12.0 90 90 90
ZERR 1 0 0 0 0 0
LATT -1
SFAC C O
UNIT 1 1
C1 1 0.1 0.2 0.3 11.0 0.01
O1 2 0.6 0.4 0.8 11.0 0.02
HKLF 4
END
""")

CLI_PETS = """data_pets
_cell_length_a 10.0
_cell_length_b 11.0
_cell_length_c 12.0
_cell_angle_alpha 90.0
_cell_angle_beta 90.0
_cell_angle_gamma 90.0
_diffrn_radiation_wavelength 0.0251

loop_
_diffrn_zone_axis_id
_diffrn_zone_axis_u
_diffrn_zone_axis_v
_diffrn_zone_axis_w
_diffrn_zone_axis_precession_angle
_diffrn_zone_axis_alpha
_diffrn_zone_axis_beta
_diffrn_zone_axis_omega
_diffrn_zone_axis_scale
  1 0.0 0.0 1.0 1.0 -1.0 0.0 0.0 1.0
  2 0.03 0.0 1.0 1.0 1.0 0.0 0.0 1.0
  3 0.0 0.03 1.0 1.0 3.0 0.0 0.0 1.0

loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_intensity_meas
_refln_intensity_sigma
_refln_zone_axis_id
"""

CLI_HKL = [
    (*hkl, f) for f in (1, 2, 3) for hkl in [(1, 0, 0), (0, 1, 0), (1, 1, 0), (2, 0, 0), (0, 0, 2)]
]

#: the CLI tests' settings as library fields, and as ``formfactory refine dynamical`` flags
CLI_SETTINGS = dict(
    g_max=0.2,
    steps_per_degree=4.0,
    rsg_max=10.0,
    sg_refine=1.0,
    block=8,
    thickness_model="crystal",
    thickness_profile="flat",
    mosaic=0.0,
    precision="double",
)
CLI_FLAGS = [
    "--device",
    "cpu",
    "--thickness",
    "300",
    "--fix-thickness",
    "--cycles",
    "1",
    "--iterations",
    "5",
    *(
        arg
        for key, value in CLI_SETTINGS.items()
        for arg in (
            f"--{key.replace('_', '-')}",
            f"{value:g}" if isinstance(value, float) else str(value),
        )
    ),
]


def _pets(intensity):
    rows = (
        f"  {hkl[0]} {hkl[1]} {hkl[2]} {i:.6f} {max(0.05 * i, 0.1):.6f} {hkl[3]}\n"
        for hkl, i in zip(CLI_HKL, intensity, strict=True)
    )
    return CLI_PETS + "".join(rows)


def write_cli_inputs(root):
    """A model and PETS2 data simulated from a slightly different model of the same cell."""
    from formfactory.refine.dynamical.data import read_pets_dyn
    from formfactory.structure.shelx import read_shelx

    (root / "m.ins").write_text(CLI_INS)
    (root / "truth.ins").write_text(CLI_INS.replace("0.6 0.4 0.8", "0.62 0.41 0.79"))
    data_path = root / "d.cif_pets"
    data_path.write_text(_pets([100.0] * len(CLI_HKL)))
    model = DynamicalModel(
        read_shelx(root / "truth.ins"),
        read_pets_dyn(data_path),
        settings=DynamicalSettings(**CLI_SETTINGS),
        device="cpu",
        thickness=300.0,
    )
    with torch.no_grad():
        calc = model.intensities(checkpoint=False).numpy()
    intensity = np.zeros(len(CLI_HKL))
    intensity[model.used_index] = 1e5 * calc / calc.max()
    data_path.write_text(_pets(intensity))
    return root / "m.ins", data_path
