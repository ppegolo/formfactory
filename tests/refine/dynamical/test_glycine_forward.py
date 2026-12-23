"""The deposited Jana2020 refinement of glycine, evaluated by the Bloch-wave model with spherical
atoms on the shipped PETS2 data, with no refinement."""

import re
from dataclasses import replace
from functools import cache
from pathlib import Path

import numpy as np
import pytest
import torch

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.refine.dynamical.bloch import r_factors
from formfactory.refine.dynamical.jana_io import (
    apply_jana_geometry,
    read_m42_zones,
    read_m50_cell,
    read_m90_intensities,
    remap_m90_intensities,
)
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.dynamical.workflow import build_model, read_ed_data
from formfactory.structure.experiment import load

DEPOSIT = Path(__file__).parents[3] / "docs" / "tutorials_data" / "glycine-dynamical"
#: R(obs) of the deposited model in Jana2020's listing (glycine_dyn.ref, cycle 0: 1247 observed
#: of 1540 reflections)
JANA_R_OBS = 0.0680


@cache
def _forward():
    """Observed and scaled calculated intensities, frame of each and the used flag of each frame.

    The settings are those of the deposit: its zone axes, cell and intensities, its reflection
    selection, one flat crystal of its thickness and no beam spread.
    """
    structure = load(DEPOSIT / "m.ins").structure
    data = apply_jana_geometry(
        read_ed_data([DEPOSIT / "aGly7gd_filter_dyn_s2m5.cif_pets"]),
        read_m42_zones(DEPOSIT / "glycine_dyn.m42"),
        cell=read_m50_cell(DEPOSIT / "glycine_dyn.m50"),
    )
    data, _ = remap_m90_intensities(data, read_m90_intensities(DEPOSIT / "glycine_dyn.m90"))
    settings = DynamicalSettings(
        rsg_max=0.7,
        dsg_min=0.0015,
        thickness_model="crystal",
        thickness_profile="flat",
        mosaic=0.0,
        steps_per_degree=60.0,
        no_checkpoint=True,
    )
    model = build_model(structure, data, settings, 401.9969, device="cpu")
    model.scattering = iam_form_factors(
        replace(structure, wavelength=float(data.wavelength)), anomalous=False
    )
    with torch.no_grad():
        _, scaled = model.residuals(checkpoint=False)
    used = np.array([zone.used for zone in read_m42_zones(DEPOSIT / "glycine_dyn.m42")])
    return (
        data.intensity[model.used_index],
        data.sigma[model.used_index],
        scaled.numpy().astype(float),
        data.frame_index[model.used_index],
        used,
    )


@pytest.mark.full
def test_the_deposited_model_gives_r_obs_6_89_percent_within_0_3_points_of_jana():
    obs, sigma, calc, frame, used = _forward()
    keep = used[frame]
    r_obs = r_factors(obs[keep], sigma[keep], calc[keep])["Robs"]
    assert abs(r_obs - 0.06891) < 5e-4
    assert abs(r_obs - JANA_R_OBS) < 3e-3


@pytest.mark.full
def test_the_zone_wr_correlates_with_the_jana_zone_r_above_0_9():
    """The ``.m42`` zone header holds Jana's wR(all) of the zone."""
    obs, sigma, calc, frame, used = _forward()
    text = (DEPOSIT / "glycine_dyn.m42").read_text()
    jana = np.array([float(r) for r in re.findall(r"^# Zone \d+ (\S+)$", text, re.M)])
    zones = [f for f in np.flatnonzero(used) if (frame == f).any()]
    ours = [r_factors(obs[frame == f], sigma[frame == f], calc[frame == f])["wRall"] for f in zones]
    assert len(zones) > 50
    assert np.corrcoef(ours, jana[zones])[0, 1] > 0.9
