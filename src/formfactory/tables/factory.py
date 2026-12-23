"""The form factors of a run: the one place that builds them, as a :class:`FormFactorBuild` says.

:func:`form_factors` selects the provider by ``ff`` (spherical atoms, a NoSpherA2 table or the ML
expansion) and builds it with the run's :class:`~formfactory.core.settings.Settings`. The routes
differ in the other fields of the build, which each route's workflow writes in place
(``form_factor_build``); ``formfactory fab`` and ``formfactory tsc`` take the defaults.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Literal

import numpy as np

from formfactory.core.device import parse_device
from formfactory.core.settings import Settings
from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.tables.read import directional_table_form_factors_from_arrays, table_form_factors

if TYPE_CHECKING:
    from formfactory.core.device import Comm
    from formfactory.formfactors.scattering.provider import FormFactors, FormFactorSource
    from formfactory.model.model import DensityModel
    from formfactory.structure.structure import Structure


@dataclass(frozen=True)
class FormFactorBuild:
    """How a route builds its form factors.

    Attributes:
        settings: The settings of the run for the structure (``Settings.at``); the radiation
            and those of the prediction apply.
        ff: Spherical atoms (``"iam"``), the ML expansion (``"ml"``) or a NoSpherA2 table
            (``"table"``).
        table: The table file of ``ff="table"``.
        lmax: Spherical-harmonic truncation order of the ML expansion.
        q_margin: Added to the largest ``|q|`` of the indices when the ML expansion is built,
            1/Å.
        ml_device: Where the ML form factors are evaluated; ``None`` is the device of the density
            model's grid sum (the CPU without CUDA).
        dispersion: Add the f' + i f'' of the model's ``SFAC`` and ``DISP`` cards (none for
            electrons).
        force_electron: The table and ML form factors are for electrons whatever the radiation
            setting, and the spherical atoms follow the wavelength of the structure they are
            built for.
        ml_table: Tabulate the ML form factors on the indices given and read them by index, as a
            table is read, instead of evaluating them at any scattering vector.
    """

    settings: Settings
    ff: Literal["iam", "ml", "table"] = "ml"
    table: str | None = None
    lmax: int = 12
    q_margin: float = 0.0
    ml_device: str | None = None
    dispersion: bool = False
    force_electron: bool = False
    ml_table: bool = False


def form_factors(
    build: FormFactorBuild,
    structure: Structure,
    hkl: np.ndarray,
    density: DensityModel | None = None,
    *,
    dist: Comm | None = None,
) -> FormFactorSource:
    """The per-atom form factors of a run for ``structure``, as its build says.

    ``ff="iam"`` gives spherical atoms from the ``SFAC`` of the model; ``ff="table"`` reads the
    ``table`` file; ``ff="ml"`` predicts the density at the geometry of ``structure`` and
    expands it up to the largest ``|q|`` of ``hkl`` plus ``q_margin``. With ``ml_table`` the ML
    form factors are tabulated on ``hkl`` instead. A table, and the tabulated ML form factors, are
    read by index (:class:`~formfactory.tables.lookup.IndexedTable`): an index the table lacks is
    read from its Friedel mate, F(000) is taken from the spherical atoms, and any other missing
    index is refused when it is looked up. The ML form factors are evaluated in complex128 on
    every device.

    Args:
        build: How the form factors are built.
        structure: The model at its current geometry (with the data's cell and wavelength in the
            dynamical route).
        hkl: The reflection indices the form factors are for, ``(n, 3)``.
        density: The loaded density model, for ``ff="ml"``.
        dist: This rank's place among the ranks that build the ML expansion together, or
            ``None``.

    Returns:
        A provider from scattering vectors ``(N, 3)`` (or, for a table, Miller indices) to the
        form factors of the atoms of the asymmetric unit, ``(N, n_atoms)``.
    """
    settings = build.settings
    radiation = "electron" if build.force_electron else settings.radiation

    def spherical(anomalous: bool) -> FormFactors:
        return iam_form_factors(
            structure, anomalous=anomalous, radiation=None if build.force_electron else radiation
        )

    def zero(q: np.ndarray) -> np.ndarray:
        return np.asarray(spherical(False)(q))

    if build.ff == "iam":
        return spherical(build.dispersion)
    if build.ff == "table":
        assert build.table is not None  # check() refuses --ff table without --table
        return table_form_factors(
            build.table, structure, anomalous=build.dispersion, radiation=radiation, zero=zero
        )
    import torch

    from formfactory.formfactors.partition.hirshfeld import grid_device
    from formfactory.formfactors.scattering.ml import expansion_parts, parts_form_factors

    assert density is not None  # --ff ml loads the density model
    q_max = float(np.linalg.norm(structure.cell.q(hkl), axis=1).max()) + build.q_margin
    parts = expansion_parts(
        structure,
        density,
        q_max,
        settings=replace(settings, radiation=radiation),
        lmax=build.lmax,
        dist=dist,
    )
    device = (
        parse_device(build.ml_device)
        if build.ml_device is not None
        else grid_device(density.device)
    )
    ml = parts_form_factors(
        parts, len(structure.atoms), radiation, device=device, dtype=torch.complex128
    )
    if build.ml_table:
        values = ml(structure.cell.q(hkl)).cpu().numpy()
        return directional_table_form_factors_from_arrays(hkl, values, structure.cell, zero=zero)
    if not build.dispersion or radiation == "electron":
        return ml
    disp = structure.dispersion
    dvec = torch.as_tensor(
        [disp.get(a.element.upper(), 0.0) for a in structure.atoms],
        dtype=torch.complex128,
        device=device,
    )
    return lambda q: ml(q) + dvec
