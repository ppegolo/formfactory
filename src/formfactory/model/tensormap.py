"""Reorder a model's TensorMap output into the auxiliary basis's coefficient order."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from formfactory.core.errors import InputError

if TYPE_CHECKING:
    from metatensor.torch import TensorMap


def tensormap_to_basis_tensors(tensor: TensorMap) -> list[torch.Tensor]:
    """Convert a TensorMap to a list of torch tensors in AuxBasis order, one per system.

    The tensors keep whatever autograd graph the model built, which is what
    ``DensityModel.predict_coefficients_torch`` needs.

    Args:
        tensor: TensorMap of density-fitting coefficients, keyed by angular momentum,
            inversion parity and atomic species.

    Returns:
        One tensor per system, coefficients sorted by atom index, angular momentum, radial
        channel and magnetic quantum number -- ``formfactory.model.basis.AuxBasis``'s order.

    Raises:
        InputError: A coefficient is NaN or infinite.
    """
    sys_list, atm_list, ang_list = [], [], []
    rad_list, m_list, val_list = [], [], []

    for key, block in tensor.items():
        angular = int(key[0])

        vals = block.values
        device = vals.device
        S, C, P = vals.shape

        sys_idx = block.samples.values[:, 0].to(device, dtype=torch.long)
        atm_idx = block.samples.values[:, 1].to(device, dtype=torch.long)
        rad_idx = block.properties.values[:, 0].to(device, dtype=torch.long)
        m_idx = block.components[0].values[:, 0].to(device, dtype=torch.long)

        # metatensor stores real-SH p components as (m=-1, 0, +1) = (py, pz, px); AuxBasis
        # expects (px, py, pz). m_idx is left untouched and acts as a stable sort key below,
        # so sorting by ascending m yields the already-permuted order.
        if angular == 1:
            vals = vals[:, [2, 0, 1], :]

        sys_grid = sys_idx.view(S, 1, 1).expand(S, C, P)
        atm_grid = atm_idx.view(S, 1, 1).expand(S, C, P)
        m_grid = m_idx.view(1, C, 1).expand(S, C, P)
        rad_grid = rad_idx.view(1, 1, P).expand(S, C, P)
        ang_grid = torch.full((S, C, P), angular, dtype=torch.long, device=device)

        sys_list.append(sys_grid.reshape(-1))
        atm_list.append(atm_grid.reshape(-1))
        ang_list.append(ang_grid.reshape(-1))
        rad_list.append(rad_grid.reshape(-1))
        m_list.append(m_grid.reshape(-1))
        val_list.append(vals.reshape(-1))

    if not val_list:
        return []

    sys_all = torch.cat(sys_list)
    atm_all = torch.cat(atm_list)
    ang_all = torch.cat(ang_list)
    rad_all = torch.cat(rad_list)
    m_all = torch.cat(m_list)
    val_all = torch.cat(val_list)
    if not torch.isfinite(val_all).all():
        raise InputError(
            f"the density model predicted {int((~torch.isfinite(val_all)).sum())} "
            "non-finite coefficients (NaN or infinite): the checkpoint is damaged or "
            "the model diverged on this structure"
        )

    # Sort by (sys, atm, ang, rad, m): sequential stable sorts, least significant key first.
    idx = torch.arange(len(val_all), device=device)
    idx = idx[torch.argsort(m_all[idx], stable=True)]
    idx = idx[torch.argsort(rad_all[idx], stable=True)]
    idx = idx[torch.argsort(ang_all[idx], stable=True)]
    idx = idx[torch.argsort(atm_all[idx], stable=True)]
    idx = idx[torch.argsort(sys_all[idx], stable=True)]

    sys_sorted = sys_all[idx]
    val_sorted = val_all[idx]

    changes = (sys_sorted[1:] != sys_sorted[:-1]).nonzero(as_tuple=True)[0] + 1
    result_tuple = torch.tensor_split(val_sorted, changes.cpu())
    return list(result_tuple)
