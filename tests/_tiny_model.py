"""A random-weight metatomic density model, for the tests that exercise the model's plumbing.

It has the real checkpoint's interface: the ``mtt::rho_c_jfit_coulomb`` per-atom output keyed by
``(o3_lambda, o3_sigma, atom_type)`` with one ``n`` property per radial function of
def2-universal-jfit, one full neighbour list, and the ``charge`` a conditioned model reads. Its
coefficients are an equivariant function of the neighbour vectors (real solid harmonics in the
basis's own convention, smooth in the positions), with seeded weights: each atom carries its
neutral electron count, the charge is spread over the atoms, and every other term integrates to
zero, so the raw prediction already holds the target electron count. Nothing about it is
physical.
"""

import math
from pathlib import Path
from typing import Dict, List, Optional  # noqa: UP035

import numpy as np
import torch
from metatensor.torch import Labels, TensorBlock, TensorMap
from metatomic.torch import (
    AtomisticModel,
    ModelCapabilities,
    ModelMetadata,
    ModelOutput,
    NeighborListOptions,
    System,
)

from formfactory.model.basis import AuxBasis, cartesian_powers, effective_charge
from formfactory.model.charge import s_integrals

HEAD = "mtt::rho_c_jfit_coulomb"
#: H to Bi; Po (84) stays out, as an element the model was not trained on
TYPES = list(range(1, 84))
CUTOFF = 4.0
SEED = 20261102


class TinyDensity(torch.nn.Module):
    """Per-atom coefficients from the neighbour vectors, with fixed random weights.

    Args:
        n_radial: Radial functions per type and angular momentum, shape ``(n_types, l_max + 1)``.
        base: Neutral ``l = 0`` coefficients per type, shape ``(n_types, n_max)``.
        unit: ``l = 0`` coefficients of one electron per type, shape ``(n_types, n_max)``.
        weights: Radial weights of the neighbour term, ``(n_types, l_max + 1, n_max)``.
        charged: Change of ``weights`` per unit charge, same shape.
        factors: Indices into ``(x, y, z, 1)`` whose product is each monomial,
            shape ``(l_max + 1, n_cart_max, l_max)``.
        cart2sph: Monomials to real solid harmonics in the model's ``m`` order,
            shape ``(l_max + 1, n_cart_max, 2 l_max + 1)``.
    """

    def __init__(
        self,
        n_radial: torch.Tensor,
        base: torch.Tensor,
        unit: torch.Tensor,
        weights: torch.Tensor,
        charged: torch.Tensor,
        factors: torch.Tensor,
        cart2sph: torch.Tensor,
    ) -> None:
        super().__init__()
        self.head = HEAD
        self.cutoff = CUTOFF
        self.l_max = n_radial.shape[1] - 1
        self.register_buffer("n_radial", n_radial)
        self.register_buffer("base", base)
        self.register_buffer("unit", unit)
        self.register_buffer("weights", weights)
        self.register_buffer("charged", charged)
        self.register_buffer("factors", factors)
        self.register_buffer("cart2sph", cart2sph)
        index = torch.full((max(TYPES) + 1,), -1, dtype=torch.long)
        index[torch.tensor(TYPES)] = torch.arange(len(TYPES))
        self.register_buffer("type_index", index)
        self.neighbors = NeighborListOptions(cutoff=CUTOFF, full_list=True, strict=True)

    def requested_neighbor_lists(self) -> list[NeighborListOptions]:
        return [self.neighbors]

    def _coefficients(self, system: System) -> list[torch.Tensor]:
        """Coefficients of every atom, one ``(n_atoms, 2l + 1, n_max)`` tensor per ``l``."""
        dtype = torch.float64
        rows = self.type_index[system.types.to(torch.long)]
        pairs = system.get_neighbor_list(self.neighbors)
        first = pairs.samples.column("first_atom").to(torch.long)
        vectors = pairs.values.reshape(-1, 3).to(dtype)
        r = torch.linalg.norm(vectors, dim=1)
        smooth = torch.exp(-0.5 * r**2) * 0.5 * (torch.cos(math.pi * r / self.cutoff) + 1)
        ones = torch.ones((len(r), 1), dtype=dtype, device=r.device)
        direction = torch.cat([vectors / r[:, None], ones], dim=1)
        charge = 0.0
        if "charge" in system.known_data():
            charge = float(system.get_data("charge").block().values[0, 0])
        n_atoms = system.positions.shape[0]
        out: list[torch.Tensor] = []
        for ell in range(self.l_max + 1):
            n_cart = (ell + 1) * (ell + 2) // 2
            monomials = direction[:, self.factors[ell, :n_cart]].prod(dim=-1)
            harmonics = monomials @ self.cart2sph[ell, :n_cart, : 2 * ell + 1].to(dtype)
            environment = torch.zeros((n_atoms, 2 * ell + 1), dtype=dtype, device=r.device)
            environment = environment.index_add(0, first, smooth[:, None] * harmonics)
            radial = self.weights[rows, ell] + charge * self.charged[rows, ell]
            coefficients = environment[:, :, None] * radial[:, None].to(dtype)
            if ell == 0:
                coefficients = (
                    coefficients
                    + (self.base[rows] - charge / n_atoms * self.unit[rows]).to(dtype)[:, None]
                )
            out.append(coefficients)
        return out

    # metatomic checks this signature for the typing names
    def forward(
        self,
        systems: List[System],  # noqa: UP006
        outputs: Dict[str, ModelOutput],  # noqa: UP006
        selected_atoms: Optional[Labels],  # noqa: UP045
    ) -> Dict[str, TensorMap]:  # noqa: UP006
        if self.head not in outputs:
            return {}
        dtype = systems[0].positions.dtype
        device = systems[0].positions.device
        per_system = [self._coefficients(system) for system in systems]
        present = torch.unique(torch.cat([system.types for system in systems])).to(torch.long)
        keys: list[list[int]] = []
        blocks: list[TensorBlock] = []
        for ell in range(self.l_max + 1):
            for atom_type in torch.jit.annotate(list[int], present.tolist()):
                n = int(self.n_radial[self.type_index[atom_type], ell])
                if n == 0:
                    continue
                samples: list[torch.Tensor] = []
                values: list[torch.Tensor] = []
                for index, system in enumerate(systems):
                    atoms = torch.nonzero(system.types == atom_type).reshape(-1)
                    sample = torch.stack([torch.full_like(atoms, index), atoms], dim=1)
                    samples.append(sample.to(torch.int32))
                    values.append(per_system[index][ell][atoms, :, :n])
                mu = torch.arange(-ell, ell + 1, dtype=torch.int32, device=device)
                blocks.append(
                    TensorBlock(
                        values=torch.cat(values).to(dtype),
                        samples=Labels(["system", "atom"], torch.cat(samples)),
                        components=[Labels(["o3_mu"], mu.reshape(-1, 1))],
                        properties=Labels(
                            ["n"], torch.arange(n, dtype=torch.int32, device=device).reshape(-1, 1)
                        ),
                    )
                )
                keys.append([ell, 1, atom_type])
        key_labels = Labels(
            ["o3_lambda", "o3_sigma", "atom_type"],
            torch.tensor(keys, dtype=torch.int32, device=device),
        )
        return {self.head: TensorMap(key_labels, blocks)}


def _parameters(missing: dict[int, float]) -> dict[str, torch.Tensor]:
    """Basis layout and seeded weights of :class:`TinyDensity`, ``missing`` electrons short."""
    rng = np.random.default_rng(SEED)
    bases = [AuxBasis.build(np.array([z])) for z in TYPES]
    l_max = max(int(b.shell_l.max()) for b in bases)
    n_radial = np.array(
        [[int((b.shell_l == ell).sum()) for ell in range(l_max + 1)] for b in bases]
    )
    n_max = int(n_radial.max())
    base, unit = np.zeros((2, len(TYPES), n_max))
    weights, charged = 0.1 * rng.normal(size=(2, len(TYPES), l_max + 1, n_max))
    for row, (z, basis) in enumerate(zip(TYPES, bases, strict=True)):
        s = s_integrals(basis)[basis.shell_offset[basis.shell_l == 0]]
        n = len(s)
        positive = rng.uniform(0.5, 1.5, size=n)
        unit[row, :n] = positive / (s @ positive)
        base[row, :n] = (effective_charge(z) - missing.get(z, 0.0)) * unit[row, :n]
        for radial in (weights[row, 0, :n], charged[row, 0, :n]):
            radial -= (s @ radial) / (s @ s) * s
    n_cart = (l_max + 1) * (l_max + 2) // 2
    factors = np.full((l_max + 1, n_cart, max(l_max, 1)), 3)
    cart2sph = np.zeros((l_max + 1, n_cart, 2 * l_max + 1))
    for ell in range(l_max + 1):
        for c, powers in enumerate(cartesian_powers(ell)):
            picked = [axis for axis, p in enumerate(powers) for _ in range(p)]
            factors[ell, c, : len(picked)] = picked
        matrix = bases[0].cart2sph(ell)
        # metatensor orders l = 1 as (y, z, x), the basis as (x, y, z)
        cart2sph[ell, : len(matrix), : 2 * ell + 1] = matrix[:, [1, 2, 0]] if ell == 1 else matrix
    return {
        "n_radial": torch.tensor(n_radial),
        **{
            name: torch.tensor(value, dtype=torch.float64)
            for name, value in (
                ("base", base),
                ("unit", unit),
                ("weights", weights),
                ("charged", charged),
                ("cart2sph", cart2sph),
            )
        },
        "factors": torch.tensor(factors),
    }


def write_tiny_model(path: Path, missing: dict[int, float] | None = None) -> Path:
    """Export :class:`TinyDensity` to ``path`` and return it.

    ``missing`` maps an atomic number to the electrons each atom of it lacks in the raw prediction.
    """
    module = TinyDensity(**_parameters(missing or {})).eval()
    capabilities = ModelCapabilities(
        outputs={HEAD: ModelOutput(sample_kind="atom")},
        atomic_types=TYPES,
        interaction_range=CUTOFF,
        length_unit="angstrom",
        supported_devices=["cpu", "cuda"],
        dtype="float32",
    )
    metadata = ModelMetadata(name="tiny random density model")
    AtomisticModel(module, metadata, capabilities).save(str(path))
    return path
