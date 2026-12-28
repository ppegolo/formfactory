"""The ML density to form-factor loop.

The unit cell (or, with ``unit="molecule"``, each molecule of the asymmetric unit in isolation) is
predicted with a :class:`~formfactory.model.model.DensityModel`, and every atom of the asymmetric
unit gets the form factor of its own copy: the Hirshfeld (stockholder) split NoSpherA2/Tonto use,
expanded in spherical harmonics up to ``lmax`` and tabulated on ``|q|``. Disorder is handled by
configurations (``formfactory.structure.symmetry.configurations``): the cell is built from the
PART-0 atoms, the independent PART blocks and one alternate conformer per disordered site, and
each atom takes its form factor from a configuration that contains it. Waters deposited without
hydrogens (oxygens bonded to nothing) are left out of the prediction, which would give them
spurious electrons taken from their neighbours, and scatter as the spherical O of the model's own
IAM table.

With ``unit="cell"``, a ``fragment`` setting predicts some atoms of the asymmetric unit instead as
an isolated hydrogen-capped molecule with its own charge and spin, and their form factors come
from that prediction: a metal site whose spin the one prediction of the cell cannot carry.
"""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterator
from typing import TYPE_CHECKING, NamedTuple, Protocol, cast

import numpy as np
import torch

from formfactory.core.device import Comm, parse_device
from formfactory.core.errors import InputError
from formfactory.core.experimental import warn_experimental
from formfactory.core.settings import (
    FragmentSpec,
    Settings,
    given_settings,
    parse_fragment,
)
from formfactory.formfactors.partition.hirshfeld import grid_device, hirshfeld_expansion
from formfactory.formfactors.partition.ri import RIExpansion
from formfactory.formfactors.scattering.domain import check_prediction
from formfactory.formfactors.scattering.ecp import ecp_core_form_factors
from formfactory.formfactors.scattering.fragment import (
    CappedFragment,
    bond_shell,
    capped_fragment,
    find_atom,
    symmetry_bonded_atoms,
)
from formfactory.formfactors.scattering.iam import iam_form_factors, mott_bethe
from formfactory.formfactors.scattering.provider import FormFactors, KindProvider
from formfactory.model.density import RIDensity
from formfactory.model.model import build_system, given_model
from formfactory.structure.geometry import cell_system, molecule_components
from formfactory.structure.structure import Structure, given_structure
from formfactory.structure.symmetry import configurations

if TYPE_CHECKING:
    from formfactory.model.model import DensityModel
    from formfactory.structure.geometry import CellSystem

log = logging.getLogger(__name__)


class _SphericalAtoms:
    """The spherical-atom form factors of the structure's own IAM table (bare waters' O).

    Args:
        structure: Parsed SHELX model.
        columns: Index in the asymmetric unit of each atom.
        radiation: ``"xray"`` or ``"electron"``.
    """

    def __init__(self, structure: Structure, columns: list[int], radiation: str) -> None:
        self.columns = columns
        self._iam = cast(
            "KindProvider", iam_form_factors(structure, anomalous=False, radiation=radiation)
        )

    def evaluator(self, device: str, dtype: torch.dtype) -> Callable[[np.ndarray], torch.Tensor]:
        """The evaluation of the form factors at ``q``, as a complex tensor on ``device``.

        Args:
            device: Torch device of the result.
            dtype: ``torch.complex128`` or ``torch.complex64``.

        Returns:
            A callable of scattering vectors, Å⁻¹, shape ``(N, 3)``, returning the form factors
            of the radiation of the model (electrons, or Å for electron diffraction), shape
            ``(N, n_atoms)``.
        """
        kinds = self._iam.atom_types[self.columns]
        return lambda q: torch.as_tensor(self._iam.by_type(q)[:, kinds], dtype=dtype, device=device)


class Expansion(Protocol):
    """Atomic form factors that can be evaluated at any ``q`` up to some limit."""

    def evaluator(self, device: str, dtype: torch.dtype) -> Callable[[np.ndarray], torch.Tensor]:
        """The evaluation of the form factors at ``q``, as a complex tensor on ``device``.

        Args:
            device: Torch device of the result.
            dtype: ``torch.complex128`` or ``torch.complex64``.

        Returns:
            A callable of scattering vectors, Å⁻¹, shape ``(N, 3)``, returning the X-ray form
            factors in electrons, shape ``(N, n_atoms)``.
        """
        ...


def build_expansion(
    density: RIDensity,
    q_max: float,
    *,
    partition: str,
    cell: np.ndarray | None,
    device: str,
    lmax: int,
    atoms: np.ndarray,
    dist: Comm | None = None,
) -> Expansion:
    """One configuration's or molecule's expansion, Hirshfeld (split across ``dist``) or RI.

    Args:
        density: The predicted density of the configuration or molecule.
        q_max: Highest ``|q|`` (Å⁻¹) the expansion will be asked to evaluate.
        partition: ``"hirshfeld"``, the stockholder split on an atomic grid, or ``"ri"``, every
            auxiliary function assigned to the atom it is centred on (``cell``, ``device``,
            ``lmax`` and ``dist`` have no effect).
        cell: Lattice vectors as rows (Å) for a periodic Hirshfeld partition; ``None`` for a
            molecule.
        device: Torch device for the projection onto spherical harmonics; ``"cpu"`` runs it
            atom by atom.
        lmax: Spherical-harmonic truncation order of the Hirshfeld expansion.
        atoms: Indices of the atoms whose expansion is wanted.
        dist: This rank's place among the ranks sharing the atoms (Hirshfeld only); ``None`` to
            expand them all here.

    Returns:
        The expansion of ``atoms``: a
        :class:`~formfactory.formfactors.partition.hirshfeld.HirshfeldExpansion` (the shares of all
        ranks joined, its table in host memory) or a
        :class:`~formfactory.formfactors.partition.ri.RIExpansion`.
    """
    if partition == "hirshfeld":
        mine = atoms if dist is None else atoms[dist.share(len(atoms))]
        expansion = hirshfeld_expansion(
            density, q_max, cell=cell, device=device, lmax=lmax, atoms=mine
        )
        expansion = expansion if dist is None else expansion.gathered(dist)
        expansion.to_host()  # the next prediction takes the device
        return expansion
    return RIExpansion(density, atoms)


class ExpansionPart(NamedTuple):
    """The form factors of some atoms of the asymmetric unit, from one predicted system.

    Attributes:
        expansion: The atoms' expansion: a
            :class:`~formfactory.formfactors.partition.hirshfeld.HirshfeldExpansion`, a
            :class:`~formfactory.formfactors.partition.ri.RIExpansion` or the IAM atoms of bare
            waters.
        columns: Index in the asymmetric unit of every atom the expansion holds.
        numbers: Atomic number of each of those atoms.
    """

    expansion: Expansion
    columns: list[int]
    numbers: np.ndarray


def _isolated_part(
    model: DensityModel,
    numbers: np.ndarray,
    positions: np.ndarray,
    columns: list[int],
    *,
    charge: int,
    multiplicity: int,
    q_max: float,
    partition: str,
    device: str,
    lmax: int,
) -> ExpansionPart:
    """The part of the ``columns`` of the structure, the first atoms of an isolated molecule.

    ``numbers`` and ``positions`` (Å) are the whole molecule's, ``charge`` and ``multiplicity``
    (``2S + 1``) its own; the other keywords are those of :func:`build_expansion`.
    """
    rho = model.predict_systems(
        build_system(numbers, positions, None, model.dtype), charge=charge, spin=multiplicity - 1
    )[0]
    expansion = build_expansion(
        rho,
        q_max,
        partition=partition,
        cell=None,
        device=device,
        lmax=lmax,
        atoms=np.arange(len(columns)),
    )
    return ExpansionPart(expansion, columns, numbers[: len(columns)])


def _fragment_systems(
    structure: Structure,
    settings: Settings,
) -> list[tuple[CappedFragment, FragmentSpec]]:
    """The capped molecules of the ``fragment`` settings, with their charge and multiplicity.

    Args:
        structure: Parsed SHELX model.
        settings: The settings of a run; its ``fragment`` entries
            (:func:`formfactory.core.settings.parse_fragment`) apply.

    Returns:
        ``(fragment, spec)`` per entry: the
        :class:`~formfactory.formfactors.scattering.fragment.CappedFragment` and its
        :class:`~formfactory.core.settings.FragmentSpec`.

    Raises:
        InputError: An atom is not found or not unique, a fragment is not one bonded molecule
            or holds a disordered atom, two fragments share an atom, or the charge and
            multiplicity do not fit the fragment's electron count.
    """
    out = []
    taken: set[int] = set()
    for text in settings.fragment:
        spec = parse_fragment(text)
        atoms = sorted(
            {
                j
                for reference, shell in spec.atoms
                for j in bond_shell(structure, find_atom(structure, reference), shell)
            }
        )
        fragment = capped_fragment(structure, atoms)
        if taken & set(fragment.indices):
            raise InputError(f"fragment {text}: shares atoms with another fragment")
        taken |= set(fragment.indices)
        electrons = int(fragment.numbers.sum()) - spec.charge
        if (electrons - spec.multiplicity + 1) % 2:
            raise InputError(
                f"fragment {text}: {electrons} electrons cannot have multiplicity "
                f"{spec.multiplicity}"
            )
        out.append((fragment, spec))
    return out


def expansion_parts(
    structure: Structure,
    model: DensityModel,
    q_max: float,
    *,
    settings: Settings | None = None,
    lmax: int = 12,
    dist: Comm | None = None,
) -> list[ExpansionPart]:
    """Predict the density and expand it: one expansion per disorder configuration or molecule.

    One :class:`~formfactory.formfactors.partition.hirshfeld.HirshfeldExpansion` or
    :class:`~formfactory.formfactors.partition.ri.RIExpansion` per disorder configuration
    (``unit="cell"``) or per molecule (``unit="molecule"``); any ``q`` up to ``q_max`` can then
    be evaluated, including the rotated vectors of symmetry images.

    With ``dist`` (``unit="cell"``, ``partition="hirshfeld"`` only), every configuration's atoms
    still needing a table are split across the ranks in contiguous shares; each rank predicts
    the same cell's density but tabulates only its own share, and
    ``formfactory.formfactors.partition.hirshfeld.HirshfeldExpansion.gathered`` joins the shares.

    An ``InputError`` reports a fragment whose atom is missing, not unique, disordered or not
    bonded to the others, two fragments that share an atom, and a charge and multiplicity that do
    not fit the electron count of a fragment or, with ``unit="molecule"``, of a molecule; with
    ``unit="molecule"`` also an atom bonded to a symmetry copy of the asymmetric unit.

    Args:
        structure: Parsed SHELX model.
        model: A :class:`~formfactory.model.model.DensityModel`.
        q_max: Highest ``|q|`` (Å⁻¹) the expansions will be asked to evaluate.
        settings: The settings of a run, whose ``unit``, ``charge``, ``multiplicity``,
            ``partition``, ``fragment`` and ``radiation`` (for the spherical atoms of bare
            waters; ``"auto"`` follows the ``CELL`` wavelength) apply; ``None`` is
            ``Settings.resolve()``. With ``partition="ri"`` there is no grid: ``lmax`` and
            ``dist`` have no effect. The cell is still predicted whole, as one system of charge 0,
            when fragments are set.
        lmax: Spherical-harmonic truncation order of the Hirshfeld expansion
            (``partition="hirshfeld"`` only).
        dist: This rank's place among the ranks tabulating this structure together
            (``unit="cell"``, ``partition="hirshfeld"`` only); ``None`` to tabulate it alone.
            Every rank tabulates the fragments in full.

    Returns:
        The parts, which together cover every atom of the asymmetric unit.

    Raises:
        NotImplementedError: ``dist`` with ``unit="molecule"``.
    """
    if settings is None:
        settings = Settings.resolve()
    if settings.fragment:
        warn_experimental("the fragment setting")
    if settings.unit == "cell":
        return _cell_parts(structure, model, q_max, settings, lmax, dist)
    if dist is not None:
        raise NotImplementedError("sharding is only implemented for unit='cell'")
    return _molecule_parts(structure, model, q_max, settings, lmax)


def _cell_parts(
    structure: Structure,
    model: DensityModel,
    q_max: float,
    settings: Settings,
    lmax: int,
    dist: Comm | None,
) -> list[ExpansionPart]:
    """The parts of ``unit="cell"``: one per disorder configuration, then one per fragment."""
    partition, radiation = settings.partition, settings.radiation
    device = grid_device(model.device)
    parts: list[ExpansionPart] = []
    fragments = _fragment_systems(structure, settings)
    for part, indices, cell, need, water in _cell_configurations(structure, fragments):
        numbers, bare = cell.numbers, cell.bare
        cell_subset = np.asarray(cell.first)[need]
        if water.any():
            water_columns = [indices[local] for local, w in zip(need, water, strict=True) if w]
            parts.append(
                ExpansionPart(
                    _SphericalAtoms(structure, water_columns, radiation),
                    water_columns,
                    numbers[cell_subset[water]],
                )
            )
            need = [local for local, w in zip(need, water, strict=True) if not w]
            if not need:
                continue
        kept = np.cumsum(~bare) - 1  # index of every cell atom among the predicted ones
        rho = model.predict_systems(
            build_system(numbers[~bare], cell.positions[~bare], structure.cell.matrix, model.dtype)
        )[0]
        subset = kept[np.asarray(cell.first)[need]]
        numbers = numbers[~bare]
        expansion = build_expansion(
            rho,
            q_max,
            partition=partition,
            cell=structure.cell.matrix,
            device=device,
            lmax=lmax,
            atoms=subset,
            dist=dist,
        )
        columns = [indices[local] for local in need]
        parts.append(ExpansionPart(expansion, columns, numbers[subset]))
        shared = ""
        if dist is not None and partition == "hirshfeld":
            shared = f", rank {dist.rank}/{dist.world} share {len(subset[dist.share(len(subset))])}"
        log.debug(
            f"  configuration PART {part}: {len(numbers)} atoms in the cell, "
            f"{len(columns)} tabulated, {int(bare.sum())} bare water O spherical" + shared
        )
    waters = sum(len(part.columns) for part in parts if isinstance(part.expansion, _SphericalAtoms))
    if waters:
        log.info(f"{waters} water O without hydrogens scatter as spherical atoms")
    for fragment, spec in fragments:
        parts.append(
            _isolated_part(
                model,
                fragment.numbers,
                fragment.positions,
                fragment.indices,
                charge=spec.charge,
                multiplicity=spec.multiplicity,
                q_max=q_max,
                partition=partition,
                device=device,
                lmax=lmax,
            )
        )
        log.debug(
            f"  fragment of {len(fragment.indices)} atoms and "
            f"{len(fragment.numbers) - len(fragment.indices)} H caps: "
            f"charge {spec.charge}, multiplicity {spec.multiplicity}"
        )
    return parts


def _cell_configurations(
    structure: Structure, fragments: list[tuple[CappedFragment, FragmentSpec]]
) -> Iterator[tuple[str, list[int], CellSystem, list[int], np.ndarray]]:
    """The disorder configurations of ``unit="cell"`` and the atoms each one tabulates.

    An atom is tabulated by the first configuration that holds it, unless a fragment of
    ``fragments`` holds it. Yields ``(part, indices, cell, need, water)``: the configuration, its
    atoms, its cell, the positions in ``indices`` of the atoms it tabulates and, for each of them,
    whether it is a bare water O, which scatters as a spherical atom.
    """
    done = np.zeros(len(structure.atoms), dtype=bool)
    for fragment, _ in fragments:
        done[fragment.indices] = True
    for part, indices in configurations(structure).items():
        need = [local for local, i in enumerate(indices) if not done[i]]
        if not need:
            continue
        cell = cell_system(structure, indices)
        done[[indices[local] for local in need]] = True
        yield part, indices, cell, need, cell.bare[np.asarray(cell.first)[need]]


def spherical_waters(structure: Structure, settings: Settings) -> int:
    """The number of atoms ``expansion_parts`` leaves out of the prediction.

    These are the waters deposited without hydrogens, which scatter as spherical atoms; only
    ``unit="cell"`` leaves them out, and an atom of a ``fragment`` is predicted with it. A water
    O is bare or not in the first disorder configuration that holds it.

    Args:
        structure: Parsed SHELX model.
        settings: The settings of a run; its ``unit`` and ``fragment`` apply.

    Returns:
        The number of atoms of the asymmetric unit.
    """
    if settings.unit != "cell":
        return 0
    fragments = _fragment_systems(structure, settings)
    return sum(int(water.sum()) for *_, water in _cell_configurations(structure, fragments))


def _molecule_parts(
    structure: Structure,
    model: DensityModel,
    q_max: float,
    settings: Settings,
    lmax: int,
) -> list[ExpansionPart]:
    """The parts of ``unit="molecule"``: one per molecule of the asymmetric unit."""
    partition, charge, multiplicity = settings.partition, settings.charge, settings.multiplicity
    device = grid_device(model.device)
    parts: list[ExpansionPart] = []
    cut = symmetry_bonded_atoms(structure)
    if cut:
        labels = ", ".join(structure.atoms[i].label for i in cut)
        raise InputError(
            f"unit=molecule: {labels} bond to symmetry copies of the asymmetric "
            "unit (a molecule on a special position or built from equivalent "
            "parts); use unit=cell"
        )
    for indices, positions in molecule_components(structure):
        numbers = structure.numbers[indices]
        electrons = int(numbers.sum()) - charge
        if (electrons - multiplicity + 1) % 2:
            raise InputError(
                f"molecule {indices}: {electrons} electrons cannot have multiplicity {multiplicity}"
            )
        parts.append(
            _isolated_part(
                model,
                numbers,
                positions,
                indices,
                charge=charge,
                multiplicity=multiplicity,
                q_max=q_max,
                partition=partition,
                device=device,
                lmax=lmax,
            )
        )
        log.debug(
            f"  isolated molecule {indices}: {len(numbers)} atoms, "
            f"charge {charge}, multiplicity {multiplicity}"
        )
    return parts


def parts_form_factors(
    parts: list[ExpansionPart],
    n_atoms: int,
    radiation: str = "xray",
    *,
    device: str = "auto",
    dtype: torch.dtype = torch.complex128,
) -> Callable[[np.ndarray], torch.Tensor]:
    """The ``q -> (n, n_asym)`` form factors of the :func:`expansion_parts`, ECP cores added.

    The callable raises an ``InputError`` for ``radiation="electron"`` and a scattering vector
    ``q = 0``, where the Mott–Bethe form factor diverges.

    Args:
        parts: The expansions, as :func:`expansion_parts` returns them.
        n_atoms: Number of atoms of the asymmetric unit.
        radiation: ``"xray"`` (default), electron-density form factors in electrons, or
            ``"electron"``, the Mott–Bethe potential ones in Å.
        device: Torch device the form factors are evaluated and returned on; ``"auto"`` is a GPU
            if there is one.
        dtype: ``torch.complex128`` (default) or ``torch.complex64``, in which the table is
            rounded once.

    Returns:
        A callable of scattering vectors, Å⁻¹, shape ``(n, 3)``, returning the complex form
        factors, shape ``(n, n_asym)``, as a tensor on ``device``.

    Raises:
        ValueError: ``radiation`` is neither ``"xray"`` nor ``"electron"``, or an atom is in no
            part.
    """
    if radiation not in ("xray", "electron"):
        raise ValueError(
            f"radiation {radiation!r} is not 'xray' or 'electron' (resolve 'auto' "
            "with formfactory.core.settings.Settings.at)"
        )
    uncovered = sorted(set(range(n_atoms)) - {i for part in parts for i in part.columns})
    if uncovered:
        raise ValueError(f"the parts hold no form factor for atoms {uncovered}")
    real = torch.float32 if dtype == torch.complex64 else torch.float64
    device = parse_device(device)
    evaluators = [part.expansion.evaluator(device, dtype) for part in parts]
    columns = [torch.as_tensor(part.columns, device=device) for part in parts]
    nuclear = [
        torch.as_tensor(part.numbers.astype(float), dtype=real, device=device) for part in parts
    ]

    def at_q(q: np.ndarray) -> torch.Tensor:
        q = np.atleast_2d(np.asarray(q, dtype=float))
        norm = np.linalg.norm(q, axis=1)
        if radiation == "electron" and not norm.all():
            raise InputError(
                "electron form factors are not defined at q = 0 (F(000)): the "
                "Mott–Bethe form factor diverges there"
            )
        q_norm = torch.as_tensor(norm, dtype=real, device=device)
        out = torch.full((len(q), n_atoms), float("nan"), dtype=dtype, device=device)
        for part, evaluate, index, charge in zip(parts, evaluators, columns, nuclear, strict=True):
            f = evaluate(q)
            if not isinstance(part.expansion, _SphericalAtoms):
                core = ecp_core_form_factors(part.numbers, q, radiation)
                if core.any():
                    f = f + torch.as_tensor(core, dtype=real, device=device)
                if radiation == "electron":
                    f = mott_bethe(charge, f, q_norm)
            out[:, index] = f
        return out

    return at_q


def expansion_form_factors(
    structure: Structure,
    model: DensityModel,
    q_max: float,
    *,
    settings: Settings | None = None,
    lmax: int = 12,
    dist: Comm | None = None,
) -> FormFactors:
    """Compute atomic form factors from the predicted density.

    The density prediction, partition and expansion run once. Reuse the result
    for scattering vectors up to ``q_max``. The form factors include frozen cores
    for heavy atoms and exclude dispersion.

    Invalid inputs raise ``InputError``. Check fragment connectivity, charge and
    multiplicity. Molecular predictions exclude disorder, fragments and distributed
    calculations. Combining ``dist`` with ``unit="molecule"`` raises ``NotImplementedError``.
    Evaluating electron form factors at ``q = 0`` raises ``InputError``.

    Args:
        structure: Crystal structure at the current geometry.
        model: Loaded density model.
        q_max: Maximum scattering vector length (Å⁻¹).
        settings: Prediction, partition and radiation settings. For ``radiation="auto"``,
            the ``CELL`` wavelength determines the radiation. The default,
            ``Settings.resolve()``, excludes structure-specific YAML settings.
        lmax: Maximum spherical harmonic degree for the Hirshfeld partition.
        dist: Process group for distributed Hirshfeld calculations with ``unit="cell"``.
            Use ``None`` for one process.

    Returns:
        A :class:`formfactory.FormFactors` callable. Each column corresponds to one
        atom in ``structure.atoms`` order. Units are electrons for X-rays and Å for
        electron diffraction (Mott–Bethe convention).
    """
    structure, model = given_structure(structure), given_model(model)
    settings = given_settings(settings).at(structure.wavelength)
    check_prediction(settings, structure)
    parts = expansion_parts(structure, model, q_max, settings=settings, lmax=lmax, dist=dist)
    table = parts_form_factors(
        parts, len(structure.atoms), settings.radiation, device=grid_device(model.device)
    )
    return FormFactors(lambda q: table(q).cpu().numpy())
