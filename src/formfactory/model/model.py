"""The density model: a metatomic checkpoint that predicts RI density coefficients.

The metatomic forward pass, with the charge normalisation of :mod:`formfactory.model.charge`.
"""

from __future__ import annotations

import logging
import os
import threading
import warnings
from collections import Counter
from typing import TYPE_CHECKING, Any, cast

import numpy as np
import torch

from formfactory.core.device import parse_device
from formfactory.core.errors import InputError, wrong_argument
from formfactory.model.basis import AuxBasis
from formfactory.model.charge import (
    atom_coulomb_direction,
    charge_groups,
    electron_count,
    max_shift,
    s_integrals,
)
from formfactory.model.chunked import chunked_forward
from formfactory.model.density import RIDensity
from formfactory.model.export import exported
from formfactory.model.fetch import model_file
from formfactory.model.tensormap import tensormap_to_basis_tensors
from formfactory.structure.constants import ELEMENTS
from formfactory.structure.geometry import bare_oxygens

if TYPE_CHECKING:
    from metatensor.torch import TensorMap
    from metatomic.torch import AtomisticModel, System


log = logging.getLogger(__name__)

#: The model output holding the density, in the ``def2-universal-jfit`` auxiliary basis.
HEAD = "mtt::rho_c_jfit_coulomb"
#: Centre atoms per slice of a system that does not fit the device in one pass
CHUNK_ATOMS = 1000
#: Held while the model is evaluated: its neighbour lists are not safe to build in two threads at
#: once (thread ranks of a distributed run)
EVALUATION = threading.Lock()


def _bare_oxygens(
    numbers: np.ndarray, positions: np.ndarray, cell: np.ndarray | None, charge: int
) -> np.ndarray:
    """The bare oxygens of a system; none when they are all of it and the system is charged.

    A charged system of bare oxygens only (an oxide or a hydroxide without its hydrogen) holds
    the charge on them, so none is a neutral water oxygen.
    """
    bare = bare_oxygens(numbers, positions, cell)
    return np.zeros_like(bare) if charge and bare.all() else bare


def _system_label(numbers: np.ndarray, index: int, charge: int) -> str:
    counts = Counter(ELEMENTS[int(z)] for z in numbers)
    formula = "".join(f"{s}{n}" for s, n in sorted(counts.items()))
    return f"system {index} ({formula}, charge {charge:+d})"


def _check_coefficient_count(
    numbers: np.ndarray, basis: AuxBasis, coeffs: np.ndarray, index: int, charge: int
) -> None:
    """Fail, naming the system and the element to blame, when a prediction has the wrong length."""
    if len(coeffs) == basis.nao:
        return
    heavy = sorted({ELEMENTS[int(z)] for z in numbers if int(z) >= 37})
    hint = (
        f" The system contains {', '.join(heavy)}, which carries an ECP: check that the "
        f"species reaching the model is the atomic number and not the ECP-reduced nuclear "
        f"charge."
        if heavy
        else " Check that the model was trained on the def2-universal-jfit basis."
    )
    raise InputError(
        f"Predicted {len(coeffs)} coefficients for {_system_label(numbers, index, charge)} but "
        f"the auxiliary basis has {basis.nao} functions.{hint}"
    )


def build_system(
    numbers: np.ndarray,
    positions: np.ndarray,
    cell: np.ndarray | None = None,
    dtype: torch.dtype | None = None,
    device: str = "cpu",
) -> System:
    """Build a metatomic System (no conditioning attached) from arrays.

    Args:
        numbers: Atomic numbers, shape ``(n_atoms,)``.
        positions: Positions in Angstrom, shape ``(n_atoms, 3)``.
        cell: Lattice vectors as rows in Angstrom, shape ``(3, 3)``, for a periodic system;
            ``None`` (or all zeros) for a molecule.
        dtype: Torch dtype for positions and cell (default ``torch.float32``).
        device: Torch device.

    Returns:
        A metatomic System.
    """
    from metatomic.torch import System

    if dtype is None:
        dtype = torch.float32
    periodic = cell is not None and np.any(np.asarray(cell) != 0)
    cell_t = (
        torch.tensor(np.asarray(cell, dtype=float), dtype=dtype, device=device)
        if periodic
        else torch.zeros((3, 3), dtype=dtype, device=device)
    )
    return System(
        types=torch.tensor(np.asarray(numbers), dtype=torch.int32, device=device),
        positions=torch.tensor(np.asarray(positions, dtype=float), dtype=dtype, device=device),
        cell=cell_t,
        pbc=torch.tensor([periodic] * 3, device=device),
    )


def _per_system_scalar(
    value: float, name: str, dtype: torch.dtype | None, device: torch.device | None
) -> TensorMap:
    from metatensor.torch import Labels, TensorBlock, TensorMap

    return TensorMap(
        Labels.single().to(device=device),
        [
            TensorBlock(
                values=torch.tensor([[float(value)]], dtype=dtype, device=device),
                samples=Labels("system", torch.zeros((1, 1), dtype=torch.int32, device=device)),
                components=[],
                properties=Labels(name, torch.zeros((1, 1), dtype=torch.int32, device=device)),
            )
        ],
    )


def attach_conditioning(system: System, charge: float, spin_multiplicity: float = 1.0) -> System:
    """Attach the charge and spin multiplicity (2S+1) a conditioned model reads to ``system``.

    Values already present must be the same.

    Args:
        system: System to annotate, modified in place.
        charge: Total molecular charge.
        spin_multiplicity: Spin multiplicity 2S+1 (default 1, a singlet).

    Returns:
        The same System, for chaining.

    Raises:
        ValueError: ``system`` already carries another charge or spin multiplicity.
    """
    known = set(system.known_data())
    for name, value in (("charge", charge), ("spin_multiplicity", spin_multiplicity)):
        if name in known:
            present = float(system.get_data(name).block().values.reshape(-1)[0])
            if present != value:
                raise ValueError(
                    f"the System carries {name} {present:g}, not the {value:g} it is predicted with"
                )
        else:
            system.add_data(
                name,
                _per_system_scalar(
                    value, name, dtype=system.positions.dtype, device=system.positions.device
                ),
            )
    return system


class DensityModel:
    """Predict electron density with an atom-centred basis and frozen cores from Rb onwards.

    Load the model once with :func:`formfactory.load_density_model` and reuse it across
    structures. Predictions are normalised to the expected electron count. If the
    correction triggers a warning, check the formula and look for missing hydrogens.

    Args:
        model: Pre-loaded metatomic model, or the path of a checkpoint: a metatrain checkpoint
            (``.ckpt``), which is exported into a cache on first use, or an exported model
            (``.pt``).
        device: Torch device; ``"auto"`` is a GPU if there is one.
        dtype: Torch dtype (default ``torch.float32``).

    Raises:
        InputError: ``model`` is a file that is not a density model checkpoint, or its export
            does not load, or ``device`` cannot be used.

    Attributes:
        checkpoint: The file the model was loaded from, ``None`` for a pre-loaded one.
        atomic_types: The atomic numbers the model was trained on.
        dtype: The floating-point type the model is evaluated in.
        charge_shifts: One record per normalisation, in order: the ``system`` and the ``shift``
            applied, in electrons.
        warnings: The warnings the model has logged, in order.
    """

    def __init__(
        self,
        model: str | os.PathLike[str] | torch.nn.Module,
        *,
        device: str = "auto",
        dtype: torch.dtype | None = None,
    ) -> None:
        if dtype is None:
            dtype = torch.float32

        self._device = parse_device(device)
        self.dtype = dtype
        self.charge_shifts: list[dict[str, Any]] = []
        self.warnings: list[str] = []
        self._charge_terms_cache: dict[bytes, tuple[AuxBasis, np.ndarray, np.ndarray]] = {}
        self.checkpoint = None if isinstance(model, torch.nn.Module) else os.fspath(model)

        with warnings.catch_warnings():
            # metatomic scripts its classes on import, reads a model with torch.jit.load and
            # exports one with torch.jit.save; from Python 3.14 torch calls them "not supported"
            warnings.filterwarnings(
                "ignore", message=r"`torch\.jit\.\w+` is (deprecated|not supported in Python)"
            )
            from metatomic.torch import ModelEvaluationOptions, ModelOutput, load_atomistic_model

            if self.checkpoint is None:
                self._loaded_model = cast("AtomisticModel", model)
            else:
                path = exported(self.checkpoint)
                try:
                    self._loaded_model = load_atomistic_model(path)
                except (RuntimeError, ValueError) as err:
                    reason = str(err).splitlines()[0] if str(err) else type(err).__name__
                    raise InputError(
                        f"{path} is not a density model checkpoint: {reason}"
                    ) from None
        self._loaded_model = self._loaded_model.to(device=self._device, dtype=dtype)
        #: Atomic numbers the model was trained on
        self.atomic_types = frozenset(self._loaded_model.capabilities().atomic_types)

        self._options = ModelEvaluationOptions(
            length_unit="angstrom", outputs={HEAD: ModelOutput(sample_kind="atom")}
        )
        neighbor_list_options = self._loaded_model.requested_neighbor_lists()

        import vesin.metatomic

        self._nl_calculators = [
            vesin.metatomic.NeighborList(options=options, length_unit="angstrom")
            for options in neighbor_list_options
        ]

    @property
    def device(self) -> str:
        """Torch device the model and its tensors live on."""
        return self._device

    def _charge_terms(self, numbers: np.ndarray) -> tuple[AuxBasis, np.ndarray, np.ndarray]:
        """``(basis, S, direction)`` of a system, ``S = ∫χ_P`` and the shift per electron."""
        key = np.asarray(numbers, dtype=np.int64).tobytes()
        if key not in self._charge_terms_cache:
            basis = AuxBasis.build(numbers)
            s_vec = s_integrals(basis)
            direction = atom_coulomb_direction(basis, s_vec)
            direction /= s_vec @ direction
            self._charge_terms_cache[key] = (basis, s_vec, direction)
        return self._charge_terms_cache[key]

    def predict_systems(
        self, systems: System | list[System], *, charge: int = 0, spin: int | None = None
    ) -> list[RIDensity]:
        """Predict one charge-corrected :class:`~formfactory.model.density.RIDensity` per System.

        Bare oxygens are neutralised on their own (``_project_charge``). A single system that does
        not fit the device in one pass is predicted in slices of ``CHUNK_ATOMS`` centre atoms
        (``formfactory.model.chunked.chunked_forward``), the same prediction to float32 rounding;
        an ``InputError`` says that the model is not laid out for prediction in slices, or that a
        system holds an element the model was not trained on.

        Args:
            systems: Single System or list of Systems.
            charge: Total molecular charge of every system (default 0).
            spin: Unpaired-electron count (2S) of every system; ``None`` picks the smallest
                value consistent with the electron count.

        Returns:
            One charge-corrected density per system.
        """
        system_list: list[System] = systems if isinstance(systems, list) else [systems]
        numbers_list = [s.types.detach().cpu().numpy() for s in system_list]
        coeffs_list = [c.detach().cpu().numpy() for c in self._forward(system_list, charge, spin)]
        bases = [self._charge_terms(numbers)[0] for numbers in numbers_list]
        for index, (numbers, basis, coeffs) in enumerate(
            zip(numbers_list, bases, coeffs_list, strict=True)
        ):
            _check_coefficient_count(numbers, basis, coeffs, index, charge)

        densities = []
        for index, (system, numbers, basis, coeffs) in enumerate(
            zip(system_list, numbers_list, bases, coeffs_list, strict=True)
        ):
            n_electrons = electron_count(numbers, charge)
            label = _system_label(numbers, index, charge)
            positions = system.positions.detach().cpu().numpy().astype(float)
            cell = system.cell.detach().cpu().numpy() if system.pbc.any() else None
            bare = _bare_oxygens(numbers, positions, cell, charge)
            projected, shift = self._project_charge(
                basis, torch.from_numpy(coeffs), n_electrons, label, bare
            )
            densities.append(RIDensity(basis, positions, projected.numpy(), charge_shift=shift))
        return densities

    def predict_coefficients_torch(
        self,
        atomic_numbers: np.ndarray,
        positions: torch.Tensor,
        cell: np.ndarray | None = None,
        *,
        charge: int = 0,
        spin: int | None = None,
    ) -> torch.Tensor:
        """RI coefficients as a torch tensor keeping the graph to ``positions``.

        For differentiating a property of the density with respect to the geometry. The charge
        correction uses one-centre blocks only, so it does not depend on the positions. An element
        the model was not trained on is an ``InputError``.

        Args:
            atomic_numbers: Atomic numbers, shape ``(n_atoms,)``.
            positions: Cartesian positions in Å, shape ``(n_atoms, 3)``; set
                ``requires_grad_()`` on it before calling.
            cell: Lattice vectors as rows in Å, ``None`` if isolated.
            charge: Total molecular charge.
            spin: Unpaired-electron count (2S); ``None`` picks the smallest value consistent
                with the electron count.

        Returns:
            Coefficients in ``formfactory.model.basis.AuxBasis`` order, shape ``(nao,)``.
        """
        numbers = np.asarray(atomic_numbers)
        reference = positions.detach().cpu().to(torch.float64).numpy()
        system = build_system(numbers, reference, cell, self.dtype, self._device)
        system.positions = positions.to(device=self._device, dtype=self.dtype)
        (coefficients,) = self._forward([system], charge, spin)
        return self._project_charge(
            self._charge_terms(numbers)[0],
            coefficients,
            electron_count(numbers, charge),
            _system_label(numbers, 0, charge),
            _bare_oxygens(numbers, reference, cell, charge),
        )[0]

    def _record_shift(self, record: dict[str, Any], n_electrons: float) -> None:
        """Append ``record`` to ``charge_shifts``, warning when its shift exceeds ``max_shift``."""
        limit = max_shift(n_electrons)
        if abs(record["shift"]) > limit:
            self.warnings.append(
                f"{record['system']}: predicted density is off by {record['shift']:+.3f} e "
                f"(threshold {limit:g} e), projected anyway; check the formula and the hydrogens, "
                "and with unit=molecule the charge and multiplicity."
            )
            log.warning(self.warnings[-1])
        self.charge_shifts.append(record)

    def _project_charge(
        self,
        basis: AuxBasis,
        coeffs: torch.Tensor,
        n_electrons: float,
        label: str,
        bare: np.ndarray,
    ) -> tuple[torch.Tensor, float]:
        """Normalise ``coeffs`` to ``n_electrons`` (ECP-aware).

        Every bare oxygen (a water deposited without hydrogens; ``bare`` masks them) is corrected
        on its own to a neutral O, the rest as one group to the remaining count, and only its shift
        is checked. Returns the projected coefficients, differentiable in ``coeffs``, and the shift
        applied outside the bare oxygens, in electrons.
        """
        n_bare = int(bare.sum())
        _, s_vec_np, direction_np = self._charge_terms(basis.atomic_numbers)
        dev = coeffs.device
        groups = torch.as_tensor(charge_groups(basis, bare), device=dev)
        s_vec = torch.as_tensor(s_vec_np, dtype=torch.float64, device=dev)
        direction = torch.as_tensor(direction_np, dtype=torch.float64, device=dev)
        target = torch.full((n_bare + 1,), 8.0, dtype=torch.float64, device=dev)
        target[0] = n_electrons - 8 * n_bare
        zero = torch.zeros(n_bare + 1, dtype=torch.float64, device=dev)
        shifts = target - zero.index_add(0, groups, s_vec * coeffs)
        norms = zero.index_add(0, groups, s_vec * direction)
        shift = float(shifts[0].detach())
        record: dict[str, Any] = {"system": label, "shift": shift}
        if n_bare:
            record |= {
                "bare_oxygens": n_bare,
                "bare_oxygen_shift": float(shifts[1:].detach().sum()),
            }
        self._record_shift(record, n_electrons - 8 * n_bare)
        return coeffs + (shifts / norms)[groups] * direction, shift

    def _forward(self, systems: list[System], charge: int, spin: int | None) -> list[torch.Tensor]:
        """The coefficients of the systems, conditioned and evaluated one thread at a time.

        The elements are checked first, then the charge and the spin (2S, ``None`` for the
        smallest the electron count allows) are attached and the model is run under
        ``EVALUATION``. Positions that need a gradient keep their graph.

        Raises:
            InputError: A system holds an element the model was not trained on.
        """
        present = {int(z) for s in systems for z in s.types.tolist()}
        if missing := present - self.atomic_types:
            z = sorted(self.atomic_types)
            covered = (
                f"{ELEMENTS[z[0]]} to {ELEMENTS[z[-1]]}"
                if len(z) == z[-1] - z[0] + 1
                else " ".join(ELEMENTS[i] for i in z)
            )
            raise InputError(
                "the density model was not trained on "
                f"{', '.join(ELEMENTS[i] for i in sorted(missing))}; it covers "
                f"{covered}"
            )
        for system in systems:
            numbers = system.types.detach().cpu().numpy()
            spin_mult = (spin if spin is not None else electron_count(numbers, charge) % 2) + 1
            attach_conditioning(system, charge, spin_mult)
        with EVALUATION, torch.set_grad_enabled(any(s.positions.requires_grad for s in systems)):
            outputs = self._evaluate(systems)
        return [c.to(torch.float64) for c in tensormap_to_basis_tensors(outputs[HEAD])]

    def _evaluate(self, systems: list[System]) -> dict[str, TensorMap]:
        """One forward pass; slices of ``CHUNK_ATOMS`` when a single system runs out of memory."""
        for nl in self._nl_calculators:
            nl.add_neighbor_list(systems=systems)
        prepared = [s.to(device=self._device, dtype=self.dtype) for s in systems]
        try:
            return self._loaded_model(prepared, self._options, False)
        except RuntimeError as err:
            if "out of memory" not in str(err) or len(prepared) > 1:
                raise
        torch.cuda.empty_cache()
        log.info(
            f"{len(prepared[0])} atoms do not fit the device in one pass: predicted in "
            f"slices of {CHUNK_ATOMS} atoms"
        )
        return chunked_forward(self._loaded_model, prepared[0], self._options, CHUNK_ATOMS)


def load_density_model(
    model: str | os.PathLike[str] | None,
    device: str = "auto",
) -> DensityModel:
    """Load a local checkpoint or download a named model on first use.

    An unavailable model or device raises ``InputError``.

    Args:
        model: A metatrain checkpoint (``.ckpt``), an exported model (``.pt``)
            or a model name such as ``pet-rho-omol-l``.
        device: Torch device. ``"auto"`` selects a GPU if available.

    Returns:
        The loaded density model.
    """
    return DensityModel(model_file(model), device=device)


def given_model(model: DensityModel) -> DensityModel:
    """The density model a public function was given.

    Args:
        model: The ``model`` argument.

    Returns:
        The model.

    Raises:
        InputError: ``model`` is not a ``DensityModel``.
    """
    if not isinstance(model, DensityModel):
        raise InputError(
            wrong_argument("model", "the object that load_density_model returns", model)
        )
    return model
