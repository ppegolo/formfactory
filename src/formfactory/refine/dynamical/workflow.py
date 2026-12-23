"""Dynamical (Bloch-wave) 3D ED refinement with IAM, ML or tabulated form factors.

The procedure behind ``formfactory refine dynamical``. Writes to the run directory: ``result.json``
(R factors, thickness, per-frame scales, the solver used, options, timings, provenance) and
``refined.res`` (the refined atoms); with ``--folds`` also ``holdout.npz`` (observed, sigma and
calculated intensities of the held-out reflections), and with ``--save-table`` the ml table as
``table.tsc``. The defaults are those of
:class:`~formfactory.refine.dynamical.settings.DynamicalSettings`.

With ``--folds K`` the reflections of every K-th symmetry-unique orbit (all frames, symmetry
mates and Friedel pairs together) are left out of the least squares in turn, each fold refining
``--fold-cycles`` macrocycles (default ``--cycles``) from the input geometry, thickness, tilt,
mosaic and solver, never from a model that saw the held-out reflections, and R_free is pooled
over the held-out reflections of all folds.

With ``--distributed`` the ranks share the frames of every refinement, or, with ``--folds``, the
refinements themselves: rank 0 refines against all reflections and the folds go to the ranks in
turn, each refined whole on its rank's device, as one process refines it.
"""

from __future__ import annotations

import logging
import time
from collections.abc import Sequence
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.core.provenance import describe, table_title
from formfactory.core.settings import ELECTRON_WAVELENGTH
from formfactory.refine.compatibility import check
from formfactory.refine.dynamical.data import (
    merge_ed_data,
    read_crysalis_dyn,
    read_crysalis_od,
    read_pets_dyn,
)
from formfactory.refine.dynamical.jana_io import (
    apply_jana_geometry,
    read_m42_blocks,
    read_m42_zones,
    read_m50_cell,
    read_m90_intensities,
    remap_m90_intensities,
)
from formfactory.refine.dynamical.problem import DynamicalProblem
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.minimise import har_loop
from formfactory.refine.options import D, EngineSpec, recorded
from formfactory.refine.refined import copy_includes, warn_displaced, write_res
from formfactory.refine.run import Run, RunSummary
from formfactory.structure.experiment import load_source
from formfactory.tables.factory import FormFactorBuild, form_factors
from formfactory.tables.lookup import IndexedTable
from formfactory.tables.tsc import (
    expand_hkl,
    table_labels,
    write_tsc,
)

if TYPE_CHECKING:
    from formfactory.core.device import Comm
    from formfactory.model.model import DensityModel
    from formfactory.refine.dynamical.data import EDData
    from formfactory.refine.dynamical.model import DynamicalModel
    from formfactory.structure.cell import Cell
    from formfactory.structure.structure import Structure
    from formfactory.structure.symmetry import SymOps

log = logging.getLogger(__name__)

SUFFIXES = {".cif_pets": "pets", ".cif_cap": "crysalis", ".cif_od": "crysalis-od"}


#: The options of ``formfactory refine dynamical`` that ``result.json`` records, in order; the
#: machine and science settings follow under ``settings`` and the calculation under ``physics``.
RECORDED = recorded(D, apart=tuple(f.name for f in fields(DynamicalSettings)))


def recorded_options(spec: EngineSpec) -> dict[str, Any]:
    """The options of a run as its ``result.json`` records them.

    Args:
        spec: The run.

    Returns:
        ``{name: value}`` of ``RECORDED``, ``settings``
        (:meth:`~formfactory.core.settings.Settings.record`) and ``physics``, the
        :class:`~formfactory.refine.dynamical.settings.DynamicalSettings` of the run.
    """
    return {
        **{name: spec[name] for name in RECORDED},
        "settings": spec.settings.record(),
        "physics": asdict(DynamicalSettings.of(spec)),
    }


def har_rounds(spec: EngineSpec) -> int:
    """Number of HAR rounds of a dynamical refinement.

    Args:
        spec: The run.

    Returns:
        ``--har-iterations`` for ``--ff ml``; 1 for ``iam`` and ``table``, whose form factors
        the refined model does not change, so that one round is converged.
    """
    return spec["har_iterations"] if spec["ff"] == "ml" else 1


def asu_key(hkl: np.ndarray, operations: SymOps) -> np.ndarray:
    """One integer key per reflection, shared by all symmetry (and Friedel) equivalents.

    Args:
        hkl: Miller indices, shape ``(n, 3)``.
        operations: Symmetry operations of the structure.

    Returns:
        Integer key per reflection, shape ``(n,)``.
    """
    unique, inverse = np.unique(operations.laue.orbit_key(hkl), return_inverse=True)
    return len(unique) - 1 - inverse


def fold_of(model: DynamicalModel, folds: int, seed: int = 0) -> np.ndarray:
    """Assign every used reflection to one of ``folds`` folds; a symmetry-unique orbit stays in one.

    Args:
        model: Model whose used reflections are split.
        folds: Number of folds.
        seed: Seed of the random assignment of orbits to folds.

    Returns:
        Fold index of every used reflection, shape ``(n_used,)``.

    Raises:
        InputError: If there are fewer symmetry-unique orbits than folds.
    """
    keys = asu_key(model.data.hkl[model.used_index], model.structure.operations)
    uniq = np.unique(keys)
    if folds > len(uniq):
        raise InputError(f"--folds {folds} exceeds the {len(uniq)} symmetry-unique reflections")
    order = np.random.default_rng(seed).permutation(uniq).tolist()
    fold = dict(zip(order, (np.arange(len(uniq)) % folds).tolist(), strict=True))
    return np.array([fold[int(k)] for k in keys])


def _read_part(path: Path, fmt: str) -> EDData:
    """The data of one crystal from a file in format ``fmt``, or that of its suffix for auto.

    Raises:
        InputError: The format is auto and the suffix is none of ``SUFFIXES``.
    """
    readers = {
        "pets": read_pets_dyn,
        "crysalis": read_crysalis_dyn,
        "crysalis-od": read_crysalis_od,
    }
    kind = SUFFIXES.get(path.suffix) if fmt == "auto" else fmt
    if kind is None:
        raise InputError(
            f"{path}: the format of a {path.suffix or 'suffix-less'} file is not "
            f"known; it is read from the suffix {', '.join(SUFFIXES)} or given "
            "with --format"
        )
    return readers[kind](path)


def read_ed_data(paths: Sequence[str | Path], fmt: str = "auto") -> EDData:
    """Read one data file per crystal and merge them into one data set.

    Args:
        paths: Data files, one per crystal.
        fmt: ``"pets"``, ``"crysalis"``, ``"crysalis-od"`` or ``"auto"`` (from the suffix).

    Returns:
        The frame-wise data set; several crystals share the structure and have a thickness each.
        A file whose suffix is none of ``.cif_pets``, ``.cif_cap`` and ``.cif_od`` when ``fmt``
        is auto, or which is not of its format, is refused with an ``InputError``.
    """
    return merge_ed_data([_read_part(Path(p), fmt) for p in paths])


def _apply_jana(parts: Sequence[EDData], spec: EngineSpec) -> EDData:
    """Put Jana's zone axes, orientation corrections, cell and (optionally) intensities on the data.

    Raises:
        InputError: If a crystal has no block name, an ``.m42`` holds several crystals but
            ``--jana-blocks`` is missing, or no reflection matches the ``.m90``.
    """
    assert spec["jana_m42"] is not None
    cell = read_m50_cell(spec["jana_m50"]) if spec["jana_m50"] else None
    if spec["jana_blocks"]:
        names = spec["jana_blocks"].split(",")
        if len(names) != len(parts):
            raise InputError("--jana-blocks needs one block name per data file")
        blocks = read_m42_blocks(spec["jana_m42"])
        data = merge_ed_data(
            [
                apply_jana_geometry(part, blocks[n], cell=cell)
                for part, n in zip(parts, names, strict=True)
            ]
        )
    else:
        if len(parts) > 1:
            raise InputError("several crystals need --jana-blocks")
        data = apply_jana_geometry(parts[0], read_m42_zones(spec["jana_m42"]), cell=cell)
    if spec["jana_m90"]:
        data, hit = remap_m90_intensities(data, read_m90_intensities(spec["jana_m90"]))
        if not hit:
            raise InputError(f"no reflection of the data matches one of {spec['jana_m90']}")
        log.info(f"{hit} of {len(data.intensity)} intensities taken from the .m90")
    return data


def _unused_jana_frames(spec: EngineSpec) -> set[int]:
    """The 0-based frames the ``.m42`` flags as unused (``F``), numbered as in the merged data."""
    assert spec["jana_m42"] is not None
    if spec["jana_blocks"]:
        blocks = read_m42_blocks(spec["jana_m42"])
        zones = [z for name in spec["jana_blocks"].split(",") for z in blocks[name]]
    else:
        zones = read_m42_zones(spec["jana_m42"])
    return {i for i, zone in enumerate(zones) if not zone.used}


def build_model(
    structure: Structure,
    data: EDData,
    settings: DynamicalSettings,
    thickness: float | list[float],
    tilt_c: float = 0.0,
    device: str = "auto",
) -> DynamicalModel:
    """A ``DynamicalModel`` with spherical atoms and a tilt law.

    Args:
        structure: Parsed SHELX model.
        data: The frame-wise intensities.
        settings: Cut-offs and integration settings.
        thickness: Starting thickness, A; one value, or one per crystal.
        tilt_c: Starting ``C`` of the tilt law; 0 leaves the correction off.
        device: Torch device.

    Returns:
        The model.
    """
    import torch

    from formfactory.refine.dynamical.model import DynamicalModel

    model = DynamicalModel(
        structure,
        data,
        settings=settings,
        device=device,
        thickness=thickness,
        occupancy_convention="shelx",
    )
    if tilt_c:
        model.thickness_tilt = torch.full_like(model.thickness, tilt_c, requires_grad=True)
    return model


def form_factor_build(spec: EngineSpec) -> FormFactorBuild:
    """How a dynamical refinement builds its form factors.

    The table and ML form factors are for electrons, the spherical atoms follow the wavelength of
    the data, and the ML form factors are tabulated on the indices of the Bloch matrix.

    Args:
        spec: The run.

    Returns:
        The build.
    """
    return FormFactorBuild(
        spec.settings, ff=spec["ff"], table=spec["table"], force_electron=True, ml_table=True
    )


def set_form_factors(
    model: DynamicalModel,
    spec: EngineSpec,
    run: Run,
    structure: Structure,
    density: DensityModel | None = None,
    name: str = "table.tsc",
    stem: str = "",
) -> str:
    """Give the model the form factors of ``--ff`` at the geometry of ``structure``.

    The ml table is built in memory, by the ranks together, and is written to the run directory
    as ``name`` only with ``--save-table``.

    Args:
        model: Model to update.
        spec: The run (form factors, device).
        run: The run.
        structure: The model to tabulate, at the geometry the table is made for.
        density: The density model of ``--ff ml``, loaded from its checkpoint; not used by the
            others.
        name: File name of the written table.
        stem: The name of the input file without its suffix, which titles the table; the
            stem of ``name`` when empty.

    Returns:
        A description of the form factors for the result.
    """
    if (
        (structure.wavelength or 1.0) >= ELECTRON_WAVELENGTH
        and structure.sfac_coefficients
        and not model.sfac_warned
    ):
        model.sfac_warned = True
        log.warning(
            f"CELL wavelength {structure.wavelength} A is an X-ray one: check that the "
            "SFAC coefficients of the model are electron scattering factors"
        )
    # the form factors are made on the data's cell, which is not always the model's, and the
    # spherical atoms at the data's wavelength
    on_data = replace(structure, cell=model.data.cell, wavelength=float(model.data.wavelength))
    hkl, dist = np.zeros((0, 3), dtype=int), None
    if spec["ff"] == "ml":
        hkl = expand_hkl(on_data, model.grid_hkl)
        comm = _sharing(spec, run.comm)
        dist = comm if comm.world > 1 else None
    model.scattering = form_factors(form_factor_build(spec), on_data, hkl, density, dist=dist)
    if spec["ff"] == "iam":
        return "IAM (SFAC coefficients)"
    if spec["ff"] == "table":
        return spec["table"]
    if not spec["save_table"]:
        return "ml (table in memory)"
    assert density is not None and density.checkpoint is not None  # loaded from a file
    assert isinstance(model.scattering, IndexedTable)  # tabulated on hkl (ml_table)
    assert isinstance(model.scattering.values, np.ndarray)
    title = table_title(
        stem or Path(name).stem,
        describe(density.checkpoint, spec.with_values(radiation="electron").settings),
    )
    if run.comm.is_root:
        write_tsc(
            run.dir / name, hkl, model.scattering.values, table_labels(structure), title=title
        )
    return str(run.out / name)


def _sharing(spec: EngineSpec, comm: Comm) -> Comm:
    """The ranks that share the frames of one refinement: all of ``comm``, or one with folds.

    With ``--folds`` the ranks share out the refinements whole instead.
    """
    from formfactory.core.device import Comm

    return Comm() if spec["folds"] else comm


class _FoldRunner:
    """The least squares of a dynamical model on a work set of its reflections, and its folds.

    Takes the model over: the frames the ``.m42`` flags as unused, ``--exclude-frames`` and the
    reflections in no integration block stay out of every work set and every R factor. With
    several ranks the model keeps this rank's frames, or, with ``--folds``, rank 0 refines against
    all reflections and the folds go to the ranks in turn (``_sharing``).

    Args:
        model: The model to refine.
        spec: Options (macrocycles, iterations, thickness, folds, exclusions).
        comm: The ranks of the run.

    Attributes:
        full: Whether this rank refines against all reflections.
        switched: Whether a refinement switched to the ``matrix_exp`` solver.

    Raises:
        InputError: No kept reflection is observed, or a fold holds out reflections of a
            frame scale whose work reflections include none with a positive observed amplitude
            and a non-zero weight.
    """

    def __init__(self, model: DynamicalModel, spec: EngineSpec, comm: Comm) -> None:
        import torch

        from formfactory.refine.dynamical.bloch import observed_amplitudes
        from formfactory.refine.dynamical.parallel import partition_frames, shard_model

        self.model, self.spec, self.ranks = model, spec, comm
        self.comm = _sharing(spec, comm)
        self.full = self.comm.world > 1 or comm.is_root
        self.switched = False
        self.base_mask = model.target_mask.clone()
        excluded = (
            {int(f) for f in spec["exclude_frames"].split(",")} if spec["exclude_frames"] else set()
        )
        if spec["jana_m42"]:
            excluded |= _unused_jana_frames(spec)
        self.in_block = model.target_mask.cpu().numpy() > 0
        self.keep = self.in_block & ~np.isin(
            model.data.frame_index[model.used_index], sorted(excluded)
        )
        used = model.data.intensity[model.used_index] > 3 * model.data.sigma[model.used_index]
        if not (self.keep & used).any():
            raise InputError(
                f"no reflection with I > 3 sigma(I) of the {len(model.data.hkl)} in the data is "
                "left to refine: widen the selection (--g-max, --g-max-refine, --rsg-max, "
                "--dsg-min, --sg-refine, --sg-matrix, --exclude-frames, --jana-m42)"
            )
        if spec["folds"]:
            folds = fold_of(model, spec["folds"], spec["free_seed"])
            groups = model.data.groups[model.used_index]
            f_obs, _ = observed_amplitudes(model.obs, model.sig)
            # rows that make the numerator of the frame scale of their group positive
            fits = self.keep & (model.weights() * f_obs > 0).cpu().numpy()
            for k in range(spec["folds"]):
                held = self.keep & (folds == k)
                unscored = np.setdiff1d(groups[held], groups[fits & (folds != k)])
                if len(unscored):
                    frames = model.data.frame_index[model.used_index][
                        held & np.isin(groups, unscored)
                    ]
                    raise InputError(
                        f"fold {k} of --folds {spec['folds']} (--free-seed {spec['free_seed']}) "
                        f"holds out reflections of {len(unscored)} frame scale(s) (frames "
                        f"{', '.join(map(str, np.unique(frames)))}) whose work "
                        "reflections include none with a positive observed amplitude and a "
                        "non-zero weight, so the fold cannot fit these scales: take fewer "
                        "--folds or another --free-seed, or leave these frames out with "
                        "--exclude-frames"
                    )
        self.base_mask = self.base_mask * torch.as_tensor(
            self.keep, dtype=model.real_dtype, device=model.device
        )
        if self.comm.world > 1:
            shard_model(
                model,
                partition_frames(model.blocks, model.data.n_frames, comm.world, model.data)[
                    comm.rank
                ],
            )
            self.base_mask = self.base_mask * model.target_mask
        self.obs = model.data.intensity[model.used_index]
        self.sig = model.data.sigma[model.used_index]
        self.initial = model.snapshot()
        self.input_scattering = model.scattering
        self.set_work(self.keep)

    def set_work(self, work: np.ndarray) -> None:
        """Refine against the used reflections of the boolean mask ``work`` from now on.

        Args:
            work: One flag per used reflection.
        """
        import torch

        self.model.target_mask = self.base_mask * torch.as_tensor(
            work, dtype=self.model.real_dtype, device=self.model.device
        )

    def scaled_intensities(self) -> np.ndarray:
        """Scaled calculated intensities of the used reflections, summed over the ranks.

        Returns:
            The intensities, ``(n_used,)``.
        """
        import torch

        with torch.no_grad():
            _, scaled = self.model.residuals(checkpoint=False)
        self.comm.sum_(scaled)
        return scaled.cpu().numpy()

    def report(self, select: np.ndarray) -> dict:
        """The R factors of the used reflections of a boolean mask.

        Args:
            select: One flag per used reflection.

        Returns:
            The R factors of the selection.
        """
        from formfactory.refine.dynamical.bloch import r_factors

        return r_factors(self.obs[select], self.sig[select], self.scaled_intensities()[select])

    def refine_cycles(self, work: np.ndarray, cycles: int) -> tuple[dict, list[float]]:
        """Macrocycles of positions and ADPs, and then of thickness, on the reflections ``work``.

        Args:
            work: One flag per used reflection.
            cycles: The most macrocycles; fewer when ``--converge-tol`` is reached.

        Returns:
            The R factors of ``work`` and the seconds of every macrocycle.
        """
        spec = self.spec
        seconds = []
        current = self.report(work)
        previous = current["Robs"]
        for cycle in range(cycles):
            started = time.perf_counter()
            self.model.refine(thickness=False, iterations=spec["iterations"], comm=self.comm)
            if not spec["fix_thickness"]:
                self.model.refine(
                    positions=False, adps=False, thickness=True, iterations=10, comm=self.comm
                )
            seconds.append(time.perf_counter() - started)
            current = self.report(work)
            delta = 100 * (current["Robs"] - previous)
            log.info(
                f"  cycle {cycle + 1}: R(obs) {100 * current['Robs']:.2f} %, "
                f"change {delta:+.3f} % ({seconds[-1]:.1f} s)"
            )
            previous = current["Robs"]
            if spec["converge_tol"] and abs(delta) < spec["converge_tol"]:
                break
        self.switched |= self.model.settings.solver == "matrix_exp"
        return current, seconds

    def solver(self) -> str:
        """The solver of the run: ``matrix_exp`` if a refinement of any rank switched to it.

        Every rank must call it.

        Returns:
            ``eigh`` or ``matrix_exp``.
        """
        import torch

        switched = torch.tensor([float(self.switched)], device=self.model.device)
        self.ranks.sum_(switched)
        return "matrix_exp" if switched.item() else self.model.settings.solver

    def cross_validate(self) -> tuple[dict[str, Any], list[np.ndarray]]:
        """Refine every fold's work set from the input model and pool the held-out reflections.

        Every fold starts from the geometry, thickness, tilt, mosaic and solver the runner was
        built with and uses the form factors the model had then (the table at the input
        geometry), so no fold depends on a model refined on its held-out reflections or on
        another fold. With ``--folds`` shared out over several ranks, each rank refines fold
        ``k`` when ``k + 1`` is its rank modulo their number, and the calculated intensities of
        the folds are summed across them. The model is left as this rank's last fold ends.

        Returns:
            The folds' R factors (``k``, ``seed``, ``per_fold``, the pooled ``free``) and the
            pooled observed, sigma and calculated intensities of the held-out reflections.
        """
        import torch

        from formfactory.refine.dynamical.bloch import r_factors

        spec = self.spec
        folds = fold_of(self.model, spec["folds"], spec["free_seed"])
        held = [self.keep & (folds == k) for k in range(spec["folds"])]

        def scored(k: int, calc: np.ndarray) -> dict[str, Any]:
            work = self.keep & (folds != k)
            return {
                "work": r_factors(self.obs[work], self.sig[work], calc[work]),
                "free": r_factors(self.obs[held[k]], self.sig[held[k]], calc[held[k]]),
                "n_held": int(held[k].sum()),
            }

        self.model.scattering = self.input_scattering
        calculated = torch.zeros(
            (spec["folds"], len(self.obs)), dtype=self.model.real_dtype, device=self.model.device
        )
        for k in range(spec["folds"]):
            if (k + 1) % self.ranks.world != self.ranks.rank:
                continue
            self.model.restore(self.initial)
            self.set_work(self.keep & (folds != k))
            self.refine_cycles(self.keep & (folds != k), spec["fold_cycles"] or spec["cycles"])
            calc = self.scaled_intensities()
            calculated[k] = torch.from_numpy(calc)
            fold = scored(k, calc)
            log.info(
                f"fold {k}: R_work {100 * fold['work']['Robs']:.2f} "
                f"R_free {100 * fold['free']['Robs']:.2f} (n {fold['n_held']})"
            )
        self.ranks.sum_(calculated)
        rows = calculated.cpu().numpy()
        pooled = [
            np.concatenate([values[h] for values, h in zip(arrays, held, strict=True)])
            for arrays in ([self.obs] * len(held), [self.sig] * len(held), rows)
        ]
        return (
            {
                "k": spec["folds"],
                "seed": spec["free_seed"],
                "per_fold": {k: scored(k, calc) for k, calc in enumerate(rows)},
                "free": r_factors(*pooled),
            },
            pooled,
        )


def shifts(structure: Structure, before: list, after: list) -> dict[str, float]:
    """Largest and rms displacement in A of the heavy atoms and of the hydrogens.

    Args:
        structure: The model, whose cell and elements the coordinates belong to.
        before: Fractional coordinates of its atoms at the start.
        after: Fractional coordinates at the end.

    Returns:
        The ``heavy_max``, ``heavy_rms``, ``h_max`` and ``h_rms`` of the displacements.
    """
    delta = np.array(after) - np.array(before)
    length = np.linalg.norm((delta - np.round(delta)) @ structure.cell.matrix, axis=1)
    hydrogen = np.array([a.element.upper() in ("H", "D") for a in structure.atoms])
    return {
        f"{name}_{stat}": float(fn(length[mask])) if mask.any() else 0.0
        for name, mask in (("heavy", ~hydrogen), ("h", hydrogen))
        for stat, fn in (("max", np.max), ("rms", lambda x: np.sqrt(np.mean(x**2))))
    }


class _HarRound(NamedTuple):
    """One round of the HAR loop: the final R factors, the seconds and the summary entry."""

    refined: dict
    seconds: list[float]
    record: dict[str, Any] | None


class _DynamicalHar:
    """The rounds of a dynamical refinement whose ml table is rebuilt at the refined geometry.

    Args:
        model: The model to refine.
        spec: Options.
        run: The run.
        runner: The least squares of the model.
        density: The density model, as :func:`set_form_factors` takes it.
        description: The form factors of the first round, as :func:`set_form_factors` says.
        stem: The title of the tables, as :func:`set_form_factors` takes it.
    """

    def __init__(
        self,
        model: DynamicalModel,
        spec: EngineSpec,
        run: Run,
        runner: _FoldRunner,
        density: DensityModel | None,
        description: str,
        stem: str,
    ) -> None:
        self.model, self.spec, self.run, self.runner = model, spec, run, runner
        self.density, self.description, self.stem = density, description, stem

    def refine(self, iteration: int) -> _HarRound:
        """Rebuild the table at the current geometry (after the first round) and refine.

        Args:
            iteration: The round, from 0.

        Returns:
            The round.
        """
        model, spec = self.model, self.spec
        if iteration:
            self.description = set_form_factors(
                model,
                spec,
                self.run,
                model.snapshot().structure,
                self.density,
                f"table_{iteration}.tsc",
                self.stem,
            )
        refined, seconds = self.runner.refine_cycles(self.runner.keep, spec["cycles"])
        if har_rounds(spec) == 1:
            return _HarRound(refined, seconds, None)
        log.info(
            f"HAR iteration {iteration}: R(obs) {100 * refined['Robs']:.2f} "
            f"R(all) {100 * refined['Rall']:.2f}"
        )
        return _HarRound(
            refined,
            seconds,
            {
                "iteration": iteration,
                "table": self.description,
                "Robs": refined["Robs"],
                "Rall": refined["Rall"],
                "thickness": model.thickness.detach().cpu().tolist(),
                "frac": [a.frac.tolist() for a in model.snapshot().structure.atoms],
            },
        )


def _build_dynamical(
    structure: Structure,
    paths: Sequence[Path],
    spec: EngineSpec,
    settings: DynamicalSettings,
    device: str,
) -> DynamicalModel:
    """Read the data files of a run and build the model, with spherical atoms for now."""
    for given in (*paths, spec["jana_m42"], spec["jana_m50"], spec["jana_m90"]):
        if given and not Path(given).is_file():
            raise InputError(f"{given} not found")
    parts = [_read_part(path, spec["format"]) for path in paths]
    data = _apply_jana(parts, spec) if spec["jana_m42"] else merge_ed_data(parts)
    return build_model(
        structure,
        data,
        settings,
        spec["thickness"],
        spec["tilt_c"] if spec["thickness_model"] != "crystal" else 0.0,
        device=device,
    )


def _warn_cell(structure: Structure, cell: Cell, name: str) -> None:
    """Warn when the cell of the data, which the coordinates are refined in, is not the model's.

    The two differ when a parameter differs by more than 3 ``ZERR`` esds, or by more than 1e-4
    relative where the esd is zero.
    """
    given = np.concatenate([structure.cell.lengths, structure.cell.angles])
    data = np.concatenate([cell.lengths, cell.angles])
    esd = np.zeros(6)  # a short ZERR card gives fewer
    esd[: len(structure.zerr)] = structure.zerr
    if (np.abs(data - given) > np.where(esd > 0, 3 * esd, 1e-4 * np.abs(given))).any():
        text = (" ".join(f"{v:.5f}" for v in values) for values in (data, given))
        log.warning(
            f"the cell of the data, {next(text)}, is not the CELL of {name}, "
            f"{next(text)}, within 3 esd (ZERR): the coordinates are refined in the cell "
            "of the data, which refined.res gives"
        )


def run_dynamical(
    ins: str | Path,
    data_paths: Sequence[str | Path],
    out: str | Path,
    spec: EngineSpec,
    *,
    argv: list[str] | None = None,
    digests: dict[str, str] | None = None,
) -> RunSummary | None:
    """Refine a SHELX ``.ins``/``.res`` model against dynamical 3D ED data into a run directory.

    The run writes into a staging directory and moves its files into ``out`` once it has
    finished (:class:`~formfactory.refine.run.Run`); a run that fails leaves ``out`` as it was.

    Args:
        ins: SHELX ``.ins``/``.res`` model, or an Olex2 CIF with the instructions embedded.
        data_paths: Data files, one per crystal (``--format`` says how to read them).
        out: Run directory to write into (created if missing).
        spec: Refinement options.
        argv: Command-line arguments to record in the result, if any.
        digests: SHA-256 of the input files by path, to record in the result.

    Returns:
        The summary, as also written to ``out/result.json`` (by rank 0); ``None`` on a rank
        that refines folds only (``--distributed`` with ``--folds``).

    Raises:
        FormfactoryError: The final R factors are not finite.
    """
    import torch

    from formfactory.model.model import load_density_model
    from formfactory.refine.dynamical.bloch import INSTABILITY

    ins, paths = Path(ins), [Path(p) for p in data_paths]
    experiment, source = load_source(ins)
    check(spec, experiment.structure)
    settings = DynamicalSettings.of(spec)
    with Run(out, spec["device"], spec["distributed"], spec["deterministic"]) as run:
        copy_includes(source, run)
        spec = spec.with_values(device=run.device)

        problem = DynamicalProblem.of(experiment.structure)
        structure = problem.structure
        if problem.ignored:
            log.warning(
                f"{', '.join(problem.ignored)} ignored: the dynamical refinement takes its "
                "reflections from the data files, weights them by Jana's 1/(sigma(F)^2 + "
                f"({INSTABILITY} F)^2) and has no restraints"
            )
        if problem.held:
            log.warning(
                f"{', '.join(problem.held)} held at the input values: the dynamical refinement "
                "refines positions and displacement parameters"
            )
        model = _build_dynamical(structure, paths, spec, settings, run.device)
        _warn_cell(structure, model.data.cell, ins.name)
        stem = Path(source.path).stem
        density = load_density_model(spec["model"], spec["device"]) if spec["ff"] == "ml" else None
        description = set_form_factors(model, spec, run, structure, density, stem=stem)
        t_setup = run.seconds
        log.info(
            f"{len(structure.atoms)} atoms, {model.data.n_frames} frames, {model.n_used} of "
            f"{len(model.data.hkl)} reflections used, {len(model.blocks)} integration blocks"
        )
        beams_mean = float(np.mean([len(b["hkl"]) for b in model.blocks]))
        runner = _FoldRunner(model, spec, run.comm)
        details: dict[str, Any] = {
            "data": [str(p) for p in paths],
            "settings": asdict(model.settings),
            "n_frames": model.data.n_frames,
            "n_measured": len(model.data.hkl),
            "n_used": int(model.n_used),
            "n_no_block": int((~runner.in_block).sum()),
            "held": list(problem.held),
            "beams_mean": beams_mean,
            "forward": runner.report(runner.keep),
            "forward_thickness": model.thickness.detach().cpu().tolist(),
        }

        if not runner.full:
            runner.cross_validate()
            runner.solver()
            run.comm.barrier()
            return None
        har = _DynamicalHar(model, spec, run, runner, density, description, stem)
        if har_rounds(spec) < spec["har_iterations"]:
            log.info(
                f"one HAR round of the {spec['har_iterations']} of --har-iterations: --ff "
                f"{spec['ff']} form factors do not change between rounds, so one round is "
                "converged"
            )
        rounds = har_loop(har_rounds(spec), har.refine, lambda iteration, done: None)
        records = [r.record for r in rounds if r.record is not None]
        for before, after in zip(records, records[1:], strict=False):
            after.update(shifts(structure, before["frac"], after["frac"]))
        refined = rounds[-1].refined
        if not np.isfinite([refined["Robs"], refined["Rall"]]).all():
            raise FormfactoryError(
                f"the refinement ended with R(obs) {refined['Robs']} and R(all) {refined['Rall']}: "
                "a calculated intensity or frame scale is not finite"
            )
        with torch.no_grad():
            calculated = model.intensities(checkpoint=False) * model.lorentz_factor
            scales = model.frame_scales(calculated, model.weights())
        runner.comm.sum_(scales)
        details.update(
            cycle_seconds=[s for r in rounds for s in r.seconds],
            form_factors=har.description,
            refined=refined,
            refined_thickness=model.thickness.detach().cpu().tolist(),
            thickness_tilt=model.thickness_tilt.detach().cpu().tolist(),
            mosaic_deg=np.degrees(model.mosaic.detach().cpu().numpy()).tolist(),
            frame_scales=scales.cpu().tolist(),
        )
        run.write("refined.res", write_res(model.snapshot().refined, source))
        warn_displaced(structure, model.snapshot().refined.frac - structure.frac)
        t_refine = run.seconds - t_setup

        free = None
        if spec["folds"]:
            cv, pooled = runner.cross_validate()
            free = cv.pop("free")
            details.update(folds=cv, free=free)
            if run.comm.is_root:
                np.savez(run.dir / "holdout.npz", obs=pooled[0], sig=pooled[1], calc=pooled[2])
        if records:
            details["har_iterations"] = records
        details["solver"] = runner.solver()
        summary = RunSummary(
            ins=str(ins),
            ff=spec["ff"],
            radiation="electron-dynamical",
            R1=refined["Robs"],
            R1_all=refined["Rall"],
            R1_free=None if free is None else free["Robs"],
            n_refl=int(runner.keep.sum()),
            argv=argv,
            inputs=digests,
            options=recorded_options(spec),
            seconds={"setup": t_setup, "refine": t_refine, "total": run.seconds},
            provenance=run.provenance(
                None if density is None else density.checkpoint,
                spec.with_values(radiation="electron").settings,
            ),
            details=details,
        )
        run.save(summary)
        log.info(
            f"{spec['ff']}: R(obs) {100 * refined['Robs']:.2f} R(all) {100 * refined['Rall']:.2f}"
            + (f", R_free {100 * free['Robs']:.2f}" if free is not None else "")
            + f", t = {[round(t, 1) for t in details['refined_thickness']]} A"
        )
        run.comm.barrier()
        return summary
