"""The ``formfactory refine`` command: kinematical, dynamical, prepare, report and map."""

from __future__ import annotations

import argparse
from collections.abc import Sequence
from pathlib import Path

from formfactory._cli.engine_options import add_options, resolve_args
from formfactory._cli.parser import needs_subcommand
from formfactory._cli.run import refine_or_reuse
from formfactory.core.errors import FormfactoryError, InputError
from formfactory.core.experimental import warn_experimental
from formfactory.refine.engine.inputs.prepare import prepare_cif
from formfactory.refine.engine.outputs.maps import map_rms, peaks, write_map
from formfactory.refine.engine.outputs.report import structure_report
from formfactory.refine.options import D, EngineSpec, K
from formfactory.refine.run import RunSummary
from formfactory.refine.synthesis import MAP_KINDS, MapCoefficients
from formfactory.structure.experiment import default_hkl, load
from formfactory.structure.shelx import read_shelx

#: the description of ``formfactory refine`` and of its two refinement commands
EXPERIMENTAL = (
    "The engine is experimental: its commands and options may change. The kinematical "
    "refinement is validated against SHELXL and the dynamical one against deposited "
    "dynamical refinements, on the cases the documentation lists. The supported "
    "interface of formfactory is the form-factor tables (tsc, fab) and the SHELXL and "
    "Olex2 routes."
)

#: what the experimental notice of each refinement command says after the colon
NOTICE = {
    "kinematical": "its commands and options may change; it is validated against SHELXL on the "
    "cases the documentation lists",
    "dynamical": "its commands and options may change; it is validated against deposited "
    "dynamical refinements on the cases the documentation lists",
}


def add_subcommands(en: argparse.ArgumentParser) -> None:
    """Add the subcommands of ``formfactory refine`` to the ``en`` parser.

    Args:
        en: The ``refine`` parser.
    """
    esub = en.add_subparsers(dest="refine")
    e = esub.add_parser(
        "kinematical",
        help="kinematical refinement (X-ray and ED) with IAM, ML Hirshfeld or tabulated form "
        "factors into a run directory (experimental)",
        description=EXPERIMENTAL,
    )
    e.add_argument(
        "ins",
        type=Path,
        help="SHELX .ins/.res (engine input: DISP, riding H), or "
        "an Olex2 CIF (embedded instructions and reflections)",
    )
    e.add_argument(
        "hkl",
        nargs="?",
        type=Path,
        help="SHELX .hkl (HKLF 4), with a .ins (default: NAME.hkl beside NAME.ins)",
    )
    e.add_argument("out", type=Path, help="run directory")
    add_options(e, K)
    e.set_defaults(handler=_refine)

    dy = esub.add_parser(
        "dynamical",
        help="dynamical (Bloch-wave) 3D ED refinement (IAM, ML or a table) into a run "
        "directory (experimental)",
        description=EXPERIMENTAL + " The reflections come from the data files and are weighted "
        "as in Jana2020, w = 1/(sigma(F)^2 + (0.01 F)^2); the WGHT, MERG, SHEL, OMIT, DEFS and "
        "CONN cards of the model are ignored with a warning.",
    )
    dy.add_argument(
        "ins", type=Path, help="SHELX .ins/.res, or an Olex2 CIF (embedded instructions)"
    )
    dy.add_argument(
        "data",
        type=Path,
        nargs="+",
        help="dynamical data files, one per crystal (PETS2 .cif_pets, CrysAlisPro "
        ".cif_cap/.cif_od)",
    )
    dy.add_argument("out", type=Path, help="run directory")
    add_options(dy, D)
    dy.set_defaults(handler=_dynamical)

    pr = esub.add_parser("prepare", help="engine input (m.ins, m.hkl, check.json) from a CIF")
    prs = pr.add_subparsers(dest="source")
    pr.set_defaults(handler=needs_subcommand(pr, ["cif"]))
    pc = prs.add_parser("cif", help="COD/CSD CIF with reflections (embedded or --fobs)")
    pc.add_argument("cif", type=Path, help="structure CIF")
    pc.add_argument("out", type=Path, help="output directory")
    pc.add_argument("--fobs", type=Path, help="CIF-format reflection file (default: CIF.hkl)")
    pc.set_defaults(handler=_prepare)

    rp = esub.add_parser(
        "report",
        help="structure report of run directories (Markdown: "
        "statistics, shells, sites, geometry, disagreeable reflections)",
    )
    rp.add_argument("runs", nargs="+", type=Path, help="run directories (with result.json)")
    rp.set_defaults(handler=_report)

    mp = esub.add_parser(
        "map", help="a Fourier map (cube) and its peak list from a run's coefficients.npz"
    )
    mp.add_argument("run", type=Path, help="run directory (engine output with coefficients.npz)")
    mp.add_argument("--kind", choices=MAP_KINDS, default="2fo-fc", help="map coefficients")
    mp.add_argument("--spacing", type=float, default=0.25, metavar="A", help="grid spacing, Å")
    mp.add_argument("--out", type=Path, default=None, help="cube file (default RUN/KIND.cube)")
    mp.add_argument("--peaks", type=int, default=20, help="peaks (and holes) to list")
    mp.set_defaults(handler=_map)

    en.set_defaults(handler=needs_subcommand(en, list(esub.choices)))


def _refine(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Run (or reuse) the ``formfactory refine kinematical`` refinement; print its summary."""
    from formfactory.refine.engine.workflow import run_refinement

    warn_experimental("formfactory refine kinematical", NOTICE["kinematical"])

    def spec() -> EngineSpec:
        return resolve_args(K, args, args.ins, load(args.ins).structure)

    args.hkl = default_hkl(args.ins, args.hkl)
    refine_or_reuse(
        args,
        argv,
        spec,
        lambda resolved, digests: run_refinement(
            args.ins, args.hkl, args.out, resolved, argv=list(argv), digests=digests
        ),
        ("exti",),
    )


def _dynamical(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Run (or reuse) the ``formfactory refine dynamical`` refinement; print its summary.

    The command ends with a message when torch cannot differentiate the beam set.

    Raises:
        FormfactoryError: torch refuses the gradient of the eigenvalue solver for this beam set.
    """
    from formfactory.refine.dynamical.workflow import run_dynamical

    warn_experimental("formfactory refine dynamical", NOTICE["dynamical"])

    def spec() -> EngineSpec:
        return resolve_args(D, args, args.ins, load(args.ins).structure)

    def refine(
        resolved: EngineSpec,
        digests: dict[str, str],
    ) -> RunSummary | None:
        try:
            return run_dynamical(
                args.ins,
                args.data,
                args.out,
                resolved,
                argv=list(argv),
                digests=digests,
            )
        except RuntimeError as err:
            if "linalg_eigh_backward" not in str(err):
                raise
            # torch refuses the eigh gradient when the loss seems to depend on the eigenvector
            # phases; seen with few beams (--g-max 1.0)
            raise FormfactoryError(
                "torch's eigh gradient is ill-defined for this beam set; use "
                "--solver matrix_exp, or a larger --g-max"
            ) from err

    refine_or_reuse(args, argv, spec, refine, ("refined_thickness",))


def _prepare(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Write the engine input of ``formfactory refine prepare cif`` and say what it holds."""
    report = prepare_cif(args.cif, args.out, fobs=args.fobs)
    print(
        f"wrote {args.out}/m.ins, m.hkl ({report['atoms']} sites, "
        f"{report['reflections']} reflections)"
    )


def _report(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Print the structure report of the run directories of ``formfactory refine report``."""
    warn_experimental("formfactory refine report")
    print("\n".join(structure_report(r) for r in args.runs))


def _map(args: argparse.Namespace, argv: Sequence[str]) -> None:
    """Write the cube file of ``formfactory refine map`` and list its peaks and holes."""
    path = args.run / "coefficients.npz"
    if not path.exists():
        raise InputError(f"no {path} (engine runs write it with --maps)")
    coefficients = MapCoefficients.load(path)
    grid, cell = coefficients.map(args.kind, args.spacing), coefficients.cell
    structure = read_shelx(args.run / "refined.res")
    out = args.out or args.run / f"{args.kind}.cube"
    write_map(out, grid, structure, structure.frac, f"formfactory {args.kind} map")
    atoms = ([a.label for a in structure.atoms], structure.frac, structure.operations)
    print(
        f"wrote {out}: grid {'x'.join(map(str, grid.shape))}, rms {map_rms(grid):.3f}, "
        f"min {grid.min():.3f}, max {grid.max():.3f} e/A^3"
    )
    for q in peaks(grid, cell, atoms, n=args.peaks) + peaks(
        grid, cell, atoms, n=args.peaks, holes=True
    ):
        print(
            f"  {q['label']:>7} {q['height']:7.3f} e/A^3 {q['height_rms']:6.1f} rms  "
            f"{q['distance']:.2f} A from {q['nearest']}"
        )
