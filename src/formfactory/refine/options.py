"""The options of the ``refine`` commands, declared once, and the run specification of each run.

``OPTIONS`` is the table of options: for each, its type, choices, default and help text. The
options that are settings of :mod:`formfactory.core.settings` take their help text, default,
type and test from its ``KEYS``. Where commands differ for the same option, the value is a ``By``
mapping from command to value. ``COMMANDS`` lists the options each command takes, in the order
of its ``--help``; the argument parsers are generated from the two
(:mod:`formfactory._cli.engine_options`).

:func:`resolve` turns the values given to a command, the structure's settings, the environment,
the settings file and the defaults into a frozen :class:`EngineSpec`, with the origin of every
value. The settings are resolved by :meth:`~formfactory.core.settings.Settings.resolve`; every
other option is taken from the command's arguments (flags and the ``--config`` file), else its
default.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, fields
from pathlib import Path
from types import MappingProxyType
from typing import Any, Literal

from formfactory.core.device import Precision
from formfactory.core.errors import InputError
from formfactory.core.settings import AT_LEAST_ONE, KEYS, Settings, check_value, parse_value

#: most rounds of the HAR loop when ``--har-iterations`` is not given
HAR_MAX_ITERATIONS = 6

#: most rounds of the HAR loop with ``--exact`` when ``--har-iterations`` is not given: the
#: positions of the hydrogens take about twice as many rounds to settle
HAR_MAX_ITERATIONS_EXACT = 12

#: largest shift over standard uncertainty of a position or displacement parameter below which
#: ``--convergence fc`` calls the HAR loop converged; the shift of a round carries the
#: single-precision noise of the optimiser, a few hundredths of a standard uncertainty
SHIFT_SU_TOLERANCE = 0.05

#: largest coordinate shift (Å) below which a refinement counts as converged
SHIFT_TOLERANCE = 1e-3

#: the range of the ``SWAT`` ``g`` and ``U`` (A^2) of a solvent layer, in which the refinement
#: holds them (SHELXL's manual: for proteins ``g`` between 0.7 and 1, ``U`` between 2 and 5)
SWAT_G_RANGE, SWAT_U_RANGE = (0.0, 1.0), (1.0, 10.0)

K, D = "refine kinematical", "refine dynamical"

#: The options of the command line alone, which an ``EngineSpec`` does not hold.
COMMAND_LINE = ("config", "json", "force")


class By(dict):
    """A value of an option that depends on the command, ``{command: value}``."""


@dataclass(frozen=True)
class Option:
    """One option of the table; a field given as ``By`` differs between commands.

    Attributes:
        help: Help text of the flag.
        default: The value when no source gives one.
        type: The type of one value: ``str``, ``int``, ``float``, ``bool`` (a switch), ``Path``
            or an enum.
        choices: The accepted values.
        group: The key of ``GROUPS`` (:mod:`formfactory._cli.parser`) of the group of options
            the flag is listed in (default: the parser's own options).
        metavar: Name of the flag's value in the usage line.
        hidden: Leave the flag out of ``--help``.
        several: ``"+"`` for a flag that takes several values, ``"append"`` for one given once
            per value.
        valid: ``(test, message)``: a value for which ``test`` fails is refused with ``message``.
        file: The value names an input file, whose content the ``formfactory refine`` commands
            record and compare before they reuse a result.
    """

    help: str | By
    default: Any = None
    type: Any = str
    choices: tuple[Any, ...] | By | None = None
    group: str | By | None = None
    metavar: str | By | None = None
    hidden: bool = False
    several: Literal["+", "append"] | None = None
    valid: tuple[Callable[[Any], bool], str] | By | None = None
    file: bool = False


def _setting(name: str, **flag: Any) -> Option:
    """The option of the setting ``KEYS[name]``, with the fields of its flag."""
    key = KEYS[name]
    return Option(
        key.help,
        key.default,
        key.type,
        choices=key.choices,
        metavar=key.metavar,
        several="append" if key.several else None,
        valid=key.valid,
        **flag,
    )


_POSITIVE = (lambda value: value > 0, "must be positive")
_NOT_NEGATIVE = (lambda value: value >= 0, "must be 0 or more")

#: Every option of every command.
OPTIONS: dict[str, Option] = {
    # command line
    "config": Option(
        "TOML file of options, named as the flags (flags override it)", type=Path, file=True
    ),
    "json": Option("print the result summary as JSON", False, bool),
    "force": Option(
        "refine again if the run directory holds a result.json, replacing the files of that "
        "run, even if it was made with the same arguments and inputs",
        False,
        bool,
    ),
    # machine
    "model": _setting("model", group="model"),
    "device": _setting("device", group="model"),
    "deterministic": _setting("deterministic", group="model"),
    "distributed": Option(
        By(
            {
                K: "run under torchrun, one device per process: the reflections are split over the "
                "ranks, and so are the atoms of the --ff ml table build (not with --partition ri, "
                "which every rank builds in full); rank 0 writes the run directory. Not with "
                "--exact, --unit molecule, --free-fraction or --free-file",
                D: "shard the frames over the processes of a torchrun launch (one device per "
                "rank); with --folds, share out the refinements instead: rank 0 refines against "
                "all reflections and the folds go to the ranks in turn",
            }
        ),
        False,
        bool,
    ),
    "precision": Option(
        By(
            {
                K: "floating-point precision of the engine: single (float32), mixed (phases in "
                "float64, the sums in float32) or double (float64)",
                D: "floating-point precision of the Bloch-wave calculation: single or double; "
                "the route has no mixed precision",
            }
        ),
        Precision.SINGLE,
        Precision,
        choices=By({K: tuple(Precision), D: (Precision.SINGLE, Precision.DOUBLE)}),
    ),
    "chunk": Option("reflections per chunk", None, int, hidden=True, valid=AT_LEAST_ONE),
    "exact_chunk": Option(
        "reflections per chunk of the exact term", 512, int, hidden=True, valid=AT_LEAST_ONE
    ),
    # form factors
    "ff": Option(
        By(
            {
                K: "form factors: spherical atoms, ML Hirshfeld (--model), a NoSpherA2 table "
                "(--table)",
                D: "form factors, required: spherical atoms, ML Hirshfeld (--model), or an "
                "electron .tsc (--table, columns matched by atom label); the ml table is built "
                "in memory at the starting geometry",
            }
        ),
        By({K: "ml", D: None}),
        choices=("iam", "ml", "table"),
    ),
    "radiation": _setting("radiation", group="structure"),
    "partition": _setting("partition", group="model"),
    "unit": _setting("unit", group="structure"),
    "charge": _setting("charge", group="structure"),
    "multiplicity": _setting("multiplicity", group="structure"),
    "fragment": _setting("fragment", group="structure"),
    "table": Option(
        By(
            {
                K: "NoSpherA2 .tsc or .tscb for --ff table",
                D: "electron NoSpherA2 .tsc for --ff table, covering every index to twice the beam "
                "cut-off (2 g_max)",
            }
        ),
        file=True,
    ),
    "lmax": Option(
        "spherical-harmonic truncation order", 12, int, hidden=True, valid=_NOT_NEGATIVE
    ),
    # protocol
    "har_iterations": Option(
        By(
            {
                K: "rebuild the aspherical form factors from the refined model and refine again "
                "(Hirshfeld atom refinement loop), at most this many times in all: the loop ends "
                "earlier once --convergence is met, and runs every round with --convergence none; "
                f"default: {HAR_MAX_ITERATIONS} rounds for --ff ml ({HAR_MAX_ITERATIONS_EXACT} "
                "with --exact); iam and table form factors do not change between rounds, so "
                "they take one round whatever the value",
                D: "rebuild the ml table at the refined geometry and refine again from the refined "
                "state, at most this many times in all; the route has no convergence test, so "
                "it runs every round; --folds cross-validates once, after the last; iam and "
                "table form factors do not change between rounds, so they take one round",
            }
        ),
        By({K: None, D: 1}),
        int,
        valid=AT_LEAST_ONE,
    ),
    "convergence": Option(
        "end the HAR loop when F_c and R1 have stopped changing between rounds and no "
        f"parameter moved by {SHIFT_SU_TOLERANCE:g} standard uncertainties or more in the "
        "round ('fc'), when the largest coordinate shift of a round falls below --tol "
        "('shift'), or after the last round of --har-iterations ('none')",
        "fc",
        choices=("fc", "shift", "none"),
    ),
    "tol": Option(
        "with --convergence shift, the largest coordinate shift of a round below which the HAR "
        "loop ends, Å",
        SHIFT_TOLERANCE,
        float,
        metavar="A",
        valid=_POSITIVE,
    ),
    "cycles": Option(
        "macrocycles; 0 refines nothing and reports the agreement of the input model",
        By({K: 5, D: 3}),
        int,
        valid=_NOT_NEGATIVE,
    ),
    "iterations": Option(
        By(
            {
                K: "L-BFGS iterations per macrocycle",
                D: "L-BFGS iterations per macrocycle on positions and ADPs",
            }
        ),
        By({K: 40, D: 15}),
        int,
        valid=AT_LEAST_ONE,
    ),
    "free_h": Option(
        "refine hydrogen positions freely (U_iso keeps riding)",
        "none",
        choices=("none", "ordered", "all"),
    ),
    "exact": Option(
        "add the density-response term (--ff ml only): the result is a stationary point of the "
        "objective, not HAR's fixed point",
        False,
        bool,
    ),
    "disorder_steps": Option(
        "dense Gauss-Newton steps on the disorder subspace per macrocycle; none for a twinned "
        "model (TWIN), whose twin term their normal matrix lacks",
        1,
        int,
        valid=_NOT_NEGATIVE,
    ),
    "converge_tol": Option(
        "stop once R(obs) changes by less than this many percentage points between macrocycles",
        0.0,
        float,
        valid=_NOT_NEGATIVE,
    ),
    "fix_thickness": Option("do not refine thickness, tilt and beam spread", False, bool),
    "fold_cycles": Option(
        "macrocycles of each fold, started from the input geometry, thickness, tilt and mosaic "
        "(default: --cycles)",
        None,
        int,
        valid=_NOT_NEGATIVE,
    ),
    # data
    "merge": Option(
        "merge equivalents with the engine's rule (SHELXL's weighted mean, sigma from the esds "
        "or the scatter if larger), or take SHELXL's own merged list ($FORMFACTORY_SHELXL)",
        "engine",
        choices=("engine", "shelxl"),
    ),
    "free_fraction": Option(
        "hold this fraction of the reflections out of the refinement (R_free); the flag of a "
        "reflection depends on --free-seed and its symmetry orbit alone, and symmetry and "
        "Friedel mates share it",
        0.0,
        float,
        valid=(lambda value: 0 <= value < 1, "must be at least 0 and below 1"),
    ),
    "free_seed": Option(
        By(
            {
                K: "random seed of the --free-fraction selection",
                D: "random seed of the assignment of the --folds",
            }
        ),
        0,
        int,
        valid=_NOT_NEGATIVE,
    ),
    "free_file": Option("deposited free-R flags (free.npy, with hkl.npy beside it)", file=True),
    "format": Option(
        "data format; auto takes it from the suffix, .cif_pets (PETS2 dynamical), .cif_cap "
        "(CrysAlisPro dynamical) or .cif_od (CrysAlisPro reduction), and refuses any other",
        "auto",
        choices=("auto", "pets", "crysalis", "crysalis-od"),
    ),
    "jana_m42": Option(
        "Jana .m42: use its refined zone axes and orientation corrections; its unused zones "
        "(flag F) are left out of the least squares",
        file=True,
    ),
    "jana_m50": Option("Jana .m50: use its cell", file=True),
    "jana_m90": Option("Jana .m90: use its intensities where they match a reflection", file=True),
    "jana_blocks": Option(
        "comma-separated Refblock names of the .m42, one per data file, when it holds several "
        "crystals"
    ),
    "exclude_frames": Option(
        "comma-separated 0-based frames left out of the least squares (they stay in the Bloch "
        "calculation), besides the unused .m42 zones",
        "",
    ),
    "folds": Option(
        "K-fold R_free over symmetry-unique reflections: refine on all data, then on each "
        "fold's work set from the input model, and pool R_free; each fold refines one HAR "
        "round with the form factors of the input geometry",
        0,
        int,
        valid=(
            lambda value: value == 0 or value >= 2,
            "needs 0 (no cross-validation) or at least 2",
        ),
    ),
    # engine
    "solvent": Option(
        "auto: swat if the model has a SWAT card, else none; swat: SHELXL's diffuse solvent, "
        "F_c (1 - g exp(-8 pi^2 U sin^2(theta) / lambda^2)), g and U refined from the SWAT card "
        "(not with EXTI)",
        "auto",
        choices=("auto", "none", "swat"),
    ),
    "swat_bounds": Option(
        f"--solvent swat: hold g in [{SWAT_G_RANGE[0]:g}, {SWAT_G_RANGE[1]:g}] and U in "
        f"[{SWAT_U_RANGE[0]:g}, {SWAT_U_RANGE[1]:g}] Å^2, the range of a solvent layer, or leave "
        "them unbounded ('off'), as SHELXL does",
        "on",
        choices=("on", "off"),
    ),
    "fab": Option(
        "a SHELXL .fab file (h k l A B per index, as ABIN reads it), e.g. an Olex2 solvent "
        "mask, added to F_c before the SWAT factor",
        file=True,
    ),
    "max_u": Option(
        "ceiling on the principal values of the displacement parameters, Å^2 (SHELXL holds "
        "U_iso at 2 at most)",
        2.0,
        float,
        metavar="A2",
        valid=_POSITIVE,
    ),
    "release_ordered": Option(
        "drop every DFIX/DANG/SADI/RIGU/ISOR term that binds only well-ordered atoms: non-H, "
        "PART 0, outside the solvent, starting U_eq below UEQ (Å^2)",
        None,
        float,
        metavar="UEQ",
        valid=_POSITIVE,
    ),
    "exact_prox": Option(
        "proximal esd (Å) on each macrocycle's move under --exact; no effect on the converged "
        "model, only on stability",
        0.01,
        float,
        metavar="A",
        valid=_POSITIVE,
    ),
    "maps": Option(
        "write residual.cube, fo.cube and peaks.json (Q peaks and holes) from the refined "
        "model; auto: for cells up to 20000 A^3",
        "auto",
        choices=("auto", "on", "off"),
    ),
    "map_spacing": Option("grid spacing of the maps, Å", 0.25, float, metavar="A", valid=_POSITIVE),
    "su_parameters": Option(
        "full-matrix standard uncertainties in refined.cif up to N parameters (0: none)",
        10000,
        int,
        metavar="N",
        valid=_NOT_NEGATIVE,
    ),
    "swat_esd": Option(
        "--solvent swat: most conjugate-gradient iterations for the esds of g and U when the "
        "full covariance is not formed; an esd whose relative residual is still above 1e-3 is "
        "not reported (0: none)",
        500,
        int,
        metavar="N",
        valid=_NOT_NEGATIVE,
    ),
    # dynamical
    "thickness": Option(
        "starting thickness in A, one value or one per crystal",
        400.0,
        float,
        several="+",
        valid=_POSITIVE,
    ),
    "tilt_c": Option("starting C of the tilt law", 0.473, float),
    "g_max": Option("beam cut-off, 1/A", 1.9, float, valid=_POSITIVE),
    "g_max_refine": Option(
        "resolution cut-off of the reflections in the least squares (one value, or one per "
        "crystal; default --g-max)",
        None,
        float,
        several="+",
        valid=_POSITIVE,
    ),
    "sg_matrix": Option(
        "largest excitation error of a beam in the Bloch matrix, 1/A (Jana's sgmax)",
        0.01,
        float,
        valid=_POSITIVE,
    ),
    "sg_refine": Option(
        "largest excitation error of a refined reflection, 1/A (Jana's sgmaxr)",
        0.1,
        float,
        valid=_POSITIVE,
    ),
    "rsg_max": Option(
        "largest R_Sg of a refined reflection, Jana's csgmaxr (one value, or one per crystal)",
        0.66,
        float,
        several="+",
        valid=_POSITIVE,
    ),
    "dsg_min": Option(
        "smallest margin of a refined reflection inside the rocking range, Jana's dsgmin (one "
        "value, or one per crystal)",
        0.0,
        float,
        several="+",
    ),
    "steps_per_degree": Option(
        "integration steps per degree of frame rotation", 90.0, float, valid=_POSITIVE
    ),
    "absorption": Option(
        "absorptive potential as a fraction a of the elastic one, U_g -> U_g (1 + i a)",
        0.0,
        float,
        valid=_NOT_NEGATIVE,
    ),
    "thickness_model": Option(
        "how thickness varies with the frame: one value per crystal, or Jana's tilt law",
        "tilt",
        choices=("crystal", "tilt"),
    ),
    "mosaic": Option(
        "starting beam spread, degrees (refined with the thickness); 0 = off",
        0.008,
        float,
        valid=_NOT_NEGATIVE,
    ),
    "solver": Option(
        "propagator: eigh (fastest) or matrix_exp (differentiable on degenerate beam sets)",
        "eigh",
        choices=("eigh", "matrix_exp"),
    ),
    "thickness_profile": Option(
        "thickness distribution across the crystal: one thickness, or a ribbon (lens) "
        "cross-section",
        "ribbon",
        choices=("flat", "ribbon"),
    ),
    "flatness": Option(
        "ribbon flatness, maximum thickness over width", 0.3, float, valid=_POSITIVE
    ),
    "thickness_points": Option(
        "thickness intervals that sample the ribbon", 8, int, valid=AT_LEAST_ONE
    ),
    "block": Option("integration points sharing one beam list", 16, int, valid=AT_LEAST_ONE),
    "no_checkpoint": Option(
        "keep the Bloch forward pass for the backward pass (faster, more memory)", False, bool
    ),
    "gpu_memory": Option(
        "memory in GB that one batch of Bloch matrices may take on the device (default: an "
        "eighth of the free device memory, 2 on a CPU)",
        None,
        float,
        valid=_POSITIVE,
    ),
    # output
    "save_table": Option(
        "also write the ml table to the run directory as table.tsc (table_<k>.tsc after a HAR "
        "iteration)",
        False,
        bool,
    ),
}

#: The machine and structure settings a run records under ``settings``, in this order.
RECORDED_SETTINGS = tuple(f.name for f in fields(Settings) if f.name != "origins")

_SETTINGS = (
    "model",
    "device",
    "radiation",
    "partition",
    "unit",
    "charge",
    "multiplicity",
    "fragment",
)
_MODEL = (
    "model",
    "device",
    "partition",
    "unit",
    "charge",
    "multiplicity",
    "fragment",
    "deterministic",
)

#: The options of each command, in ``--help`` order.
COMMANDS: dict[str, tuple[str, ...]] = {
    K: (
        "config",
        "json",
        "force",
        "ff",
        "har_iterations",
        "convergence",
        "tol",
        "table",
        "solvent",
        "swat_bounds",
        "cycles",
        "iterations",
        "lmax",
        "chunk",
        "precision",
        "free_h",
        "disorder_steps",
        "max_u",
        "release_ordered",
        "exact",
        "exact_chunk",
        "exact_prox",
        "free_fraction",
        "free_seed",
        "free_file",
        "merge",
        "maps",
        "map_spacing",
        "su_parameters",
        "swat_esd",
        "fab",
        "distributed",
        *_SETTINGS,
        "deterministic",
    ),
    D: (
        "json",
        "force",
        "ff",
        "save_table",
        "har_iterations",
        "table",
        "format",
        "jana_m42",
        "jana_m50",
        "jana_m90",
        "jana_blocks",
        "thickness",
        "tilt_c",
        "cycles",
        "iterations",
        "converge_tol",
        "fix_thickness",
        "exclude_frames",
        "folds",
        "fold_cycles",
        "free_seed",
        "distributed",
        *_MODEL,
        "g_max",
        "g_max_refine",
        "sg_matrix",
        "sg_refine",
        "rsg_max",
        "dsg_min",
        "steps_per_degree",
        "absorption",
        "thickness_model",
        "mosaic",
        "solver",
        "thickness_profile",
        "flatness",
        "thickness_points",
        "block",
        "no_checkpoint",
        "gpu_memory",
        "precision",
    ),
}


def recorded(command: str, *, apart: Sequence[str] = ()) -> tuple[str, ...]:
    """The options of a command that its ``result.json`` records under ``options``.

    Args:
        command: A key of ``COMMANDS``.
        apart: Options recorded elsewhere in the result.

    Returns:
        The options the command takes, in their order, but those of ``COMMAND_LINE``, those of
        ``RECORDED_SETTINGS`` (recorded under ``settings``) and ``apart``.
    """
    return tuple(
        name
        for name in COMMANDS[command]
        if name not in (*COMMAND_LINE, *RECORDED_SETTINGS, *apart)
    )


def at(value: Any, command: str | None) -> Any:
    """The value of an option field for a command: the command's entry of a ``By``.

    Args:
        value: A field of an ``Option``.
        command: A key of ``COMMANDS``; ``None`` for a field that does not depend on it.

    Returns:
        The value.
    """
    return value.get(command) if isinstance(value, By) else value


def default(name: str, command: str | None = None) -> Any:
    """The default of an option.

    Args:
        name: A key of ``OPTIONS``.
        command: The command, for a default that depends on it.

    Returns:
        The default.
    """
    return at(OPTIONS[name].default, command)


def check_option(
    name: str,
    value: Any,
    command: str | None = None,
    *,
    shown: str | None = None,
) -> None:
    """Refuse a value of an option as :func:`~formfactory.core.settings.check_value` refuses it.

    A value that is refused raises the ``InputError`` of ``check_value``.

    Args:
        name: A key of ``OPTIONS``.
        value: The value, a list of them for an option that takes several.
        command: The command, for choices and checks that depend on it.
        shown: How the refusal writes the value (default: the value itself).
    """
    option = OPTIONS[name]
    check_value(
        name,
        value,
        type=option.type,
        choices=at(option.choices, command),
        valid=at(option.valid, command),
        several=option.several is not None,
        shown=shown,
    )


def parse_option(name: str, text: str, command: str | None = None) -> Any:
    """The value of an option from the text of its flag, as ``parse_value`` reads it.

    A text that is not accepted raises the ``InputError`` of
    :func:`~formfactory.core.settings.parse_value`.

    Args:
        name: A key of ``OPTIONS``.
        text: Its text.
        command: The command, for choices and checks that depend on it.

    Returns:
        The value, a lower-case choice, an integer or a number.
    """
    option = OPTIONS[name]
    return parse_value(
        name,
        text,
        type=option.type,
        choices=at(option.choices, command),
        valid=at(option.valid, command),
    )


@dataclass(frozen=True)
class EngineSpec:
    """The resolved options of one run of a command, with the origin of each value.

    Every setting (``RECORDED_SETTINGS``) is in it, whether or not the command takes it as a
    flag; the options of the command line alone (``COMMAND_LINE``) are not.

    Attributes:
        command: The command, a key of ``COMMANDS``.
        values: ``{name: value}``.
        origins: ``{name: origin}``: ``"flag"`` (the command line or its ``--config`` file),
            ``"yaml"`` (the structure's ``NAME.formfactory.yaml``), ``"environment"``,
            ``"config"`` (the settings file) or ``"default"``.
    """

    command: str
    values: Mapping[str, Any]
    origins: Mapping[str, str]

    @property
    def settings(self) -> Settings:
        """The settings of the run, checked as :class:`Settings` checks its values.

        A value that is refused raises its ``InputError``.

        Returns:
            The settings, with their origins.
        """
        return Settings(
            **{name: self.values[name] for name in RECORDED_SETTINGS},
            origins=MappingProxyType({name: self.origins[name] for name in RECORDED_SETTINGS}),
        )

    def with_values(self, **values: Any) -> EngineSpec:
        """The run with some values replaced; origins kept.

        The routes take this step once they know what resolution could not: the device the
        run takes (``auto`` decided, ``cuda:N`` for a rank), the radiation of a structure
        read without a wavelength, a solvent model or mask found in the input.

        Args:
            **values: New values, by option name.

        Returns:
            The new run.

        Raises:
            KeyError: The run has no such option.
        """
        for name in values:
            if name not in self.values:
                raise KeyError(name)
        return EngineSpec(self.command, MappingProxyType({**self.values, **values}), self.origins)

    def __getitem__(self, name: str) -> Any:
        """The value of an option.

        Args:
            name: A key of ``OPTIONS``.

        Returns:
            The value.
        """
        return self.values[name]


def resolve(
    command: str,
    given: Mapping[str, Any],
    *,
    structure: str | Path | None = None,
    wavelength: float | None = None,
) -> EngineSpec:
    """The run specification of a command from what it was given, its input and the machine.

    Args:
        command: A key of ``COMMANDS``.
        given: Values given to the command (flags, and the ``--config`` file's values, which
            the parser takes as flags), ``None`` where not given; a switch counts as given when
            it differs from its default.
        structure: The structure file whose ``NAME.formfactory.yaml`` gives the structure
            settings (:func:`~formfactory.core.settings.read_settings`); ``None`` reads no such
            file. A key the command does not take (``damping`` in ``refine kinematical``) is
            not taken from the file, since every command reads the same file.
        wavelength: The ``CELL`` wavelength of the input, Å; ``radiation=auto`` becomes
            electrons below 0.1 Å, else X-rays. Without one, ``auto`` stays, for the routes to
            decide by the structure they read.

    Returns:
        The specification.

    Raises:
        InputError: ``given`` names an option the command does not take, or gives a value that is
            not of the option's type or one of its choices or fails its test, as a flag's value
            would be refused; or the structure's settings file or the settings file cannot be
            read.
    """
    for name, value in given.items():
        if name not in COMMANDS[command]:
            raise InputError(f"formfactory {command} has no option {name}")
        if value is not None:
            check_option(name, value, command)
    settings = Settings.resolve(
        structure,
        wavelength=wavelength,
        keys=COMMANDS[command],
        **{name: value for name, value in given.items() if name in RECORDED_SETTINGS},
    )
    resolved = {
        name: (getattr(settings, name), settings.origins[name]) for name in RECORDED_SETTINGS
    }
    for name in COMMANDS[command]:
        option = OPTIONS[name]
        if name in resolved or name in COMMAND_LINE:
            continue
        value, fallback = given.get(name), default(name, command)
        resolved[name] = (
            (value, "flag")
            if value is not None and (option.type is not bool or value != fallback)
            else (fallback, "default")
        )
    return EngineSpec(
        command,
        MappingProxyType({name: v for name, (v, _) in resolved.items()}),
        MappingProxyType({name: s for name, (_, s) in resolved.items()}),
    )
