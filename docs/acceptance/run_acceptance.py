"""Acceptance run of formfactory: the five worked examples against stored expected values.

    python docs/acceptance/run_acceptance.py WORKDIR [--examples NAME ...] [--skip TOOL ...]

Runs the commands of the pages under ``docs/src/tutorials`` in a fresh WORKDIR with the data of
``docs/tutorials_data``, reads the numbers the pages report from the outputs, compares them with
``expected.json`` and prints one table. The exit status is 1 if any quantity is outside its
tolerance, a command fails or a page no longer prints a command of ``COMMANDS``; skipped groups are
listed in the table and do not fail the run.

Needs: the density model (``FORMFACTORY_MODEL`` or ``formfactory fetch-model``), SHELXL as
``shelxl`` on the path and set up for ``formfactory-shelxl``, Olex2 (``--olex2-dir`` or
``OLEX2_DIR``), a GPU for 3UI4 and the dynamical example, and the network for the neutron
structure.
"""

import argparse
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from dataclasses import dataclass, field, replace
from pathlib import Path
from types import ModuleType

HERE = Path(__file__).resolve().parent
DOCS = HERE.parent
NEUTRON_URL = "https://www.crystallography.net/cod/7050084.cif"

EXAMPLES = {
    "alanine-shelxl": "alanine-shelxl.md",
    "alanine-olex2": "alanine-olex2.md",
    "glycine-ed": "glycine-ed.md",
    "pdb-3ui4": "pdb-3ui4.md",
    "glycine-dynamical": "glycine-dynamical.md",
}
DATA = {
    "alanine-shelxl": "alanine",
    "alanine-olex2": "alanine",
    "glycine-ed": "glycine-ed",
    "pdb-3ui4": "pdb-3ui4",
    "glycine-dynamical": "glycine-dynamical",
}

DYNAMICAL = (
    "formfactory refine dynamical m.ins aGly7gd_filter_dyn_s2m5.cif_pets runs/iam --ff iam "
    "--folds 5 "
    "--jana-m42 glycine_dyn.m42 --jana-m50 glycine_dyn.m50 --jana-m90 glycine_dyn.m90 "
    "--rsg-max 0.7 --dsg-min 0.0015 --thickness 401.9969 --thickness-model crystal "
    "--thickness-profile flat --mosaic 0 --steps-per-degree 60 --no-checkpoint"
)
PDB_ENGINE = "formfactory refine kinematical m.ins m.hkl runs/{0} --ff {0} --solvent swat"
ALA_ML = "formfactory-shelxl ALA --rounds 10"
ALA_AFIX = "sed -i '/^AFIX/d' ALA.ins"
ALA_WGHT = "sed -i \"s/^WGHT.*/$(grep '^WGHT' ALA.res | tail -1)/\" ALA.ins"


@dataclass
class Step:
    """A command of a page, run in ``folder``; ``printed`` is False for a variant in words."""

    example: str
    group: str
    name: str
    command: str
    needs: tuple[str, ...] = ()
    printed: bool = True
    folder: str = "."


# group, name, folder, command, printed: the SHELXL steps of the alanine page, with the weight
# update of step 5, which the page prints for ml_free and describes in words for ml
ALANINE = [
    (
        "shelxl",
        "prepare",
        ".",
        "for run in iam ml iam_free ml_free; do mkdir $run; cp ALA.res $run/ALA.ins; "
        "cp ALA.hkl $run; done",
        True,
    ),
    ("shelxl", "iam", "iam", "shelxl ALA", True),
    ("shelxl", "ml", "ml", ALA_ML, True),
    ("shelxl", "iam_free.afix", "iam_free", ALA_AFIX, True),
    ("shelxl", "iam_free", "iam_free", "shelxl ALA", True),
    ("shelxl", "ml_free.afix", "ml_free", ALA_AFIX, True),
    ("shelxl", "ml_free", "ml_free", ALA_ML, True),
    ("weights", "ml_free.wght", "ml_free", ALA_WGHT, True),
    ("weights", "ml_free.weights", "ml_free", ALA_ML, True),
    ("weights", "ml.wght", "ml", ALA_WGHT, False),
    ("weights", "ml.weights", "ml", ALA_ML, False),
]

# Every command of the five pages, as the pages print them (whitespace and line breaks aside).
# ``check_pages`` checks the printed ones against the page sources. The Olex2 page compares with
# the free-hydrogen SHELXL folders of the alanine page, so it runs their steps in one group.
COMMANDS = [
    *(
        Step("alanine-shelxl", group, name, command, ("shelxl",), printed, folder)
        for group, name, folder, command, printed in ALANINE
    ),
    *(
        Step("alanine-olex2", "shelxl", name, command, ("shelxl",), False, folder)
        for _, name, folder, command, _ in ALANINE
        if folder in (".", "iam_free", "ml_free")
    ),
    Step("alanine-olex2", "olex2", "free", "grep -vi '^AFIX' ALA.res > ALA_free.ins", ("olex2",)),
    Step(
        "alanine-olex2", "olex2", "tsc", "formfactory tsc ALA_free.ins ALA.hkl ALA.tsc", ("olex2",)
    ),
    Step(
        "glycine-ed",
        "shelxl",
        "prepare",
        "for run in iam ml; do mkdir $run; cp glycine.ins glycine.hkl $run; done",
        ("shelxl",),
    ),
    Step("glycine-ed", "shelxl", "iam", "shelxl glycine", ("shelxl",), folder="iam"),
    Step(
        "glycine-ed",
        "shelxl",
        "ml",
        "formfactory-shelxl glycine --rounds 10",
        ("shelxl",),
        folder="ml",
    ),
    Step(
        "glycine-ed",
        "olex2",
        "tsc",
        "formfactory tsc glycine.ins glycine.hkl glycine.tsc",
        ("olex2",),
    ),
    Step("pdb-3ui4", "engine", "iam", PDB_ENGINE.format("iam"), ("gpu",)),
    Step(
        "pdb-3ui4",
        "engine",
        "ml",
        PDB_ENGINE.format("ml") + " --har-iterations 2 --convergence none",
        ("gpu",),
    ),
    Step(
        "pdb-3ui4",
        "shelxl",
        "prepare",
        "for run in shx_iam shx; do mkdir $run; "
        "sed 's/^L.S. 10 -1/CGLS 10 -1/' m.ins > $run/m.ins; cp m.hkl $run; done",
        ("shelxl",),
    ),
    Step("pdb-3ui4", "shelxl", "shx_iam", "shelxl m", ("shelxl",), folder="shx_iam"),
    Step(
        "pdb-3ui4",
        "shelxl",
        "shx",
        "formfactory-shelxl m --rounds 10",
        ("shelxl", "gpu"),
        folder="shx",
    ),
    Step("glycine-dynamical", "engine", "iam", DYNAMICAL, ("gpu",)),
    Step(
        "glycine-dynamical",
        "engine",
        "ml",
        DYNAMICAL.replace("--ff iam", "--ff ml").replace("runs/iam", "runs/ml"),
        ("gpu",),
        False,
    ),
]

# Tolerance of each kind of quantity: SHELXL and Olex2 R1 in points, X-H distances in mA, and so on.
TOLERANCE = {
    "R1": 0.03,
    "wR2": 0.05,
    "GooF": 0.02,
    "rounds": 1,
    "xh": 2.0,
    "R1_ed": 0.05,
    "shell": 0.3,
    "shell_n": 0,
    "pdb_R1": 0.10,
    "pdb_Rfree": 0.15,
    "dyn_R": 0.1,
    "dyn_held": 0.15,
    "dyn_fold": 0.3,
    "thickness": 15.0,
    "gpu": 1.0,
}


@dataclass
class Row:
    """A line of the table: ``status`` is PASS, FAIL, SKIP or INFO."""

    example: str
    quantity: str
    expected: float | None
    got: float | None
    tol: float | None
    status: str
    note: str = ""


@dataclass
class Context:
    """State of one run: directories, tools, the values read and the rows of the table."""

    work: Path
    env: dict
    deterministic: bool
    olex2_dir: Path | None
    neutron: Path | None
    values: dict = field(default_factory=dict)
    kinds: dict = field(default_factory=dict)
    rows: list = field(default_factory=list)
    timings: dict = field(default_factory=dict)
    gpu_peak: dict = field(default_factory=dict)
    skipped: set = field(default_factory=set)
    examples: list = field(default_factory=list)


def load(name: str, path: Path) -> ModuleType:
    """Import a script by path."""
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def normalise(text: str) -> str:
    """Text of a page with line continuations joined and whitespace collapsed."""
    return re.sub(r"\s+", " ", re.sub(r"\\\n", " ", text))


def check_pages() -> list[Row]:
    """One row per printed command: does the page still print it?"""
    rows = []
    pages = DOCS / "src" / "tutorials"
    if not pages.is_dir():
        return [
            Row(
                "pages",
                "commands printed on the pages",
                None,
                None,
                None,
                "SKIP",
                f"{pages} not found",
            )
        ]
    for step in COMMANDS:
        if not step.printed:
            continue
        found = f"$ {step.command}" in normalise((pages / EXAMPLES[step.example]).read_text())
        rows.append(
            Row(
                step.example,
                f"page prints `{step.command[:60]}`",
                None,
                None,
                None,
                "PASS" if found else "FAIL",
                "" if found else f"not found in {EXAMPLES[step.example]}",
            )
        )
    return rows


def peak_memory(path: Path) -> float | None:
    """Peak CUDA memory reserved by PyTorch (GiB) in the file the command wrote, if any."""
    if not path.exists():
        return None
    return json.loads(path.read_text())["max_memory_reserved"] / 2**30


def log_file(ctx: Context, example: str, group: str, name: str) -> Path:
    """The file that holds the output of a step."""
    return ctx.work / "logs" / f"{example}_{group}_{name}.log"


def run_step(ctx: Context, step: Step) -> bool:
    """Run one command in its folder of the example; the output goes to ``logs/``."""
    folder = ctx.work / step.example / step.folder
    (ctx.work / "logs").mkdir(exist_ok=True)
    command = step.command
    if ctx.deterministic and re.match(r"formfactory (tsc|refine)", command):
        command += " --deterministic"
    log = log_file(ctx, step.example, step.group, step.name)
    peak_file = ctx.work / "logs" / f"{step.example}_{step.group}_{step.name}.peak.json"
    start = time.time()
    with open(log, "w") as out:
        done = subprocess.run(
            command,
            shell=True,
            cwd=folder,
            env={**ctx.env, "FORMFACTORY_PEAK_MEMORY": str(peak_file)},
            stdout=out,
            stderr=subprocess.STDOUT,
        )
    ctx.timings[(step.example, step.group, step.name)] = time.time() - start
    if "gpu" in step.needs and (peak := peak_memory(peak_file)) is not None:
        ctx.gpu_peak[(step.example, step.name)] = peak
    if done.returncode:
        ctx.rows.append(
            Row(
                step.example,
                f"`{command[:60]}` ran",
                None,
                None,
                None,
                "FAIL",
                f"exit {done.returncode}, see {log}",
            )
        )
    return not done.returncode


def put(ctx: Context, example: str, key: str, value: float, kind: str) -> None:
    """Record a value read from the outputs; ``kind`` selects its tolerance."""
    ctx.values[(example, key)] = value
    ctx.kinds[(example, key)] = kind


def result(folder: Path) -> dict:
    """Contents of the ``result.json`` of a run directory."""
    return json.loads((folder / "result.json").read_text())


def xh_differences(ctx: Context, res: Path) -> list[float]:
    """X-H distances (mA) of a refined model minus the neutron ones, paired per parent atom."""
    xh = load("xh_lengths", DOCS / "tutorials_figures" / "xh_lengths.py")
    model, ref = (
        xh.xh_by_parent(str(res), str(ctx.neutron)),
        xh.xh_by_parent(str(ctx.neutron), str(ctx.neutron)),
    )
    pairs = [zip(model[key][1], ref[key][1], strict=True) for key in ref]
    return [1000 * (m[0] - n[0]) for pair in pairs for m, n in pair]


def xh_rows(ctx: Context, example: str, prefix: str, res: Path) -> None:
    """Record the rms and the mean of the X-H differences of a refined model."""
    if ctx.neutron is None or not res.exists():
        return
    diff = xh_differences(ctx, res)
    put(ctx, example, f"{prefix}.xh_rms (mA)", (sum(d * d for d in diff) / len(diff)) ** 0.5, "xh")
    put(ctx, example, f"{prefix}.xh_mean (mA)", sum(diff) / len(diff), "xh")


def shelxl_numbers(
    ctx: Context, example: str, prefix: str, lst: Path, kind: str = "R1", fit: tuple = ()
) -> float | None:
    """Record R1 (and ``fit``: wR2, GooF) of the last cycle of a SHELXL listing; return R1(Free)."""
    text = lst.read_text(errors="replace")
    r1 = re.findall(r"^ R1 = +([\d.]+) for +\d+ Fo > 4sig", text, re.M)
    free = re.findall(r"^ R1\(Free\) = +([\d.]+) for", text, re.M)
    wr2, goof = re.findall(r"^ wR2 = +([\d.]+), GooF = S = +([\d.]+),", text, re.M)[-1]
    put(ctx, example, f"{prefix}.R1 (%)", 100 * float(r1[-1]), kind)
    if "wR2" in fit:
        put(ctx, example, f"{prefix}.wR2 (%)", 100 * float(wr2), "wR2")
    if "GooF" in fit:
        put(ctx, example, f"{prefix}.GooF", float(goof), "GooF")
    return float(free[-1]) if free else None


def dropin_numbers(ctx: Context, example: str, prefix: str, log: Path) -> float | None:
    """Record the SHELXL runs of ``formfactory-shelxl``; return its R1(Free) with the term."""
    lines = [line for line in log.read_text().splitlines() if line.startswith("formfactory-shelxl")]
    updates = sum("since the last update:" in line for line in lines)
    put(ctx, example, f"{prefix}.rounds", updates + 1, "rounds")
    pattern = r"R1\(Free\) = ([\d.]+) for .* with the aspherical term"
    free = [m.group(1) for line in lines if (m := re.search(pattern, line))]
    return float(free[-1]) if free else None


def cif_r1(cif: Path) -> float:
    """``_refine_ls_R_factor_gt`` of a CIF that SHELXL wrote."""
    return next(
        float(line.split()[1])
        for line in cif.read_text().splitlines()
        if line.startswith("_refine_ls_R_factor_gt")
    )


def olex2_variant(
    ctx: Context,
    example: str,
    name: str,
    ins: str,
    hkl: str,
    ml: bool,
    neutron_xh: bool,
    cycles: int,
    kind: str,
) -> Path:
    """Run ``olex2_loop`` for one variant, record R1 and the rounds, return its directory."""
    loop = load("olex2_loop", HERE / "olex2_loop.py")
    folder = ctx.work / example
    work = folder / "olex2" / name
    start = time.time()
    # loop runs the table command of the page after each refinement
    res = loop.run(
        ctx.olex2_dir, folder / ins, folder / hkl, work, ml, neutron_xh, cycles, 8 if ml else 1
    )
    ctx.timings[(example, "olex2", name)] = time.time() - start
    last = res["history"][-1]
    put(ctx, example, f"olex2.{name}.R1 (%)", 100 * last["R1"], kind)
    if ml:
        put(ctx, example, f"olex2.{name}.rounds", res["rounds"], "rounds")
        for i in (0, 1):
            if example == "alanine-olex2" and len(res["history"]) > i:
                put(
                    ctx,
                    example,
                    f"olex2.{name}.R1 round {i + 1} (%)",
                    100 * res["history"][i]["R1"],
                    kind,
                )
    return work


def measure_alanine_shelxl(ctx: Context) -> None:
    """Read the numbers of the four refinements of the SHELXL alanine page."""
    ex, folder = "alanine-shelxl", ctx.work / "alanine-shelxl"
    for hydrogens, ff, run in (
        ("riding", "iam", "iam"),
        ("riding", "ml", "ml"),
        ("free", "iam", "iam_free"),
        ("free", "ml", "ml_free"),
    ):
        fit = ("GooF",) if run == "ml_free" else ()
        shelxl_numbers(ctx, ex, f"{hydrogens}.{ff}", folder / run / "ALA.lst", fit=fit)
        if ff == "ml":
            dropin_numbers(ctx, ex, f"{hydrogens}.{ff}", log_file(ctx, ex, "shelxl", run))
    xh_rows(ctx, ex, "free.iam", folder / "iam_free" / "ALA.res")


def measure_alanine_weights(ctx: Context) -> None:
    """Read the numbers of the ML refinements of the SHELXL alanine page after the weight update."""
    ex, folder = "alanine-shelxl", ctx.work / "alanine-shelxl"
    for hydrogens, run in (("riding", "ml"), ("free", "ml_free")):
        lst = folder / run / "ALA.lst"
        fit = ("wR2", "GooF") if run == "ml_free" else ("GooF",)
        shelxl_numbers(ctx, ex, f"{hydrogens}.ml.weights", lst, fit=fit)
    xh_rows(ctx, ex, "free.ml.weights", folder / "ml_free" / "ALA.res")


def measure_alanine_olex2_shelxl(ctx: Context) -> None:
    """Read the SHELXL row of the Olex2 alanine page from the CIF and the model of each folder."""
    ex, folder = "alanine-olex2", ctx.work / "alanine-olex2"
    for ff, run in (("iam", "iam_free"), ("ml", "ml_free")):
        put(ctx, ex, f"shelxl.{ff}.R1 (%)", 100 * cif_r1(folder / run / "ALA.cif"), "R1")
        xh_rows(ctx, ex, f"shelxl.{ff}", folder / run / "ALA.res")


def measure_alanine_olex2(ctx: Context) -> None:
    """Run the Olex2 loops of the alanine page and read their numbers."""
    ex = "alanine-olex2"
    for name, ml in (("iam", False), ("ml", True)):
        work = olex2_variant(
            ctx, ex, name, "ALA_free.ins", "ALA.hkl", ml, False, 20 if ml else 60, "R1"
        )
        xh_rows(ctx, ex, f"olex2.{name}", work / "ALA_free.res")


def measure_glycine_shelxl(ctx: Context) -> None:
    """Read the SHELXL numbers of the glycine ED page."""
    ex = "glycine-ed"
    for ff in ("iam", "ml"):
        shelxl_numbers(ctx, ex, f"shelxl.{ff}", ctx.work / ex / ff / "glycine.lst", "R1_ed")
    dropin_numbers(ctx, ex, "shelxl.ml", log_file(ctx, ex, "shelxl", "ml"))


def measure_glycine_olex2(ctx: Context) -> None:
    """Run the Olex2 loops of the glycine ED page and read R1 and the shell R1."""
    ex = "glycine-ed"
    shells = load("shell_r1", DOCS / "tutorials_figures" / "shell_r1.py")
    for distances, neutron in (("xray", False), ("neutron", True)):
        for name, ml in (("iam", False), ("ml", True)):
            work = olex2_variant(
                ctx,
                ex,
                f"{distances}.{name}",
                "glycine.ins",
                "glycine.hkl",
                ml,
                neutron,
                20 if ml else 60,
                "R1_ed",
            )
            fcf = work / "glycine.fcf"
            if neutron and fcf.exists():
                for shell in shells.shell_r1(str(fcf)):
                    put(
                        ctx,
                        ex,
                        f"shell {shell['s_lo']:.1f}-{shell['s_hi']:.2f}.{name}.R1 (%)",
                        shell["R1"],
                        "shell",
                    )
                    put(
                        ctx,
                        ex,
                        f"shell {shell['s_lo']:.1f}-{shell['s_hi']:.2f}.n",
                        shell["n"],
                        "shell_n",
                    )


def measure_pdb(ctx: Context) -> None:
    """Read the numbers of the engine refinements of the 3UI4 page."""
    ex, runs = "pdb-3ui4", ctx.work / "pdb-3ui4" / "runs"
    for ff in ("iam", "ml"):
        if (runs / ff / "result.json").exists():
            r = result(runs / ff)
            put(ctx, ex, f"engine.{ff}.R1 (%)", 100 * r["R1"], "pdb_R1")
            put(ctx, ex, f"engine.{ff}.R_free (%)", 100 * r["R1_free"], "pdb_Rfree")
            if ff == "ml":
                put(ctx, ex, "engine.ml.rounds", len(r["har_iterations"]), "rounds")
    if (ex, "ml") in ctx.gpu_peak:
        put(ctx, ex, "engine.ml.peak reserved GPU memory (GiB)", ctx.gpu_peak[(ex, "ml")], "gpu")


def measure_pdb_shelxl(ctx: Context) -> None:
    """Read the numbers of the SHELXL refinements of the 3UI4 page."""
    ex = "pdb-3ui4"
    free = shelxl_numbers(ctx, ex, "shelxl.iam", ctx.work / ex / "shx_iam" / "m.lst", "pdb_R1")
    put(ctx, ex, "shelxl.iam.R_free (%)", 100 * free, "pdb_Rfree")
    free = shelxl_numbers(ctx, ex, "shelxl.ml", ctx.work / ex / "shx" / "m.lst", "pdb_R1")
    put(ctx, ex, "shelxl.ml.R_free of m.lst (%)", 100 * free, "pdb_Rfree")
    free = dropin_numbers(ctx, ex, "shelxl.ml", log_file(ctx, ex, "shelxl", "shx"))
    put(ctx, ex, "shelxl.ml.R_free (%)", 100 * free, "pdb_Rfree")


def measure_dynamical(ctx: Context) -> None:
    """Read the numbers of the dynamical glycine page."""
    ex, runs = "glycine-dynamical", ctx.work / "glycine-dynamical" / "runs"
    for ff in ("iam", "ml"):
        if not (runs / ff / "result.json").exists():
            continue
        r = result(runs / ff)
        put(ctx, ex, f"{ff}.R(obs) (%)", 100 * r["R1"], "dyn_R")
        put(ctx, ex, f"{ff}.held-out R, pooled (%)", 100 * r["R1_free"], "dyn_held")
        put(ctx, ex, f"{ff}.thickness (A)", r["refined_thickness"][0], "thickness")
        for k, fold in sorted(r["folds"]["per_fold"].items(), key=lambda item: int(item[0])):
            put(
                ctx,
                ex,
                f"{ff}.held-out R, fold {int(k) + 1} (%)",
                100 * fold["free"]["Robs"],
                "dyn_fold",
            )
        if (ex, ff) in ctx.gpu_peak and ff == "ml":
            put(ctx, ex, "ml.peak reserved GPU memory (GiB)", ctx.gpu_peak[(ex, ff)], "gpu")


# example, group -> (needs, runner of its steps, measurement)
GROUPS = {
    ("alanine-shelxl", "shelxl"): (("shelxl",), measure_alanine_shelxl),
    ("alanine-shelxl", "weights"): (("shelxl",), measure_alanine_weights),
    ("alanine-olex2", "shelxl"): (("shelxl",), measure_alanine_olex2_shelxl),
    ("alanine-olex2", "olex2"): (("olex2",), measure_alanine_olex2),
    ("glycine-ed", "shelxl"): (("shelxl",), measure_glycine_shelxl),
    ("glycine-ed", "olex2"): (("olex2",), measure_glycine_olex2),
    ("pdb-3ui4", "engine"): (("gpu",), measure_pdb),
    ("pdb-3ui4", "shelxl"): (("shelxl", "gpu"), measure_pdb_shelxl),
    ("glycine-dynamical", "engine"): (("gpu",), measure_dynamical),
}


def missing_tools(args: argparse.Namespace, ctx: Context) -> dict[str, str]:
    """Reason for each need that is skipped or unavailable."""
    gone = {}
    if "shelxl" in args.skip:
        gone["shelxl"] = "skipped by --skip shelxl"
    elif not shutil.which("shelxl", path=ctx.env.get("PATH")):
        gone["shelxl"] = "no shelxl on the PATH"
    if "olex2" in args.skip:
        gone["olex2"] = "skipped by --skip olex2"
    elif ctx.olex2_dir is None or not (ctx.olex2_dir / "olex2c").exists():
        gone["olex2"] = "olex2c not found (set --olex2-dir or OLEX2_DIR)"
    if "gpu" in args.skip:
        gone["gpu"] = "skipped by --skip gpu"
    elif subprocess.run(
        ["python", "-c", "import torch,sys; sys.exit(not torch.cuda.is_available())"],
        capture_output=True,
    ).returncode:
        gone["gpu"] = "no CUDA device"
    if "network" in args.skip:
        gone["network"] = "skipped by --skip network"
    return gone


def fetch_neutron(ctx: Context, args: argparse.Namespace, gone: dict) -> None:
    """Set ``ctx.neutron`` to the given neutron structure or download COD 7050084."""
    if args.neutron_cif:
        ctx.neutron = Path(args.neutron_cif).resolve()
        return
    if "network" in gone:
        return
    target = ctx.work / "neutron-7050084.cif"
    done = subprocess.run(
        ["curl", "-sSfL", "-o", str(target), NEUTRON_URL], capture_output=True, text=True
    )
    if not done.returncode:
        ctx.neutron = target


def group_of(example: str, key: str) -> str:
    """The group of ``GROUPS`` that measures a quantity."""
    if example == "glycine-ed":
        return "olex2" if key.startswith(("olex2", "shell")) else "shelxl"
    if example == "pdb-3ui4":
        return "shelxl" if key.startswith("shelxl") else "engine"
    if example == "alanine-olex2":
        return "shelxl" if key.startswith("shelxl") else "olex2"
    if example == "alanine-shelxl":
        return "weights" if ".weights." in key else "shelxl"
    return "engine"


def compare(ctx: Context, expected: dict) -> None:
    """Turn the values read into rows against the expected ones."""
    for (example, key), value in sorted(
        ctx.values.items(), key=lambda item: list(EXAMPLES).index(item[0][0])
    ):
        entry = expected.get(example, {}).get(key)
        if entry is None:
            ctx.rows.append(Row(example, key, None, value, None, "FAIL", "no expected value"))
            continue
        ok = abs(value - entry["expected"]) <= entry["tol"] + 1e-9
        ctx.rows.append(
            Row(example, key, entry["expected"], value, entry["tol"], "PASS" if ok else "FAIL")
        )
    for (example, group, name), seconds in ctx.timings.items():
        ctx.rows.append(Row(example, f"wall time, {group} {name} (s)", None, seconds, None, "INFO"))
    seen = set(ctx.values)
    for example, entries in expected.items():
        for key, entry in entries.items():
            skipped = (example, group_of(example, key)) in ctx.skipped or (
                "xh_" in key and ctx.neutron is None
            )
            if (example, key) not in seen and example in ctx.examples and not skipped:
                row = Row(example, key, entry["expected"], None, entry["tol"], "FAIL")
                ctx.rows.append(replace(row, note="not measured"))


def table(rows: list[Row]) -> str:
    """The rows as aligned text."""

    def fmt(x: float | None, digits: int = 2) -> str:
        return "" if x is None else f"{x:.{digits}f}"

    header = ["example", "quantity", "expected", "got", "tol", "result", "note"]
    body = [
        [r.example, r.quantity, fmt(r.expected), fmt(r.got), fmt(r.tol), r.status, r.note]
        for r in rows
    ]
    widths = [max(len(line[i]) for line in [header, *body]) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(w) for cell, w in zip(line, widths, strict=True)).rstrip()
        for line in [header, *body]
    )


def main() -> int:
    """Run the selected examples and print the table; the exit status is 1 if any row failed."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "workdir", type=Path, help="fresh directory for the runs (must not exist or be empty)"
    )
    parser.add_argument("--examples", nargs="+", choices=list(EXAMPLES), default=list(EXAMPLES))
    parser.add_argument(
        "--skip", nargs="+", choices=["shelxl", "olex2", "gpu", "network"], default=[]
    )
    parser.add_argument("--expected", type=Path, default=HERE / "expected.json")
    parser.add_argument(
        "--olex2-dir",
        type=Path,
        default=Path(os.environ["OLEX2_DIR"]) if "OLEX2_DIR" in os.environ else None,
    )
    parser.add_argument(
        "--neutron-cif", help="neutron structure of L-alanine (COD 7050084); downloaded when absent"
    )
    parser.add_argument(
        "--no-deterministic", action="store_true", help="do not add --deterministic to the commands"
    )
    parser.add_argument(
        "--write-expected",
        type=Path,
        help="write the measured values with the default tolerances to this file",
    )
    args = parser.parse_args()

    work = args.workdir.resolve()
    if work.exists() and any(work.iterdir()):
        parser.error(f"{work} is not empty")
    work.mkdir(parents=True, exist_ok=True)
    ctx = Context(work, dict(os.environ), not args.no_deterministic, args.olex2_dir, None)
    gone = missing_tools(args, ctx)
    fetch_neutron(ctx, args, gone)
    rows = check_pages()
    if ctx.neutron is None:
        rows.append(
            Row(
                "alanine",
                "X-H distances against neutron",
                None,
                None,
                None,
                "SKIP",
                "no neutron structure (--neutron-cif, or the network for COD 7050084)",
            )
        )

    ctx.examples = list(args.examples)
    for example in args.examples:
        folder = work / example
        folder.mkdir()
        if DATA[example]:
            shutil.copytree(DOCS / "tutorials_data" / DATA[example], folder, dirs_exist_ok=True)
        for (name, group), (needs, measure) in GROUPS.items():
            if name != example:
                continue
            lacking = [f"{n}: {gone[n]}" for n in needs if n in gone]
            if lacking:
                ctx.skipped.add((example, group))
                rows.append(
                    Row(example, f"group {group}", None, None, None, "SKIP", "; ".join(lacking))
                )
                continue
            steps = [s for s in COMMANDS if s.example == example and s.group == group]
            if all([run_step(ctx, s) for s in steps]):
                try:
                    measure(ctx)
                except (RuntimeError, subprocess.CalledProcessError) as error:
                    rows.append(
                        Row(example, f"group {group}", None, None, None, "FAIL", str(error))
                    )
        print(f"{example} done", flush=True)

    expected = json.loads(args.expected.read_text()) if args.expected.exists() else {}
    if args.write_expected:
        out: dict = {}
        for (example, key), value in ctx.values.items():
            out.setdefault(example, {})[key] = {
                "expected": round(value, 4),
                "tol": TOLERANCE[ctx.kinds[(example, key)]],
            }
        args.write_expected.write_text(json.dumps(out, indent=1) + "\n")
        expected = out
    compare(ctx, expected)
    rows += ctx.rows
    print(table(rows))
    failed = [r for r in rows if r.status == "FAIL"]

    def count(status: str) -> int:
        return sum(r.status == status for r in rows)

    print(f"\n{count('PASS')} passed, {len(failed)} failed, {count('SKIP')} skipped")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
