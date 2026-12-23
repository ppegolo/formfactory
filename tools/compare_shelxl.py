"""Compare the engine's reading of SHELX inputs with SHELXL's, at zero cycles.

SHELX has no specification beyond the SHELXL program, so SHELXL is the reference. For each
``.ins`` and its ``.hkl``, SHELXL runs on a copy with ``L.S. 0`` (twice: ``LIST 4`` with ``MORE 3``,
then ``LIST 6``), and the engine reads the same files as ``formfactory refine kinematical
--ff iam`` does and stops before its first step (``formfactory.refine.engine.workflow.
start_engine``, on the CPU, in double precision, with ``--swat-bounds off`` so that ``SWAT``
starts at the input's values as in SHELXL). Then everything both state about the model as read
is compared, each to the digits SHELXL prints:

- ``F_c^2`` of every reflection of the ``LIST 4`` ``.fcf`` (spherical atoms with ``DISP``, twin
  components, ``SWAT``, ``.fab``; no extinction or scale, as SHELXL lists it) and ``F_c`` and its
  phase of the ``LIST 6`` ``.fcf`` (SHELXL removes ``f''`` there and merges Friedel opposites;
  the engine's ``F_c`` is recomputed without ``f''`` for it; not for a ``TWIN`` model);
- the merged reflection list: the indices, and ``F_o^2`` and sigma after one common factor
  (SHELXL lists them divided by its scale and by the extinction factor), which covers the
  systematic absences, ``OMIT``, ``SHEL`` and the Friedel merging of ``MERG``. The engine's own
  merge (``--merge engine``, the default) is compared; ``--merge shelxl`` takes SHELXL's list,
  which would make this a comparison of SHELXL with itself;
- ``R1``, ``R1`` of all data, the number of data and of those with ``Fo > 4 sig(Fo)``, ``wR2``,
  ``GooF`` and restrained ``GooF`` at zero cycles, with the ``WGHT`` of the input. SHELXL
  computes ``R1`` at the ``OSF`` it uses (the ``FVAR`` value, or its own estimate when that value
  is exactly 1, as the ``.res`` then shows); the engine's ``R1`` is its own at that ``OSF``. SHELXL
  forms ``wR2`` and ``GooF`` with weights at that ``OSF`` and residuals at the scale of its
  ``.fcf``, and the restraints of the restrained ``GooF`` multiplied by the mean weighted
  squared residual of the data; here they are formed in the same way from the engine's weights,
  ``F_c^2``, data and restraint residuals;
- the number of refined parameters (``Total number of l.s. parameters``) and of restraints;
- per restraint class (``DFIX``, ``DANG`` and anti-bumping ``DFIX`` pooled, as the engine holds
  them in one term; ``SADI``, ``FLAT``, ``RIGU``, ``SIMU``, ``DELU``, ``ISOR``, ``SUMP``) the
  number of the summary table, the rms deviation for ``DFIX``/``DANG``, ``SADI`` and ``FLAT``, and
  every restraint the ``MORE 3`` listing prints (atoms, component and error over esd), which also
  compares the pairs SHELXL derives from the connectivity, ``PART`` and the symmetry;
- per atom: the position after SHELXL's idealisation of riding atoms and rigid groups and the
  move onto special positions (its ``.res``), and the occupancy and ``U`` of its atom table, and
  the atoms it holds on special positions. Where SHELXL regenerates riding hydrogens that the
  input has elsewhere (a documented departure: the engine keeps them where they are), both read
  a copy of the input with the hydrogens where SHELXL put them.

Documented departures of the engine are reported as such, with the section of the documentation
that states them, and do not count as a difference. The verdict of an input is ``agrees``,
``engine refuses`` or ``SHELXL refuses`` (with the message), or ``DIFFERS`` (with the
quantities). One JSON record per input is written to ``OUT/records``, with a fingerprint of what
decides it: the instructions, their include files, the reflections, the ``.fab``, the files of the
formfactory package and the SHELXL executable. An input whose record has the fingerprint of the
present files is skipped, so that a run over a corpus can be restarted; one whose files changed
is compared again. A summary table goes to ``OUT/summary.txt`` and the standard output; the exit
status is 1 when an input differs, and with ``--strict`` also when one is refused.

Run from the repository, with ``FORMFACTORY_SHELXL`` or the settings file naming SHELXL:

    python tools/compare_shelxl.py OUT a.ins b.ins ... [--list FILE] [--workers 8] [--strict]

An input is an ``.ins`` with its ``.hkl`` beside it (same stem, else ``m.hkl``); ``--list``
names a file with one ``.ins`` path per line, optionally followed by its ``.hkl``. Each distinct
pair of resolved paths has its own record and work directory.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import re
import shutil
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from contextlib import contextmanager
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

if TYPE_CHECKING:
    from collections.abc import Callable, Iterator

    from formfactory.refine.engine.refinement.core import Engine
    from formfactory.refine.options import EngineSpec
    from formfactory.structure.scan import Card
    from formfactory.structure.source import Source
    from formfactory.structure.structure import Atom, Structure

#: F_c^2, F_o^2 and sigma of the ``.fcf`` have two decimals
FCF_ROUNDING = 0.005
#: relative difference of F_c^2 allowed beyond the rounding: SHELXL sums the structure factors in
#: single precision, so its F_c^2 scatter about the engine's by about 2e-5, with no trend with
#: resolution
FC2_RELATIVE = 1e-4
#: SHELXL's single-precision error of F_c relative to the largest F_c of the list
FC_NOISE = 1e-5
#: LIST 6 prints F_c with two decimals and its phase with one, in degrees
FC_ROUNDING, PHASE_ROUNDING = 0.005, 0.05
#: rms deviations and the error and esd of a listed restraint have four decimals
RESTRAINT_ROUNDING = 5e-5
#: relative error of the esd the listing prints beyond its four decimals: for RIGU 1 1 SHELXL
#: prints s g^n to 1e-6, for other s the printed value departs from it by up to 7e-4 in a pattern
#: set by s and the component alone, while its restrained GooF is the one of the exact esds
ESD_PRINTED = 1.5e-3
#: coordinates of the ``.res`` have six decimals, occupancies and U of the atom table five
RES_ROUNDING, TABLE_ROUNDING = 5e-7, 5e-6
#: absolute slack beyond the rounding of the listing: SHELXL computes in single precision
SINGLE = 2e-6
#: SHELXL places the atoms of a rotating riding group (AFIX 137, 147) up to about 2e-4 A off the
#: distance of the card (AFIX 137 1.036 writes 1.0361, 1.000 writes 1.0001), Å
RIDER_SLACK = 5e-4
#: relative closeness of F_o^2 to 2 sigma below which SHELXL's single precision decides whether a
#: reflection is observed
TIE = 1e-6
#: slack of R1 beyond the rounding of the listing, for the riding atoms
STAT_SLACK = 1e-4
#: relative slack of wR2 and GooF: the values SHELXL prints depart by up to about 1.5e-3 from those
#: that its own .fcf gives, also without riding atoms, equivalents or restraints
SUM_SLACK = 3e-3
#: absolute slack of wR2, for data that are SHELXL's own F_c^2 (some COD entries deposit them as
#: F_o^2): SHELXL prints 0.0000 where the engine's F_c^2 give 6e-5
WR2_FLOOR = 1e-4
#: the sections of the documentation that state the engine's departures from SHELXL
DOC_MERGE = 'docs/src/guides/engine.md, "Merging equivalent reflections"'
DOC_RIDERS = 'docs/src/guides/engine.md, "Objective and defaults"'
DOC_PARAMETERS = 'docs/src/guides/engine/input.md, "Refined parameters and riding atoms"'
DOC_RESIDUE_LINK = 'docs/src/guides/engine/input.md, "Supported instructions"'
DOC_SIGMA = "the docstring of formfactory.structure.reflections.merge_reflections"

#: cards that only write output; commented out in SHELXL's copy
OUTPUT_CARDS = (
    "ACTA",
    "FMAP",
    "PLAN",
    "WPDB",
    "CONF",
    "BOND",
    "HTAB",
    "RTAB",
    "MPLA",
    "LIST",
    "MORE",
)
#: the components of the engine's restraint terms, by kind and number of residuals
COMPONENTS = {
    "RIGU": {3: ["zz", "xz", "yz"], 2: ["xz", "yz"]},
    "SIMU": {6: ["U11", "U22", "U33", "U12", "U13", "U23"], 1: ["Uiso"]},
    "ISOR": {6: ["U11", "U22", "U33", "U12", "U13", "U23"]},
    "DELU": {1: ["zz"]},
    "DFIX": {1: ["d"]},
}
#: the classes of SHELXL's summary table that the engine's restraint kinds hold
SUMMARY = {
    "DFIX": ("ANTIBUMP", "DFIX", "DANG"),
    "SADI": ("SAME/SADI",),
    "FLAT": ("FLAT",),
    "RIGU": ("RIGU",),
    "SIMU": ("SIMU",),
    "DELU": ("DELU",),
    "ISOR": ("ISOR",),
    "SUMP": ("SUMP",),
}
LISTED = {
    "DFIX": "DFIX",
    "DANG": "DFIX",
    "BUMP": "DFIX",
    "RIGU": "RIGU",
    "SIMU": "SIMU",
    "DELU": "DELU",
    "ISOR": "ISOR",
}
VERDICTS = ("agrees", "engine refuses", "SHELXL refuses", "DIFFERS")


# SHELXL side ------------------------------------------------------------------------------------


def zero_cycle_text(text: str, list_code: int, more: bool) -> str:
    """``text`` for a SHELXL run that reads the model and reflections and refines nothing.

    ``L.S.``/``CGLS`` become ``L.S. 0`` (their further arguments kept), ``LIST list_code`` and,
    with ``more``, ``MORE 3`` go before ``FVAR``, and the cards that only write output are
    commented out.
    """
    from formfactory.structure.scan import rewrite

    inserted = False

    def edit(card: Card) -> list[str] | None:
        nonlocal inserted
        if not card.instruction:
            return None
        if card.key in ("L.S.", "CGLS"):
            return [" ".join(["L.S.", "0", *card.tokens[2:]])]
        if card.key in OUTPUT_CARDS:
            return ["REM " + card.raw[0], *("REM " + line for line in card.raw[1:])]
        if card.key == "FVAR" and not inserted:
            inserted = True
            return [f"LIST {list_code}", *(["MORE 3"] if more else []), *card.raw]
        return None

    return rewrite(text, edit)


def run_shelxl_copies(ins: Path, hkl: Path, work: Path, threads: int) -> dict[str, Path]:
    """Run SHELXL on the ``LIST 4``/``MORE 3`` and ``LIST 6`` zero-cycle copies in ``work``.

    The include files and a ``.fab`` of the same stem are copied beside them.

    Returns:
        ``{"lst", "fcf4", "res", "fcf6"}``, the files written (``fcf6`` absent when SHELXL
        wrote none).

    Raises:
        FormfactoryError: SHELXL stops on the first copy (the message has its error lines).
    """
    from formfactory.core.errors import FormfactoryError
    from formfactory.shelxl.program import run_shelxl, shelxl_errors
    from formfactory.structure.source import included_files

    work.mkdir(parents=True, exist_ok=True)
    text = ins.read_text(errors="replace")
    for name in included_files(ins):
        if (ins.parent / name).exists():
            shutil.copy(ins.parent / name, work / name)
    out = {}
    for stem, code, more in (("s4", 4, True), ("s6", 6, False)):
        (work / f"{stem}.ins").write_text(zero_cycle_text(text, code, more))
        shutil.copy(hkl, work / f"{stem}.hkl")
        if ins.with_suffix(".fab").exists():
            shutil.copy(ins.with_suffix(".fab"), work / f"{stem}.fab")
        try:
            run_shelxl(work / f"{stem}.ins", work / f"{stem}.log", threads=threads)
        except FormfactoryError:
            if stem == "s4":
                raise
        if stem == "s4":
            lst, fcf = work / "s4.lst", work / "s4.fcf"
            if not fcf.exists() or not lst.exists():
                listing = lst.read_text(errors="replace") if lst.exists() else ""
                errors = shelxl_errors(listing) or shelxl_errors(
                    (work / "s4.log").read_text(errors="replace")
                )
                raise FormfactoryError("SHELXL wrote no reflection list: " + "; ".join(errors))
            out.update(lst=lst, fcf4=fcf, res=work / "s4.res")
        elif (work / "s6.fcf").exists():
            out["fcf6"] = work / "s6.fcf"
    return out


def _number(pattern: str, text: str, cast: Callable[[str], Any] = float) -> Any:
    found = re.findall(pattern, text)
    return cast(found[-1]) if found else None


def bare_label(label: str) -> str:
    """An atom label of a listing in upper case, its part suffix (``^a``) in lower case."""
    name, _, part = label.partition("^")
    return name.upper() + (f"^{part.lower()}" if part else "")


def parse_listing(text: str) -> dict[str, Any]:
    """What a zero-cycle SHELXL listing (``MORE 3``) states about the model as read.

    Returns:
        The counts and statistics, ``summary`` (the restraint summary table by class:
        ``number``, ``rms_sigma``, ``rms_deviation``), ``restraints`` (the listed restraints:
        class, component, atoms, error, esd), ``special`` (labels held on special positions),
        ``atoms`` (label to ``(x, y, z, sof, U...)`` of the atom table) and ``errors``.
    """
    from formfactory.shelxl.program import shelxl_errors

    out: dict[str, Any] = {
        "n_read": _number(r"(\d+)\s+Reflections read, of which", text, int),
        "n_rejected": _number(r"Reflections read, of which\s+(\d+)\s+rejected", text, int),
        "n_unique": _number(r"(\d+)\s+Unique reflections, of which", text, int),
        "n_suppressed": _number(r"Unique reflections, of which\s+(\d+)\s+suppressed", text, int),
        "n_parameters": _number(r"Total number of l\.s\. parameters =\s*(\d+)", text, int),
        "n_restraints": _number(
            r"Restrained GooF =\s*[-\d.*]+\s+for\s+(\d+)\s+restraints", text, int
        ),
        "n_data": _number(
            r"R1 =\s*[\d.]+ for\s+\d+ Fo > 4sig\(Fo\)\s+and\s*[\d.]+\s+for all\s+"
            r"(\d+) data",
            text,
            int,
        ),
        "n_obs": _number(r"R1 =\s*[\d.]+ for\s+(\d+) Fo > 4sig\(Fo\)", text, int),
        "R_free": _number(r"R1\(Free\) =\s*([\d.]+)", text, float),
        "errors": shelxl_errors(text),
    }
    # each statistic with half a unit of its last printed digit
    for key, pattern in (
        ("R1", r"R1 =\s*([\d.]+) for\s+\d+ Fo > 4sig"),
        ("R1_all", r"Fo > 4sig\(Fo\)\s+and\s*([\d.]+)\s+for all"),
        ("wR2", r"wR2 =\s*([\d.]+), GooF"),
        ("GooF", r"wR2 =\s*[\d.]+, GooF = S =\s*([\d.]+)"),
        ("GooF_restrained", r"Restrained GooF =\s*([\d.]+) for all data"),
    ):
        printed = _number(pattern, text, str)
        out[key] = None if printed is None else float(printed)
        out[f"{key}_rounding"] = (
            None if printed is None else 0.5 * 10.0 ** -len(printed.partition(".")[2])
        )
    summary: dict[str, dict[str, float]] = {}
    block = re.search(r"Summary of restraints applied in cycle\s+1\s*\n(.*?)\n\s*GooF", text, re.S)
    if block:
        rows = [line for line in block.group(1).splitlines() if line.strip()]
        header = rows[0].split()
        values = {}
        for row in rows[1:]:
            name = row[:15].strip()
            values[name] = [float(v) for v in row[15:].split()]
        for k, cls in enumerate(header):
            summary[cls] = {
                "number": values.get("Number", [0] * len(header))[k],
                "rms_sigma": values.get("rms sigma", [0] * len(header))[k],
                "rms_deviation": values.get("rms deviation", [0] * len(header))[k],
            }
    out["summary"] = summary
    restraints = []
    block = re.search(
        r"Disagreeable restraints before cycle\s+1\s*\n(.*?)\n\s*Summary of "
        r"restraints applied",
        text,
        re.S,
    )
    for line in block.group(1).splitlines() if block else []:
        tokens = line.split()
        numbers = []
        while tokens and re.fullmatch(r"-?\d+\.\d+", tokens[0]):
            numbers.append(float(tokens.pop(0)))
        if len(numbers) < 2 or not tokens:
            continue
        cls = tokens.pop(0)
        component = (
            tokens.pop(0)
            if tokens
            and tokens[0]
            in ("zz", "xz", "yz", "U11", "U22", "U33", "U12", "U13", "U23", "Uiso", "d")
            else None
        )
        restraints.append(
            {
                "class": cls,
                "component": component,
                "atoms": tokens,
                "error": numbers[-2],
                "esd": numbers[-1],
                "observed": numbers[0] if len(numbers) == 4 else None,
                "target": numbers[1] if len(numbers) == 4 else None,
            }
        )
    out["restraints"] = restraints
    out["special"] = sorted(
        {bare_label(m) for m in re.findall(r"Special position constraints for\s+(\S+)", text)}
    )
    atoms = {}
    block = re.search(r"\n\s*ATOM\s+x\s+y\s+z\s+sof\s+U11.*?\n\n(.*?)\n\n", text, re.S)
    for line in block.group(1).splitlines() if block else []:
        tokens = line.split()
        try:
            atoms[bare_label(tokens[0])] = [float(t) for t in tokens[1:]]
        except (ValueError, IndexError):
            continue
    out["atoms"] = atoms
    return out


def read_fcf6(path: Path) -> np.ndarray:
    """``h k l F_o^2 sigma F_c phase`` of a SHELXL ``LIST 6`` ``.fcf`` (free format), ``(n, 7)``."""
    rows, started = [], False
    for line in path.read_text(errors="replace").splitlines():
        if line.strip() == "_refln_phase_calc":
            started = True
            continue
        tokens = line.split()
        if started and len(tokens) == 7:
            rows.append([float(t) for t in tokens])
    return np.array(rows, dtype=float).reshape(-1, 7)


def res_atoms(path: Path) -> dict[str, np.ndarray]:
    """Label (with ``_residue`` number) to fractional position of the atoms of a ``.res``."""
    from formfactory.structure.shelx import read_shelx

    return {atom_key(a): a.frac for a in read_shelx(path).atoms}


def regenerated(text: str) -> dict[str, float]:
    """Label to shift (Å) of the hydrogens SHELXL moved when it idealised them before cycle 1.

    The listing gives the label alone, without residue or part (``_plain_label``).
    """
    block = re.search(
        r"Idealized hydrogen atom generation before cycle\s+1\s*\n.*?\n\s*Name.*?\n"
        r"(.*?)\n\s*\n",
        text,
        re.S,
    )
    moved = {}
    for line in block.group(1).splitlines() if block else []:
        tokens = line.split()
        if len(tokens) >= 7 and re.fullmatch(r"\d+\.\d+", tokens[6]) and float(tokens[6]) > 0:
            moved[bare_label(tokens[0])] = float(tokens[6])
    return moved


def with_positions(text: str, positions: dict[str, np.ndarray]) -> str:
    """``text`` with new fractional coordinates of the atoms named in ``positions``.

    The names are those of ``atom_key``.
    """
    from formfactory.structure.scan import rewrite

    def edit(card: Card) -> list[str] | None:
        if not card.is_atom:
            return None
        key = _key(card.tokens[0], card.residue, card.part)
        if key not in positions:
            return None
        head = card.raw[0].split()
        head[2:5] = [f"{v:.6f}" for v in positions[key]]
        return [" ".join(head), *card.raw[1:]]

    return rewrite(text, edit)


def with_adps(text: str, adps: dict[str, np.ndarray]) -> str:
    """``text`` with new ``U11 U22 U33 U23 U13 U12`` of the anisotropic atoms named in ``adps``.

    The names are those of ``atom_key``.
    """
    from formfactory.structure.scan import rewrite

    def edit(card: Card) -> list[str] | None:
        if not card.is_atom or _key(card.tokens[0], card.residue, card.part) not in adps:
            return None
        u = adps[_key(card.tokens[0], card.residue, card.part)]
        return [
            " ".join([*card.tokens[:6], *(f"{v:.5f}" for v in u[:2])]) + " =",
            "    " + " ".join(f"{v:.5f}" for v in u[2:]),
        ]

    return rewrite(text, edit)


def _plain_label(key: str) -> str:
    """The label of an ``atom_key`` without its residue number and part."""
    return key.split("^")[0].split("_")[0]


def atom_key(atom: Atom) -> str:
    """The label SHELXL prints for an atom: ``LABEL`` or ``LABEL_number``, then its part.

    The part suffix is ``^a`` for ``PART 1``, ``^b`` for ``PART 2`` and so on.
    """
    return _key(atom.label, atom.residue, atom.part)


def _key(label: str, residue: str, part: int) -> str:
    name = f"{label}_{residue.split('_')[-1]}" if residue else label
    return name.upper() + (f"^{chr(96 + abs(part))}" if part else "")


# Engine side ------------------------------------------------------------------------------------


def engine_options(fab: Path | None) -> EngineSpec:
    """The run of the engine's zero-cycle read: IAM, CPU, double precision, input SWAT, no steps."""
    from formfactory.core.device import Precision
    from formfactory.refine.options import K, resolve

    return resolve(
        K,
        {
            "ff": "iam",
            "precision": Precision.DOUBLE,
            "maps": "off",
            "swat_bounds": "off",
            "fab": str(fab) if fab else None,
            "device": "cpu",
        },
    )


def without_f2(text: str) -> str:
    """``text`` with the ``f''`` of every ``DISP`` card set to zero."""
    return re.sub(r"^(DISP\s+\S+\s+\S+)\s+(\S+)", r"\1 0", text, flags=re.M | re.I)


def engine_quantities(engine: Engine) -> dict[str, Any]:
    """What the comparison reads from an engine at the start of its first round.

    Returns:
        The reflection table, ``|F_c|^2`` (``fc2``), the parameter count and refined free
        variables, the restraint instances, the SUMP count, and per atom the position,
        occupancy, CIF ``U``, whether it rides and whether it sits on a special position.
    """
    import torch

    from formfactory.structure.cell import adp_cartesian_to_cif

    p, structure = engine.parameters, engine.structure
    q: dict[str, Any] = {"table": engine.loss.reflection_table(), "fc2": engine.fc2()}
    q["n_parameters"] = int(p.n_parameters)
    q["n_fv"] = len(p.fv_index)
    q["fvar"] = list(structure.fvar)
    model = p.unpack()
    instances = []
    with torch.no_grad():
        for term in engine.loss.terms:
            r = term.residual(
                model.x[term.atoms], model.u[term.atoms], term.target, p.lattice_shift
            )
            instances.append(
                {
                    "kind": term.kind,
                    "atoms": term.atoms.cpu().numpy(),
                    "target": term.target.cpu().numpy(),
                    "sigma": term.sigma.cpu().numpy(),
                    "r": r.cpu().numpy(),
                }
            )
        occupancy = p.occupancies().cpu().numpy()
        q["restraint_penalty"] = float(engine.loss.restraint_penalty(model))
    q["restraints"] = instances
    q["n_sump"] = len(p.sump)
    frac, u_cart = p.refined()
    q["frac"], q["occupancy"] = frac, occupancy
    q["u_cif"] = adp_cartesian_to_cif(u_cart, structure.cell)
    q["labels"] = [atom_key(a) for a in structure.atoms]
    q["special"] = sorted(q["labels"][i] for i in p.special)
    q["negative_part"] = {q["labels"][i] for i, a in enumerate(structure.atoms) if a.negative_part}
    q["iso"] = [a.aniso is None for a in structure.atoms]
    q["rides"] = [a.afix_m != 0 or a.afix_n != 0 for a in structure.atoms]
    q["numbers"] = structure.numbers
    q["n_sym"] = len(structure.operations)
    q["cell"] = structure.cell
    return q


def engine_source(ins: Path, engine_dir: Path) -> Source:
    """The text the engine refines ``ins`` from, its includes next to ``ins``.

    That is the ``input.ins`` the engine writes in ``engine_dir`` with ``DISP`` cards added, if it
    wrote one, else ``ins``.
    """
    from formfactory.core.textfile import read_text
    from formfactory.structure.source import Source

    written = engine_dir / "input.ins"
    return Source(read_text(written if written.exists() else ins), str(ins))


def fc_without_f2(engine: Engine, source: Source) -> np.ndarray | None:
    """The engine's F_c with the ``f''`` of the ``DISP`` cards set to zero, as ``LIST 6`` gives it.

    ``source`` is the text of the engine's model (``engine_source``). ``None`` for a twinned
    model. The engine's table is replaced: call it last.
    """
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.structure.shelx import parse_shelx

    if engine.parameters.has_twin:
        return None
    plain = parse_shelx(without_f2(source.text), source.path)
    engine.kernel.set_form_factors(iam_form_factors(plain))
    return engine.fc()


# Comparison -------------------------------------------------------------------------------------


class Findings:
    """The outcome of every quantity compared for one input."""

    def __init__(self) -> None:
        self.items: list[dict[str, Any]] = []

    def add(self, quantity: str, status: str, **values: Any) -> None:
        """Record a quantity: ``agrees``, ``documented`` or ``differs``, with its values."""
        self.items.append({"quantity": quantity, "status": status, **_plain(values)})

    def check(
        self, quantity: str, shelxl: float, engine: float, tolerance: float, **values: Any
    ) -> bool:
        """Record a scalar that agrees when within ``tolerance``; returns whether it does."""
        ok = shelxl is not None and engine is not None and abs(shelxl - engine) <= tolerance
        self.add(
            quantity,
            "agrees" if ok else "differs",
            shelxl=shelxl,
            engine=engine,
            tolerance=tolerance,
            **values,
        )
        return ok

    @property
    def differs(self) -> list[dict[str, Any]]:
        """The quantities that differ."""
        return [item for item in self.items if item["status"] == "differs"]


def _plain(value: Any) -> Any:
    """``value`` with numpy scalars and arrays made JSON-serialisable."""
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, np.ndarray):
        return _plain(value.tolist())
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return str(value)
    return value


def _hkl_index(hkl: np.ndarray) -> dict[tuple[int, int, int], int]:
    return {tuple(h): i for i, h in enumerate(np.asarray(hkl, dtype=int).tolist())}


def compare_reflections(
    found: Findings,
    q: dict,
    fcf4: np.ndarray,
    raw_counts: np.ndarray,
    zero_sigma: np.ndarray,
    shift: float,
) -> dict[str, Any]:
    """The merged list and F_c^2 of ``LIST 4``.

    Returns:
        ``factor`` (SHELXL's listed F_o^2 over the engine's, extinction removed) and, for the
        reflections whose F_o^2 or sigma departs from SHELXL's as documented, ``rows`` (in the
        engine's list) and SHELXL's ``fo2`` and ``sigma`` in the units of the engine's data.
    """
    table = q["table"]
    ours = _hkl_index(table["hkl"])
    theirs = _hkl_index(fcf4[:, :3])
    only_shelxl = sorted(set(theirs) - set(ours))
    only_engine = sorted(set(ours) - set(theirs))
    found.check("number of data", len(theirs), len(ours), 0)
    if only_shelxl or only_engine:
        found.add(
            "merged indices",
            "differs",
            only_shelxl=only_shelxl[:20],
            only_engine=only_engine[:20],
            n_only_shelxl=len(only_shelxl),
            n_only_engine=len(only_engine),
        )
    else:
        found.add("merged indices", "agrees", n=len(ours))
    common = [h for h in theirs if h in ours]
    if not common:
        return {"factor": None, "rows": np.zeros(0, dtype=int)}
    i = np.array([ours[h] for h in common])
    j = np.array([theirs[h] for h in common])
    fc2_s, fo2_s, sig_s = fcf4[j, 3], fcf4[j, 4], fcf4[j, 5]
    # SHELXL lists a negative F_c^2 (a twin fraction below zero) as zero
    fc2_e = np.clip(q["fc2"][i], 0, None)
    # the riders' share (``rider_shift``) and SHELXL's single precision, which also reaches the
    # weak reflections
    df = shift * 2 * np.pi / q["table"]["d"][i] + FC_NOISE * math.sqrt(float(fc2_s.max()))
    tol = (
        FCF_ROUNDING
        + FC2_RELATIVE * np.abs(fc2_s)
        + 2 * np.sqrt(np.abs(fc2_s) + FCF_ROUNDING) * df
        + df**2
    )
    bad = np.abs(fc2_e - fc2_s) > tol
    _per_reflection(found, "F_c^2 (LIST 4)", bad, np.array(common), fc2_s, fc2_e, tol)
    # SHELXL lists F_o^2 and sigma divided by its scale and the extinction factor
    fo2_e = table["fo2"][i] / table["extinction"][i]
    sig_e = table["sigma"][i] / table["extinction"][i]
    # the factor from the observed reflections measured once, which no merging rule or clamp
    # changes
    once = (raw_counts[i] == 1) & (fo2_e > 2 * sig_e)
    once = once if once.sum() >= 10 else fo2_e > 2 * sig_e
    factor = float((fo2_s * fo2_e)[once].sum() / max((fo2_e * fo2_e)[once].sum(), 1e-300))
    # extinction divides F_o^2 and sigma by a factor whose logarithm moves by at most half of that
    # of F_c^2
    relative = 1e-5 + (table["extinction"][i] < 1) * (tol - FCF_ROUNDING) / (
        2 * np.maximum(fc2_s, FCF_ROUNDING)
    )
    tol_o = FCF_ROUNDING + relative * np.abs(fo2_s)
    bad_fo = np.abs(factor * fo2_e - fo2_s) > tol_o
    bad_sig = np.abs(factor * sig_e - sig_s) > FCF_ROUNDING + relative * np.abs(sig_s)
    several = raw_counts[i] >= 3
    # documented: no clamp of a merged F_o^2 below -sigma (SHELXL's sigma, which differs for
    # three or more equivalents), the sigma of three or more equivalents, no observation with a
    # sigma of zero or less
    clamped = (
        bad_fo
        & np.isclose(fo2_s, -sig_s, atol=2 * FCF_ROUNDING)
        & ((factor * fo2_e < -sig_s + tol_o) | several & (fo2_e < 0))
    )
    documented_sig = bad_sig & several & (~bad_fo | clamped)
    unweighed = (bad_fo | bad_sig) & zero_sigma[i]
    explained = clamped | documented_sig | unweighed
    for name, mask, s_val, e_val, why in (
        ("F_o^2 of the merged list", bad_fo & ~explained, fo2_s, factor * fo2_e, None),
        ("F_o^2 below -sigma (no clamp)", clamped, fo2_s, factor * fo2_e, DOC_MERGE),
        ("sigma of the merged list", bad_sig & ~explained, sig_s, factor * sig_e, None),
        ("sigma of three or more equivalents", documented_sig, sig_s, factor * sig_e, DOC_MERGE),
        ("observation with sigma <= 0 left out", unweighed, fo2_s, factor * fo2_e, DOC_SIGMA),
    ):
        if why is None:
            _per_reflection(found, name, mask, np.array(common), s_val, e_val, tol_o, ~explained)
        elif mask.any():
            found.add(
                name,
                "documented",
                doc=why,
                n=int(mask.sum()),
                first=_rows(mask, np.array(common), s_val, e_val),
            )
    patch = explained
    eps = table["extinction"][i]
    return {
        "factor": factor,
        "rows": i[patch],
        "fo2": fo2_s[patch] / factor * eps[patch],
        "sigma": sig_s[patch] / factor * eps[patch],
    }


def _rows(
    mask: np.ndarray, hkl: np.ndarray, s_val: np.ndarray, e_val: np.ndarray, n: int = 5
) -> list[dict[str, Any]]:
    order = np.argsort(-np.abs(s_val - e_val) * mask)[: min(n, int(mask.sum()))]
    return [{"hkl": hkl[k], "shelxl": s_val[k], "engine": e_val[k]} for k in order]


def _per_reflection(
    found: Findings,
    quantity: str,
    bad: np.ndarray,
    hkl: np.ndarray,
    s_val: np.ndarray,
    e_val: np.ndarray,
    tol: np.ndarray | float,
    among: np.ndarray | None = None,
) -> None:
    among = np.ones(len(bad), dtype=bool) if among is None else among
    difference = np.abs(s_val - e_val)[among]
    largest = float(difference.max()) if len(difference) else 0.0
    if bad.any():
        found.add(
            quantity,
            "differs",
            n=int(bad.sum()),
            of=int(among.sum()),
            first=_rows(bad, hkl, s_val, e_val),
            max_difference=largest,
        )
    else:
        found.add(
            quantity,
            "agrees",
            n=int(among.sum()),
            max_difference=largest,
            tolerance=float(np.max(tol)) if np.ndim(tol) else tol,
        )


def compare_list6(
    found: Findings, q: dict, fc: np.ndarray | None, fcf6: np.ndarray, shift: float
) -> None:
    """F_c and its phase of ``LIST 6`` against the engine's F_c without ``f''`` (``fc``).

    For a centrosymmetric ``LATT`` (positive) SHELXL lists the real part of F_c alone, which leaves
    out the imaginary part of a ``.fab`` term (the atoms have none there).
    """
    if fc is None or not len(fcf6):
        return
    if q["centrosymmetric"]:
        fc = fc.real + 0j
    ours = _hkl_index(q["table"]["hkl"])
    amp_s, amp_e, phase_s, phase_e, hkl, rows = [], [], [], [], [], []
    for row in fcf6:
        h = tuple(int(v) for v in row[:3])
        if h in ours:
            f = fc[ours[h]]
        elif (m := (-row[0], -row[1], -row[2])) and tuple(int(v) for v in m) in ours:
            f = np.conj(fc[ours[tuple(int(v) for v in m)]])
        else:
            continue
        hkl.append(h)
        rows.append(ours[h] if h in ours else ours[tuple(int(v) for v in m)])
        amp_s.append(row[5])
        phase_s.append(row[6])
        amp_e.append(abs(f))
        phase_e.append(math.degrees(np.angle(f)) % 360)
    if not hkl:
        found.add("F_c (LIST 6)", "differs", detail="no LIST 6 index among the engine's")
        return
    amp_s, amp_e = np.array(amp_s), np.array(amp_e)
    df = shift * 2 * np.pi / q["table"]["d"][np.array(rows)] + FC_NOISE * float(amp_s.max())
    tol = FC_ROUNDING + FC2_RELATIVE * amp_s + df
    _per_reflection(
        found, "F_c (LIST 6)", np.abs(amp_s - amp_e) > tol, np.array(hkl), amp_s, amp_e, tol
    )
    phase_s = np.array(phase_s)
    phase_e = phase_s + (np.array(phase_e) - phase_s + 180) % 360 - 180
    dphi = np.abs(phase_e - phase_s)
    # no phase where the amplitude is within its tolerance of zero
    tol_phi = np.where(
        amp_s > tol,
        PHASE_ROUNDING + np.degrees(np.arcsin(np.minimum(tol / np.maximum(amp_s, 1e-300), 1))),
        180.0,
    )
    _per_reflection(
        found, "phase of F_c (LIST 6)", dphi > tol_phi, np.array(hkl), phase_s, phase_e, tol_phi
    )


def zero_cycle_statistics(engine: Engine, osf: float, patch: dict[str, Any]) -> dict[str, Any]:
    """The engine's agreement at zero cycles, formed as SHELXL forms it.

    R1 and R1(all) are the engine's at SHELXL's ``osf``. For wR2 and GooF, SHELXL takes the
    weights on the absolute scale of its ``osf`` (``F_o^2 / osf^2``) and the residuals
    ``F_o^2 / kw - F_c^2`` at the scale ``kw`` of its ``.fcf`` (``1 / patch["factor"]``, the
    weighted least-squares scale for those weights on a model close to the data). The
    reflections of ``patch`` (``compare_reflections``) first take SHELXL's ``F_o^2`` and sigma,
    so that a documented difference of the merge does not show here.

    Returns:
        ``R1``, ``R1_all``, ``n_obs`` and ``n`` (data), ``wR2``, ``kw`` (the engine's weighted
        least-squares scale) and ``wd2``, ``sum w (F_o^2 / kw - F_c^2)^2`` on SHELXL's absolute
        scale.
    """
    import torch

    p, loss, kernel = engine.parameters, engine.loss, engine.kernel
    if len(patch["rows"]):
        rows = torch.as_tensor(patch["rows"], device=kernel.fo2.device)
        kernel.fo2[rows] = torch.as_tensor(
            patch["fo2"], dtype=kernel.fo2.dtype, device=kernel.fo2.device
        )
        kernel.sig[rows] = torch.as_tensor(
            patch["sigma"], dtype=kernel.sig.dtype, device=kernel.sig.device
        )
    k = osf * osf
    p.set_log_scale(math.log(k))
    loss.refresh_weights(damp=False)
    fit = loss.fit()
    with torch.no_grad():
        f2 = (kernel.kfc2_all() / k).cpu().numpy()  # F_c^2 with extinction, no scale
        w = loss.weights.cpu().numpy() * k * k  # on the absolute scale of the osf
        fo2, sig = kernel.fo2.cpu().numpy(), kernel.sig.cpu().numpy()
    work = np.ones(len(fo2), bool) if loss.free_refl is None else ~loss.free_refl
    kw = float((w * fo2 * f2).sum() / (w * f2 * f2).sum())
    scale = 1 / patch["factor"] if patch["factor"] else kw
    # F_o^2 = 2 sigma to the digits of the file: observed or not by the last bit of SHELXL's
    # single precision
    ties = work & (np.abs(fo2 - 2 * sig) <= TIE * np.abs(fo2))
    if len(patch["rows"]) and patch["factor"]:
        # the reflections that took SHELXL's values carry the two decimals of its .fcf
        rows = patch["rows"]
        ties[rows] |= work[rows] & (
            np.abs(fo2[rows] - 2 * sig[rows]) <= 3 * FCF_ROUNDING / patch["factor"]
        )
    observed = (fo2 > 2 * sig) & work
    fo = np.sqrt(np.clip(fo2, 0, None))
    r1_ties = float(
        np.abs(fo - np.sqrt(k * np.clip(f2, 0, None)))[ties].sum() / max(fo[observed].sum(), 1e-300)
    )
    wd2 = float((w * (fo2 / scale - f2) ** 2).sum())
    return {
        "R1": fit.R1,
        "R1_all": fit.R1_all,
        "n": fit.n_refl,
        "n_obs": int(observed.sum()),
        "n_ties": int(ties.sum()),
        "r1_ties": r1_ties,
        "kw": kw,
        "wd2": wd2,
        "R1_free": fit.R1_free,
        "wR2": math.sqrt(wd2 / float((w * (fo2 / scale) ** 2).sum())),
    }


def restraint_counts(q: dict) -> dict[str, dict[str, float]]:
    """Per engine kind, the number of restraints as SHELXL counts them and their squared sums.

    Inactive anti-bumping restraints are left out.
    """
    counts: dict[str, dict[str, float]] = {}
    for term in q["restraints"]:
        r = term["r"]
        active = np.ones(len(r), dtype=bool)
        if term["kind"] == "DFIX":
            active = (term["target"] >= 0) | (np.abs(r[:, 0]) > 0)
        entry = counts.setdefault(term["kind"], {"number": 0, "sum_r2": 0.0, "sum_w2": 0.0})
        # SHELXL counts a SADI of n distances as its n (n - 1) / 2 differences, whose squares
        # sum to those of the engine's n residuals
        width = r.shape[1] * (r.shape[1] - 1) // 2 if term["kind"] == "SADI" else r.shape[1]
        entry["number"] += int(active.sum() * width)
        entry["sum_r2"] += float((r[active] ** 2).sum())
        entry["sum_w2"] += float(((r / term["sigma"][:, None]) ** 2).sum())
    counts.setdefault("SUMP", {"number": q["n_sump"], "sum_r2": 0.0, "sum_w2": 0.0})
    return counts


def compare_restraints(found: Findings, q: dict, listing: dict) -> None:
    """Per class the summary numbers, and every restraint the ``MORE 3`` listing prints."""
    summary = listing["summary"]
    counts = restraint_counts(q)
    for kind, classes in SUMMARY.items():
        number_s = sum(summary.get(c, {}).get("number", 0) for c in classes)
        entry = counts.get(kind, {"number": 0, "sum_r2": 0.0})
        if not number_s and not entry["number"]:
            continue
        found.check(f"{kind} restraints: number", number_s, entry["number"], 0)
        if kind in ("DFIX", "SADI", "FLAT") and number_s and entry["number"] == number_s:
            sq = sum(
                summary[c]["number"] * summary[c]["rms_deviation"] ** 2
                for c in classes
                if c in summary
            )
            rms_s = math.sqrt(sq / number_s)
            bound = (
                sum(
                    summary[c]["number"] * 2 * summary[c]["rms_deviation"]
                    for c in classes
                    if c in summary
                )
                * RESTRAINT_ROUNDING
                / number_s
            )
            found.check(
                f"{kind} restraints: rms deviation",
                rms_s,
                math.sqrt(entry["sum_r2"] / entry["number"]),
                bound / max(rms_s, 1e-12) / 2 + RESTRAINT_ROUNDING + SINGLE,
            )
    listed: dict[tuple, list[float]] = {}
    for item in listing["restraints"]:
        kind = LISTED.get(item["class"])
        if kind is None:
            continue
        component = item["component"] or ("zz" if kind == "DELU" else "d")
        atoms = frozenset(bare_label(a) for a in item["atoms"])
        listed.setdefault((kind, component, atoms), []).append((abs(item["error"]), item["esd"]))
    complete = {
        kind: sum(len(v) for k, v in listed.items() if k[0] == kind)
        == counts.get(kind, {}).get("number", -1)
        for kind in set(LISTED.values())
    }
    labels = q["labels"]
    ours: dict[tuple, list[float]] = {}
    for term in q["restraints"]:
        if term["kind"] not in COMPONENTS:
            continue
        weighted = term["r"] / term["sigma"][:, None]
        for atoms, row, target in zip(term["atoms"], weighted, term["target"], strict=True):
            if term["kind"] == "DFIX" and target < 0 and row[0] == 0:
                continue
            names = COMPONENTS[term["kind"]][len(row)]
            for name, value in zip(names, row, strict=True):
                key = (term["kind"], name, frozenset(labels[a] for a in atoms))
                ours.setdefault(key, []).append(abs(float(value)))
    for kind in sorted(set(LISTED.values())):
        mine = {k: v for k, v in ours.items() if k[0] == kind}
        theirs = {k: v for k, v in listed.items() if k[0] == kind}
        if not mine and not theirs:
            continue
        if not complete[kind]:
            found.add(
                f"{kind} restraints: listed",
                "agrees",
                detail="the listing does not print every restraint; summary only",
                listed=sum(len(v) for v in theirs.values()),
            )
            continue
        missing = sorted(_restraint_name(k) for k in theirs.keys() - mine.keys())
        extra = sorted(_restraint_name(k) for k in mine.keys() - theirs.keys())
        bad = []
        for key in theirs.keys() & mine.keys():
            s_rows = sorted(theirs[key])
            e_rows = sorted(mine[key])
            if len(s_rows) != len(e_rows):
                bad.append({"restraint": _restraint_name(key), "shelxl": s_rows, "engine": e_rows})
                continue
            for (err, esd), w in zip(s_rows, e_rows, strict=True):
                tol = RESTRAINT_ROUNDING * (1 + err / max(esd, 1e-4)) + ESD_PRINTED * err + SINGLE
                if abs(w * esd - err) > tol:
                    bad.append(
                        {
                            "restraint": _restraint_name(key),
                            "shelxl_error": err,
                            "esd": esd,
                            "engine_error": w * esd,
                            "tolerance": tol,
                        }
                    )
        if missing or extra or bad:
            found.add(
                f"{kind} restraints: each",
                "differs",
                only_shelxl=missing[:10],
                only_engine=extra[:10],
                n_only_shelxl=len(missing),
                n_only_engine=len(extra),
                values=bad[:10],
                n_values=len(bad),
            )
        else:
            found.add(f"{kind} restraints: each", "agrees", n=len(theirs))


def _restraint_name(key: tuple) -> str:
    return f"{key[0]} {key[1]} {' '.join(sorted(key[2]))}"


def rider_shift(q: dict, res: dict[str, np.ndarray]) -> float:
    """``sum n_sym Z occupancy delta`` over the riding atoms.

    ``delta`` is the distance (Å) between the engine's position and SHELXL's; a bound on the
    change of ``|F_c|`` they make is this sum times the length of the scattering vector,
    ``2 pi / d``.
    """
    cell, total = np.asarray(q["cell"]), 0.0
    for i, label in enumerate(q["labels"]):
        if q["rides"][i] and label in res:
            d = res[label] - q["frac"][i]
            delta = float(np.linalg.norm((d - np.round(d)) @ cell))
            total += q["n_sym"] * q["numbers"][i] * abs(float(q["occupancy"][i])) * delta
    return total


def compare_atoms(
    found: Findings, q: dict, listing: dict, res: dict[str, np.ndarray], regenerated: set[str]
) -> None:
    """Positions (``.res``), occupancies and U (atom table) and the special positions.

    The positions of the riders in ``regenerated``, which SHELXL moves on every read, are a
    documented departure.
    """
    labels, cell = q["labels"], q["cell"]
    shelxl_special = set(listing["special"])
    engine_special = set(q["special"])
    if shelxl_special == engine_special:
        found.add("atoms on special positions", "agrees", n=len(engine_special))
    elif shelxl_special < engine_special <= shelxl_special | q["negative_part"]:
        found.add(
            "atoms on special positions",
            "documented",
            doc=DOC_PARAMETERS,
            only_engine=sorted(engine_special - shelxl_special),
        )
    else:
        found.add(
            "atoms on special positions",
            "differs",
            only_shelxl=sorted(shelxl_special - engine_special),
            only_engine=sorted(engine_special - shelxl_special),
        )
    tol_pos = RES_ROUNDING * float(np.sum(cell.lengths)) + SINGLE
    bad_pos, bad_occ, bad_u, missing = [], [], [], []
    largest = {True: 0.0, False: 0.0}
    for i, label in enumerate(labels):
        if label in res:
            d = res[label] - q["frac"][i]
            dist = float(np.linalg.norm((d - np.round(d)) @ np.asarray(cell)))
            if _plain_label(label) in regenerated:
                continue
            largest[q["rides"][i]] = max(largest[q["rides"][i]], dist)
            if dist > (RIDER_SLACK if q["rides"][i] else tol_pos):
                bad_pos.append(
                    {"atom": label, "shelxl": res[label], "engine": q["frac"][i], "distance": dist}
                )
        else:
            missing.append(label)
        row = listing["atoms"].get(label)
        if row is None:
            continue
        sof = row[3]
        if abs(sof - q["occupancy"][i]) > TABLE_ROUNDING + SINGLE:
            bad_occ.append({"atom": label, "shelxl": sof, "engine": float(q["occupancy"][i])})
        u = q["u_cif"][i]
        if q["iso"][i]:
            mine = [float(np.trace(u) / 3)]
        else:
            mine = [u[0, 0], u[1, 1], u[2, 2], u[1, 2], u[0, 2], u[0, 1]]
        theirs = row[4 : 4 + len(mine)]
        if len(theirs) == len(mine) and max(
            abs(a - b) for a, b in zip(theirs, mine, strict=True)
        ) > (TABLE_ROUNDING + SINGLE):
            bad_u.append({"atom": label, "shelxl": theirs, "engine": mine})
    found.add(
        "largest distance of a riding atom",
        "agrees" if largest[True] <= RIDER_SLACK else "differs",
        engine=largest[True],
        tolerance=RIDER_SLACK,
    )
    for name, bad, n in (
        ("atom positions after idealisation", bad_pos, len(res)),
        ("occupancies", bad_occ, len(listing["atoms"])),
        ("displacement parameters", bad_u, len(listing["atoms"])),
    ):
        if bad:
            found.add(name, "differs", n=len(bad), of=n, first=bad[:10])
        else:
            found.add(name, "agrees", n=n)
    if missing:
        found.add("atoms of the .res", "differs", only_engine=missing[:20])


def idealised_copy(ins: Path, hkl: Path, res: Path, labels: set[str], work: Path) -> Path:
    """A copy of ``ins`` in ``work`` with the atoms ``labels`` at their positions in ``res``.

    The reflections, include files and ``.fab`` are copied beside it.
    """
    positions = {k: v for k, v in res_atoms(res).items() if _plain_label(k) in labels}
    return copy_input(ins, hkl, work, with_positions(ins.read_text(errors="replace"), positions))


def copy_input(ins: Path, hkl: Path, work: Path, text: str) -> Path:
    """``text`` written as a copy of ``ins`` in ``work``, with the files ``ins`` reads beside it.

    The reflections, include files and ``.fab`` are copied.
    """
    from formfactory.structure.source import included_files

    work.mkdir(parents=True, exist_ok=True)
    copy = work / ins.name
    copy.write_text(text)
    shutil.copy(hkl, copy.with_suffix(".hkl"))
    for name in included_files(ins):
        if (ins.parent / name).exists():
            shutil.copy(ins.parent / name, work / name)
    if ins.with_suffix(".fab").exists():
        shutil.copy(ins.with_suffix(".fab"), copy.with_suffix(".fab"))
    return copy


def wrap_card(line: str, width: int = 76) -> list[str]:
    """An instruction split over SHELX continuation lines (a trailing ``=``) within 80 columns."""
    out, cur = [], ""
    for token in line.split():
        if cur and len(cur) + len(token) + 1 > width:
            out.append(cur + " =")
            cur = "  " + token
        else:
            cur = f"{cur} {token}" if cur else token
    out.append(cur)
    return out


def explicit_links(text: str, structure: Structure) -> tuple[str, list[str]]:
    """``text`` with explicit residue labels on the cards that link to a residue below 10.

    These are the restraint cards whose ``_+``/``_-`` names reach a residue numbered below 10;
    their names become explicit residue labels (``DFIX C_9 N_10``). SHELXL 2025/1 makes no
    restraint for such a reference and the engine makes it (``DOC_RESIDUE_LINK``); both make the
    restraints of the explicit cards. A ``DFIX``, ``DANG`` or ``SADI`` card becomes one card with
    the pairs whose atoms exist, a ``FLAT`` card one card per residue whose atoms all exist.

    Returns:
        The text and the cards rewritten, as written in it.
    """
    from formfactory.refine.engine.refinement.restraint_cards import (
        _qualify,
        _residue_names,
        _restraint_index,
        _scopes,
    )
    from formfactory.structure.cards import is_float
    from formfactory.structure.scan import rewrite

    atoms = list(structure.atoms)
    index, residues = _restraint_index(atoms), _residue_names(atoms)
    rewritten: list[str] = []

    def edit(card: Card) -> list[str] | None:
        if card.key not in ("DFIX", "DANG", "SADI", "FLAT") or not card.scope:
            return None
        values = [t for t in card.tokens[1:] if is_float(t)]
        names = [t for t in card.tokens[1:] if not is_float(t)]
        groups = [
            [_qualify(n, scope) for n in names] for scope in _scopes(card.scope, atoms, residues)
        ]
        low = [
            label
            for labels in groups
            for name, label in zip(names, labels, strict=True)
            if name.partition("_")[2] in ("+", "-")
            and label in index
            and int(label.rpartition("_")[2]) < 10
        ]
        if not low:
            return None
        rewritten.append(" ".join(card.tokens))
        if card.key == "FLAT":
            return [
                line
                for labels in groups
                if all(label in index for label in labels)
                for line in wrap_card(" ".join(["FLAT", *values, *labels]))
            ]
        pairs = [
            label
            for labels in groups
            for a, b in zip(labels[0::2], labels[1::2], strict=False)
            if a in index and b in index
            for label in (a, b)
        ]
        return wrap_card(" ".join([card.key, *values, *pairs]))

    return rewrite(text, edit), rewritten


def compare_global(found: Findings, engine: Engine, res: Path) -> None:
    """``EXTI``, ``SWAT`` and ``BASF`` as the engine reads them against SHELXL's ``.res``."""
    from formfactory.refine.engine.refinement.instructions import last_card
    from formfactory.structure.scan import instruction_cards
    from formfactory.structure.source import read_source

    written = read_source(res)
    for key, ours in (
        ("EXTI", None if engine.exti is None else [engine.exti]),
        ("SWAT", list(engine.swat) if engine.swat is not None else None),
        ("BASF", engine.basf),
    ):
        card = last_card(instruction_cards(written.resolved), key)
        theirs = [float(t) for t in card.tokens[1:]] if card is not None else None
        if ours is None and theirs is None:
            continue
        ok = (
            ours is not None
            and theirs is not None
            and len(theirs) >= len(ours)
            and all(
                abs(a - b) <= 5e-6 * max(1.0, abs(b)) for a, b in zip(ours, theirs, strict=False)
            )
        )
        found.add(f"{key} as read", "agrees" if ok else "differs", shelxl=theirs, engine=ours)


def held_on_site(q: dict, listing: dict) -> dict[str, np.ndarray]:
    """The negative-PART atoms the engine alone holds on a special position whose ``U`` it changes.

    Returns:
        Label to the engine's ``U11 U22 U33 U23 U13 U12``.
    """
    held = (set(q["special"]) - set(listing["special"])) & q["negative_part"]
    out = {}
    for i, label in enumerate(q["labels"]):
        row = listing["atoms"].get(label)
        if label in held and not q["iso"][i] and row is not None:
            u = q["u_cif"][i]
            mine = np.array([u[0, 0], u[1, 1], u[2, 2], u[1, 2], u[0, 2], u[0, 1]])
            if np.abs(mine - row[4:10]).max() > TABLE_ROUNDING + SINGLE:
                out[label] = mine
    return out


@contextmanager
def torch_threads(threads: int) -> Iterator[None]:
    """Run torch on ``threads`` threads, and put back its thread count and deterministic mode."""
    import torch

    saved = torch.get_num_threads(), torch.are_deterministic_algorithms_enabled()
    torch.set_num_threads(threads)
    try:
        yield
    finally:
        torch.set_num_threads(saved[0])
        torch.use_deterministic_algorithms(saved[1])


def compare_one(
    ins: Path, hkl: Path, work: Path, threads: int = 1, hold: bool = True
) -> dict[str, Any]:
    """The comparison of one input, with torch on ``threads`` threads (``torch_threads``).

    With ``hold``, an input whose negative-PART atoms the engine holds on a special position
    with another ``U`` (``held_on_site``) is compared on a copy with the engine's ``U``.

    Returns:
        The record: ``verdict``, ``message`` (a refusal), ``findings`` and timings.
    """
    with torch_threads(threads):
        return _compare_one(ins, hkl, work, threads, hold)


def _compare_one(ins: Path, hkl: Path, work: Path, threads: int, hold: bool) -> dict[str, Any]:
    from formfactory.core.errors import FormfactoryError
    from formfactory.refine.engine.workflow import start_engine
    from formfactory.structure.shelx import read_hkl, read_shelx

    record: dict[str, Any] = {"ins": str(ins), "hkl": str(hkl), "findings": []}
    started = time.perf_counter()
    try:
        text, links = explicit_links(ins.read_text(errors="replace"), read_shelx(ins))
    except FormfactoryError:
        links = []
    if links:
        # the engine makes a restraint SHELXL leaves out (DOC_RESIDUE_LINK): both read a copy
        # with explicit residue labels
        ins = copy_input(ins, hkl, work / "explicit", text)
        hkl = ins.with_suffix(".hkl")
        record["explicit_links"] = links
    shelxl_dir, engine_dir = work / "shelxl", work / "engine"
    try:
        files = run_shelxl_copies(ins, hkl, shelxl_dir, threads)
    except FormfactoryError as err:
        record.update(verdict="SHELXL refuses", message=str(err))
        return record
    text = files["lst"].read_text(errors="replace")
    moved = {k: v for k, v in regenerated(text).items() if v > RIDER_SLACK}
    if moved:
        # the engine keeps the riders where the input has them (DOC_RIDERS): both read the
        # input again with SHELXL's idealised riders in place
        ins = idealised_copy(ins, hkl, files["res"], set(moved), work / "idealised")
        hkl = ins.with_suffix(".hkl")
        record["regenerated"] = moved
        files = run_shelxl_copies(ins, hkl, work / "shelxl_idealised", threads)
        text = files["lst"].read_text(errors="replace")
    # riders SHELXL moves again on the copy (a group whose idealisation depends on its own input,
    # such as a water's hydrogens) stay a documented departure
    again = {k for k, v in regenerated(text).items() if v > RIDER_SLACK}
    record["seconds_shelxl"] = time.perf_counter() - started
    listing = parse_listing(text)
    record["shelxl_errors"] = listing["errors"]
    fab = ins.with_suffix(".fab") if ins.with_suffix(".fab").exists() else None
    started = time.perf_counter()
    try:
        engine = start_engine(ins, hkl, engine_dir, engine_options(fab))
    except FormfactoryError as err:
        record.update(verdict="engine refuses", message=f"{type(err).__name__}: {err}")
        return record
    except Exception as err:  # noqa: BLE001
        record.update(
            verdict="DIFFERS",
            message=f"engine error {type(err).__name__}: {err}",
            traceback=traceback.format_exc(),
        )
        record["findings"] = [
            {"quantity": "engine reads the input", "status": "differs", "detail": record["message"]}
        ]
        return record
    found = Findings()
    if links:
        found.add(
            "_+/_- references to residues below 10 written out",
            "documented",
            doc=DOC_RESIDUE_LINK,
            cards=links,
        )
    if moved or again:
        found.add(
            "riding atoms regenerated by SHELXL",
            "documented",
            doc=DOC_RIDERS,
            n=len(moved),
            largest_shift=max(moved.values(), default=0.0),
            moved_on_every_read=sorted(again),
        )
    if listing["n_parameters"] is None:
        record.update(
            verdict="SHELXL refuses",
            message="SHELXL stopped before its structure-factor calculation: "
            + "; ".join(listing["errors"]),
        )
        return record
    from formfactory.shelxl.program import read_fcf_list

    osf = float(read_res_osf(files["res"]))
    q = engine_quantities(engine)
    latt = re.search(r"(?mi)^LATT\s+(-?\d+)", ins.read_text(errors="replace"))
    q["centrosymmetric"] = latt is None or int(latt[1]) > 0  # SHELXL's default is LATT 1
    symmetrised = held_on_site(q, listing) if hold else {}
    if symmetrised:
        # the engine holds these atoms on their sites (DOC_PARAMETERS), SHELXL leaves them
        # free: both read the input again with the U the engine gives them
        copy = idealised_copy(ins, hkl, files["res"], set(), work / "held")
        copy.write_text(with_adps(copy.read_text(errors="replace"), symmetrised))
        inner = compare_one(copy, copy.with_suffix(".hkl"), work / "held_run", threads, hold=False)
        inner["findings"].insert(
            0,
            {
                "quantity": "negative-PART U put on the site",
                "status": "documented",
                "doc": DOC_PARAMETERS,
                "atoms": sorted(symmetrised),
            },
        )
        inner["ins"], inner["hkl"] = str(ins), str(hkl)
        return inner
    raw = read_hkl(hkl)
    group = engine.problem.merge_group
    orbits = group.orbit_key(np.asarray(q["table"]["hkl"], dtype=int)).tolist()
    keys, counts = np.unique(group.orbit_key(raw.hkl[raw.sigma > 0]), return_counts=True)
    count_of = dict(zip(keys.tolist(), counts.tolist(), strict=True))
    raw_counts = np.array([count_of.get(k, 1) for k in orbits])
    unweighed = set(group.orbit_key(raw.hkl[~(raw.sigma > 0)]).tolist())
    zero_sigma = np.array([k in unweighed for k in orbits], dtype=bool)
    res = res_atoms(files["res"])
    shift = rider_shift(q, res)
    patch = compare_reflections(
        found, q, read_fcf_list(files["fcf4"]), raw_counts, zero_sigma, shift
    )
    stats = zero_cycle_statistics(engine, osf, patch)
    _compare_statistics(found, listing, stats, q["restraint_penalty"])
    _compare_parameters(found, q, listing)
    compare_restraints(found, q, listing)
    compare_atoms(found, q, listing, res, again)
    compare_global(found, engine, files["res"])
    if "fcf6" in files:
        compare_list6(
            found,
            q,
            fc_without_f2(engine, engine_source(ins, engine_dir)),
            read_fcf6(files["fcf6"]),
            shift,
        )
    record["seconds_engine"] = time.perf_counter() - started
    record["findings"] = found.items
    record["verdict"] = "DIFFERS" if found.differs else "agrees"
    record["osf"] = osf
    record["statistics"] = {
        **stats,
        "restraint_penalty": q["restraint_penalty"],
        "n_parameters_engine": q["n_parameters"],
        "fcf_factor": patch["factor"],
    }
    return record


def read_res_osf(path: Path) -> float:
    """The overall scale of the ``FVAR`` card of a ``.res``: the one SHELXL used."""
    for line in path.read_text(errors="replace").splitlines():
        if line.upper().startswith("FVAR"):
            return float(line.split()[1])
    raise ValueError(f"{path.name} has no FVAR card")


def _compare_statistics(found: Findings, listing: dict, stats: dict, penalty: float) -> None:
    found.check("number of data in the refinement", listing["n_data"], stats["n"], 0)
    found.check(
        "number of data with Fo > 4 sig(Fo)",
        listing["n_obs"],
        stats["n_obs"],
        stats["n_ties"],
        ties=stats["n_ties"],
    )
    if listing["R_free"] is not None or stats["R1_free"] is not None:
        found.check(
            "R1(Free) (Fo > 4 sig) at zero cycles",
            listing["R_free"],
            stats["R1_free"],
            0.5e-4 + STAT_SLACK,
        )
    for name, key, slack in (
        ("R1 (Fo > 4 sig)", "R1", STAT_SLACK + stats["r1_ties"]),
        ("R1 (all data)", "R1_all", STAT_SLACK),
        ("wR2", "wR2", SUM_SLACK * stats["wR2"] + WR2_FLOOR),
    ):
        found.check(
            f"{name} at zero cycles",
            listing[key],
            stats[key],
            (listing[f"{key}_rounding"] or 0) + slack,
        )
    p, n = listing["n_parameters"], stats["n"]
    if p is None or n <= p:
        return
    goof = math.sqrt(stats["wd2"] / (n - p))
    # the floor of wR2 in the units of GooF: the two differ by a factor of the weights alone
    floor = WR2_FLOOR * goof / stats["wR2"] if stats["wR2"] > 0 else 0.0
    found.check(
        "GooF at zero cycles (SHELXL's parameter count)",
        listing["GooF"],
        goof,
        (listing["GooF_rounding"] or 0) + SUM_SLACK * goof + floor,
    )
    nr = listing["n_restraints"] or 0
    if listing["GooF_restrained"] is not None and n + nr > p:
        # the restraints enter multiplied by the mean weighted squared residual of the data
        restrained = math.sqrt(stats["wd2"] * (1 + penalty / n) / (n + nr - p))
        found.check(
            "restrained GooF at zero cycles",
            listing["GooF_restrained"],
            restrained,
            (listing["GooF_restrained_rounding"] or 0) + SUM_SLACK * restrained + floor,
        )


def _compare_parameters(found: Findings, q: dict, listing: dict) -> None:
    shelxl = listing["n_parameters"]
    unused = max(len(q["fvar"]) - 1 - q["n_fv"], 0)
    held = (set(q["special"]) - set(listing["special"])) & q["negative_part"]
    engine = q["n_parameters"]
    if shelxl == engine:
        found.add("number of parameters", "agrees", shelxl=shelxl, engine=engine)
    elif shelxl == engine + unused:
        found.add(
            "number of parameters",
            "documented",
            shelxl=shelxl,
            engine=engine,
            doc=DOC_PARAMETERS,
            detail=f"{unused} FVAR entries no atom uses",
        )
    elif 0 < shelxl - engine - unused <= 9 * len(held):
        # at most the three coordinates and six U of each negative-PART atom the engine holds
        found.add(
            "number of parameters",
            "documented",
            shelxl=shelxl,
            engine=engine,
            doc=DOC_PARAMETERS,
            detail=f"{unused} FVAR entries no atom uses; negative PART atoms held on "
            f"special positions: {' '.join(sorted(held))}",
        )
    else:
        found.add(
            "number of parameters", "differs", shelxl=shelxl, engine=engine, unused_fvar=unused
        )
    counts = restraint_counts(q)
    total = sum(c["number"] for c in counts.values())
    found.check("number of restraints", listing["n_restraints"] or 0, total, 0)


# Driver -----------------------------------------------------------------------------------------


def input_key(ins: Path, hkl: Path) -> str:
    """A file name formed from the model name and a hash of both resolved paths."""
    digest = hashlib.sha256(json.dumps((str(ins), str(hkl))).encode()).hexdigest()[:16]
    return re.sub(r"[^A-Za-z0-9_.-]", "_", f"{ins.parent.name}_{ins.stem}_{digest}")


def file_digest(path: Path) -> str:
    """The SHA-256 of the file ``path``, ``absent`` when there is none."""
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.is_file() else "absent"


def programs() -> dict[str, str]:
    """Digests of the files of the formfactory package and of the SHELXL executable."""
    import formfactory
    from formfactory.shelxl.program import shelxl_binary

    package = Path(formfactory.__file__).parent
    engine = hashlib.sha256()
    for path in sorted(package.rglob("*")):
        if path.is_file() and "__pycache__" not in path.parts:
            engine.update(f"{path.relative_to(package)} {file_digest(path)}\n".encode())
    return {"engine": engine.hexdigest(), "shelxl": file_digest(Path(shelxl_binary()))}


def fingerprint(ins: Path, hkl: Path, versions: dict[str, str]) -> str:
    """A digest of the files of an input and of ``versions`` (``programs``).

    The files are the instructions, their include files, the reflections and the ``.fab``.
    """
    from formfactory.core.errors import FormfactoryError
    from formfactory.structure.source import included_files

    try:
        names = included_files(ins)
    except (FormfactoryError, OSError):
        names = []
    files = [ins, *(ins.parent / name for name in names), hkl, ins.with_suffix(".fab")]
    parts = [*versions.items(), *((path.name, file_digest(path)) for path in files)]
    return hashlib.sha256(json.dumps(parts).encode()).hexdigest()


def default_hkl(ins: Path) -> Path:
    """The ``.hkl`` beside ``ins``: of the same stem, else ``m.hkl``."""
    same = ins.with_suffix(".hkl")
    return same if same.exists() else ins.parent / "m.hkl"


def _worker(ins: str, hkl: str, out: str, keep: bool, threads: int, digest: str) -> dict[str, Any]:
    ins_p, hkl_p, out_p = Path(ins), Path(hkl), Path(out)
    key = input_key(ins_p, hkl_p)
    work = out_p / "work" / key
    started = time.perf_counter()
    try:
        record = compare_one(ins_p, hkl_p, work, threads)
    except Exception as err:  # noqa: BLE001
        record = {
            "ins": ins,
            "hkl": hkl,
            "verdict": "DIFFERS",
            "message": f"comparison error {type(err).__name__}: {err}",
            "traceback": traceback.format_exc(),
            "findings": [
                {
                    "quantity": "comparison",
                    "status": "differs",
                    "detail": f"{type(err).__name__}: {err}",
                }
            ],
        }
    record["seconds"] = time.perf_counter() - started
    record["fingerprint"] = digest
    path = out_p / "records" / f"{key}.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(_plain(record), indent=1))
    tmp.replace(path)
    if not keep:
        shutil.rmtree(work, ignore_errors=True)
    return record


def summary_table(records: list[dict[str, Any]]) -> str:
    """The verdict counts, the refusals grouped by message and one line per difference."""
    lines = ["verdict           count"]
    for verdict in VERDICTS:
        lines.append(f"{verdict:<17} {sum(r['verdict'] == verdict for r in records):>5}")
    for verdict in ("engine refuses", "SHELXL refuses"):
        groups: dict[str, int] = {}
        for r in records:
            if r["verdict"] == verdict:
                message = re.sub(r"\d+(\.\d+)?", "#", r.get("message", ""))[:150]
                groups[message] = groups.get(message, 0) + 1
        if groups:
            lines += ["", f"{verdict}, by message:"]
            lines += [f"  {n:>5}  {m}" for m, n in sorted(groups.items(), key=lambda x: -x[1])]
    differs = [r for r in records if r["verdict"] == "DIFFERS"]
    if differs:
        lines += ["", "DIFFERS:"]
        for r in differs:
            quantities = sorted({f["quantity"] for f in r["findings"] if f["status"] == "differs"})
            lines.append(f"  {r['ins']} ({r['hkl']}): {'; '.join(quantities)}")
    seconds = [r["seconds"] for r in records if "seconds" in r]
    if seconds:
        lines += [
            "",
            f"seconds per input: median {np.median(seconds):.1f}, "
            f"max {max(seconds):.1f}, total {sum(seconds):.0f}",
        ]
    return "\n".join(lines)


def read_inputs(paths: list[str], listing: str | None) -> list[tuple[Path, Path]]:
    """The distinct resolved ``(ins, hkl)`` pairs of the arguments and of the list file."""
    instructions = [Path(p).resolve() for p in paths]
    pairs = [(ins, default_hkl(ins)) for ins in instructions]
    if listing:
        for line in Path(listing).read_text().splitlines():
            tokens = line.split()
            if tokens and not tokens[0].startswith("#"):
                ins = Path(tokens[0]).resolve()
                pairs.append((ins, Path(tokens[1]) if len(tokens) > 1 else default_hkl(ins)))
    return list(dict.fromkeys((ins, hkl.resolve()) for ins, hkl in pairs))


def main(argv: list[str] | None = None) -> int:
    """Compare every input without a record of its present fingerprint, then print the summary.

    Returns:
        1 when an input differs, or with ``--strict`` when one does not agree, else 0.
    """
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("out", help="directory for the records, the work files and the summary")
    parser.add_argument("inputs", nargs="*", help=".ins files, each with its .hkl beside it")
    parser.add_argument("--list", help="a file with one .ins (and optionally its .hkl) per line")
    parser.add_argument("--workers", type=int, default=1, help="parallel processes")
    parser.add_argument("--threads", type=int, default=1, help="threads of SHELXL and torch")
    parser.add_argument("--keep", action="store_true", help="keep the work files")
    parser.add_argument(
        "--strict", action="store_true", help="exit with status 1 unless every input agrees"
    )
    args = parser.parse_args(argv)
    out = Path(args.out)
    pairs = read_inputs(args.inputs, args.list)
    versions = programs()
    fingerprints = {(ins, hkl): fingerprint(ins, hkl, versions) for ins, hkl in pairs}
    paths = {(ins, hkl): out / "records" / f"{input_key(ins, hkl)}.json" for ins, hkl in pairs}
    todo = [
        pair
        for pair, path in paths.items()
        if not path.exists()
        or json.loads(path.read_text()).get("fingerprint") != fingerprints[pair]
    ]
    status = out / "status.txt"
    out.mkdir(parents=True, exist_ok=True)
    done = len(pairs) - len(todo)
    status.write_text(f"{done}/{len(pairs)} done\n")
    if args.workers > 1 and len(todo) > 1:
        import multiprocessing

        with ProcessPoolExecutor(
            args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            futures = [
                pool.submit(
                    _worker,
                    str(ins),
                    str(hkl),
                    str(out),
                    args.keep,
                    args.threads,
                    fingerprints[ins, hkl],
                )
                for ins, hkl in todo
            ]
            for future in as_completed(futures):
                future.result()
                done += 1
                status.write_text(f"{done}/{len(pairs)} done\n")
    else:
        for ins, hkl in todo:
            _worker(str(ins), str(hkl), str(out), args.keep, args.threads, fingerprints[ins, hkl])
            done += 1
            status.write_text(f"{done}/{len(pairs)} done\n")
    records = [json.loads(path.read_text()) for path in paths.values()]
    text = summary_table(records)
    (out / "summary.txt").write_text(text + "\n")
    print(text)
    status.write_text(f"{len(pairs)}/{len(pairs)} done, finished\n")
    failing = VERDICTS[1:] if args.strict else ("DIFFERS",)
    return 1 if any(r["verdict"] in failing for r in records) else 0


if __name__ == "__main__":
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    sys.exit(main())
