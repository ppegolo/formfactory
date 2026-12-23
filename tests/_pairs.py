"""Small ``refine kinematical`` runs with any allowed set of features of the compatibility table.

:func:`build` writes the input of a run with a set of features
(:data:`formfactory.refine.compatibility.FEATURES`): the glycine fixture (``m.ins`` without its
``EXTI``, or ``electron.ins``) or, with ``rigid``, the rigid-group fixture, with the cards the
features need, and the options they take. :data:`CASES` are the runs of
``tests/refine/engine/test_pairs.py``: each checks one feature of its set against an independent
path, so it shows that this feature goes with each of the others.
"""

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from helpers import DATA, electron_sfac

from formfactory.structure.shelx import parse_shelx, read_hkl, write_hkl

RIGID = DATA.parent / "rigid"

#: The restraints a ``--release-ordered 1`` run drops, by fixture: the first two bind only
#: well-ordered atoms (unless the first atom is split), the last one a hydrogen.
RESTRAINTS = {
    "glycine": ("DFIX 1.25 0.01 C10 O2", "DANG 2.25 0.02 O1 O2", "DFIX 0.97 0.02 C7 H8"),
    "rigid": ("DFIX 1.35 0.01 C7 C8", "DANG 2.35 0.02 O1 C2", "DFIX 0.82 0.02 O2 H21"),
}

#: The ``fragment`` setting of a run with ``fragment``, by fixture: one capped CH2 group.
FRAGMENT = {"glycine": "C7:0:1", "rigid": "C10:0:1"}

#: Twin laws that are not symmetry operations of the fixture's point group.
TWIN = {"glycine": "TWIN -1 0 0 0 -1 0 0 0 1", "rigid": "TWIN 0 1 0 1 0 0 0 0 -1"}

#: The options of every run: small, on the CPU, in double precision, without the standard
#: uncertainties, which no check compares (those of SWAT take conjugate gradients, through the
#: density response with ``--exact``); with ``--merge shelxl``, deterministic, so that SHELXL sums
#: on one thread and merges the data to the same digits. A run
#: of the rigid-group fixture takes one macrocycle of four iterations and a run with the
#: random-weight density model of ``tiny_model`` one iteration: further on, where the trajectory
#: leads depends on the last digits of the preconditioner, which two paths to the same objective
#: do not share.
BASE = {
    "device": "cpu",
    "precision": "double",
    "maps": "off",
    "su_parameters": 0,
    "swat_esd": 0,
    "cycles": 2,
    "iterations": 8,
    "har_iterations": 1,
    "ff": "iam",
}

ML = frozenset({"ml", "exact", "fragment", "molecule"})

#: The diffuse solvent ``(g, U)`` put into the data of a run with ``swat``, which starts from the
#: ``SWAT 0.5 0.3`` of its model
SOLVENT = (0.8, 2.0)


@dataclass
class Built:
    """The input of a run: the model, its reflections, the options (``resolve``'s ``given``) and
    the features of ``FEATURES`` that the run holds."""

    ins: Path
    hkl: Path
    given: dict
    features: frozenset = frozenset()


def fixture(features):
    """``"rigid"`` with rigid groups, else ``"glycine"``."""
    return "rigid" if "rigid" in features else "glycine"


def _split_o1(text):
    """``O1`` split over ``PART 1`` and ``PART 2`` at fixed occupancies 0.6 and 0.4."""
    lines = text.splitlines(keepends=True)
    start = next(i for i, line in enumerate(lines) if line.startswith("O1 "))
    atom = lines[start] + (lines[start + 1] if lines[start].rstrip().endswith("=") else "")
    first = atom.replace("11.00000", "10.60000")
    x = atom.split()[2]
    second = (
        atom.replace("O1 ", "O1B", 1)
        .replace(x, f"{float(x) + 0.03:.6f}", 1)
        .replace("11.00000", "10.40000")
    )
    return text.replace(atom, "PART 1\n" + first + "PART 2\n" + second + "PART 0\n")


def model_text(features):
    """The instructions of a run with ``features``, and its reflection file."""
    name = fixture(features)
    if name == "rigid":
        text, hkl = (RIGID / "rigid.ins").read_text(), RIGID / "rigid.hkl"
        if "electron" in features:
            text = re.sub(r"(?m)^DISP .*\n", "", electron_sfac(text)).replace(
                "CELL 0.7107", "CELL 0.0251"
            )
    else:
        source = "electron.ins" if "electron" in features else "m.ins"
        text, hkl = (DATA / source).read_text().replace("EXTI    1.000000\n", ""), DATA / "m08.hkl"
    cards = []
    if "twin" in features:
        cards += [TWIN[name], "BASF 0.3"]
    if "swat" in features:
        cards.append("SWAT 0.5 0.3")
    if "extinction" in features:
        cards.append("EXTI 1.0")
    if "released" in features:
        cards += RESTRAINTS[name]
    text = re.sub(r"(?m)^FVAR", "\n".join([*cards, "FVAR"]), text, count=1)
    if features & {"abin", "abin_alone"}:
        text = re.sub(r"(?m)^(UNIT.*\n)", r"\1ABIN\n", text, count=1)
    if features & {"disorder", "disorder_steps"}:
        text = _split_o1(text)
    return text, hkl


def point_fab(structure, hkl, path):
    """Write ``path``, a ``.fab`` of two point scatterers at every index of ``hkl`` and its twin
    components and equivalents: a term with the symmetry of the structure, as a solvent mask."""
    from formfactory.tables.fab import write_fab
    from formfactory.tables.tsc import expand_hkl

    indices = expand_hkl(structure, hkl)
    s2 = (np.linalg.norm(structure.cell.q(indices), axis=1) / (4 * np.pi)) ** 2
    term = np.zeros(len(indices), dtype=complex)
    for site in ((0.1, 0.2, 0.3), (0.35, 0.05, 0.6)):
        for rot, trans in structure.operations:
            x = rot @ np.array(site) + trans
            term += 0.8 * np.exp(2j * np.pi * indices @ x)
    write_fab(path, indices, term * np.exp(-8 * np.pi**2 * 0.05 * s2))


def ml_record(fab):
    """Write the record ``formfactory fab`` leaves beside a ``.fab`` with the ML term."""
    digest = hashlib.sha256(Path(fab).read_bytes()).hexdigest()
    Path(f"{fab}.json").write_text(json.dumps({"model": {"name": "tiny.pt"}, "sha256": digest}))


def table_of(structure, hkl, provider, path):
    """Write ``path``, a ``.tscb`` of ``provider`` at the equivalents of ``hkl``, which the engine
    reads for every twin component (each takes the form factors at the observed ``s``)."""
    from formfactory.structure.symmetry import equivalent_hkl
    from formfactory.tables.tsc import table_labels, write_tsc

    indices = equivalent_hkl(np.asarray(hkl), structure.operations)
    values = np.asarray(provider(structure.cell.q(indices)))
    write_tsc(path, indices, values, table_labels(structure), binary=True)


def _top(structure, hkl):
    """The Laue orbit of the reflection of largest ``|q|``, which sets the range of the ML
    expansion: kept out of a free set so that the run without its reflections has the same."""
    keys = structure.operations.laue.orbit_key(hkl)
    return keys[np.argmax(np.linalg.norm(structure.cell.q(hkl), axis=1))]


def free_seed(structure, hkl, fraction):
    """The first seed from 3 whose ``--free-fraction`` draw leaves :func:`_top` in the work set."""
    top = int(_top(structure, hkl))
    return next(
        seed for seed in range(3, 100) if np.random.default_rng([seed, top]).random() >= fraction
    )


def free_file(structure, hkl, directory):
    """Write ``free.npy`` and ``hkl.npy``: a fifth of the Laue orbits of ``hkl``, drawn at random,
    without :func:`_top`.

    Returns:
        The path of ``free.npy``.
    """
    keys = structure.operations.laue.orbit_key(hkl)
    orbits = np.unique(keys)
    chosen = orbits[
        (np.random.default_rng(7).random(len(orbits)) < 0.2) & (orbits != _top(structure, hkl))
    ]
    np.save(directory / "hkl.npy", hkl)
    np.save(directory / "free.npy", np.isin(keys, chosen))
    return directory / "free.npy"


def with_solvent(structure, hkl, path):
    """Write ``path``, the reflections of ``hkl`` with SHELXL's diffuse solvent at ``SOLVENT``:
    intensities and sigmas times the square of its factor on ``F``. Data without solvent leave
    ``SWAT`` undetermined (``g`` runs to a bound, and ``U`` is free at ``g = 0``)."""
    import torch

    from formfactory.refine.engine.refinement.parameters import swat_factor

    raw = read_hkl(hkl)
    inv_d2 = (np.linalg.norm(structure.cell.q(raw.hkl), axis=1) / (2 * np.pi)) ** 2
    factor = swat_factor(torch.tensor(SOLVENT), torch.from_numpy(inv_d2))[0].numpy() ** 2
    write_hkl(path, raw.hkl, raw.fo2 * factor, raw.sigma * factor)
    return path


def build(features, directory, tiny=None):
    """Write the input of a run with ``features`` into ``directory``.

    Args:
        features: Names of ``FEATURES``; ``distributed`` is set in the options, and the ranks are
            left to the caller.
        directory: Where the files go (created).
        tiny: The density model of the ML features.

    Returns:
        The input, with the features its run holds (which include those its features imply).
    """
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.compatibility import FEATURES, TABLES
    from formfactory.refine.options import K, resolve

    features = frozenset(features)
    directory.mkdir(parents=True, exist_ok=True)
    text, hkl = model_text(features)
    ins = directory / "m.ins"
    ins.write_text(text)
    structure = parse_shelx(text)
    if "swat" in features:
        hkl = with_solvent(structure, hkl, directory / "m.hkl")
    raw = read_hkl(hkl).hkl
    given = dict(BASE)
    if "rigid" in features:
        given.update(cycles=1, iterations=4)
    if features & ML:
        given.update(ff="ml", model=str(tiny), cycles=1, iterations=1)
    if "table" in features:
        table_of(
            structure, raw, iam_form_factors(structure, anomalous=False), directory / "iam.tscb"
        )
        given.update(ff="table", table=str(directory / "iam.tscb"))
    if "exact" in features:
        given["exact"] = True
    if "fragment" in features:
        given["fragment"] = [FRAGMENT[fixture(features)]]
    if "molecule" in features:
        given["unit"] = "molecule"
    if "rounds" in features:
        given["har_iterations"] = 2
    given["disorder_steps"] = 1 if "disorder_steps" in features else 0
    if "released" in features:
        given["release_ordered"] = 1.0
    for kind in ("ordered", "all"):
        if f"free_h_{kind}" in features:
            given["free_h"] = kind
    if "free_fraction" in features:
        given.update(free_fraction=0.25, free_seed=free_seed(structure, raw, 0.25))
    if "free_file" in features:
        given["free_file"] = str(free_file(structure, raw, directory))
    if "shelxl_merge" in features:
        given.update(merge="shelxl", deterministic=True)
    if "distributed" in features:
        given["distributed"] = True
    if features & {"fab", "abin", "ml_fab"}:
        point_fab(structure, raw, directory / "mask.fab")
        given["fab"] = str(directory / "mask.fab")
        if "ml_fab" in features:
            ml_record(directory / "mask.fab")
    spec = resolve(K, given)
    return Built(
        ins,
        hkl,
        given,
        frozenset(
            name for name in TABLES[K].features if FEATURES[name].holds(spec, structure, False)
        ),
    )


def without(built, *names, ins=None, hkl=None, **given):
    """``built`` with the options ``names`` back at their defaults, the options ``given``
    changed and, if given, another model ``ins`` or reflection file ``hkl``."""
    options = {k: v for k, v in built.given.items() if k not in names} | given
    return Built(ins or built.ins, hkl or built.hkl, options, built.features)


def refine(built, out):
    """Refine ``built`` into ``out``.

    Returns:
        ``{"frac", "u", "R1", "wR2", "basf", "summary"}``, ``basf`` the refined twin fractions.
    """
    from formfactory.refine.engine.workflow import run_refinement
    from formfactory.refine.options import K, resolve

    summary = run_refinement(built.ins, built.hkl, out, resolve(K, built.given))
    refined = np.load(out / "refined.npz")
    basf = re.findall(r"(?m)^BASF((?:[ \t]+\S+)+)", (out / "refined.res").read_text())
    return {
        "frac": refined["frac"],
        "u": refined["u"],
        "R1": summary.R1,
        "wR2": summary.wR2,
        "basf": [float(v) for line in basf for v in line.split()],
        "summary": summary,
    }


#: Each run of ``test_pairs.py``: the feature whose independent path it checks, and the others;
#: ``shelxl`` checks the model of all of them against SHELXL's.
CASES = (
    (
        "free_fraction",
        "iam twin swat abin fab ml_fab disorder released free_h_ordered rounds electron",
    ),
    ("free_fraction", "table extinction disorder_steps free_h_all free_file"),
    ("free_fraction", "ml exact molecule swat released"),
    ("free_fraction", "ml fragment extinction disorder_steps"),
    ("free_fraction", "iam rigid twin swat fab"),
    ("free_file", "iam twin swat abin fab ml_fab disorder released free_h_ordered rounds electron"),
    ("free_file", "table extinction disorder_steps free_h_all"),
    ("free_file", "ml exact molecule swat"),
    ("free_file", "ml fragment extinction disorder_steps"),
    ("free_file", "iam rigid twin swat fab"),
    (
        "released",
        "iam electron rounds twin swat abin fab ml_fab disorder free_h_ordered shelxl_merge",
    ),
    ("released", "table extinction disorder_steps free_h_all"),
    ("released", "ml exact molecule rounds swat"),
    ("released", "ml fragment extinction disorder_steps"),
    ("released", "iam rigid twin swat fab free_h_all"),
    ("free_h_ordered", "iam electron rounds twin swat abin fab ml_fab disorder"),
    ("free_h_ordered", "table extinction disorder_steps"),
    ("free_h_ordered", "ml exact molecule swat"),
    ("free_h_ordered", "ml fragment extinction disorder_steps"),
    ("free_h_ordered", "iam rigid twin swat fab"),
    ("free_h_all", "iam electron rounds twin swat abin fab ml_fab disorder"),
    ("free_h_all", "table extinction disorder_steps"),
    ("free_h_all", "ml exact molecule swat"),
    ("free_h_all", "ml fragment extinction disorder_steps"),
    ("free_h_all", "iam rigid twin swat fab"),
    ("rounds", "ml electron"),
    ("rounds", "ml twin swat abin fab disorder"),
    ("rounds", "iam twin swat abin fab ml_fab disorder electron"),
    ("rounds", "iam extinction disorder_steps"),
    ("rounds", "table extinction disorder_steps"),
    ("rounds", "ml exact molecule swat"),
    ("rounds", "ml fragment extinction disorder_steps"),
    ("rounds", "ml rigid twin swat fab"),
    ("shelxl_merge", "iam electron twin swat abin fab ml_fab disorder free_fraction free_h_all"),
    ("shelxl_merge", "table extinction disorder_steps free_file"),
    ("shelxl_merge", "ml exact molecule swat"),
    ("shelxl_merge", "ml fragment extinction disorder_steps"),
    ("shelxl_merge", "iam rigid twin swat fab free_h_ordered"),
    ("disorder_steps", "iam electron swat abin fab ml_fab"),
    ("disorder_steps", "table extinction"),
    ("disorder_steps", "iam rigid swat fab"),
    ("disorder_steps", "iam twin swat"),
    ("table", "electron twin swat abin fab disorder"),
    ("table", "extinction disorder_steps"),
    ("table", "rigid twin swat fab"),
    ("ml", "electron twin swat abin fab disorder"),
    ("ml", "extinction disorder disorder_steps"),
    ("ml", "rigid twin swat fab"),
    ("fragment", "ml electron twin swat abin fab disorder"),
    ("fragment", "ml extinction disorder_steps"),
    ("fragment", "ml rigid twin swat fab"),
    ("molecule", "ml electron twin swat abin fab"),
    ("molecule", "ml extinction"),
    ("molecule", "ml rigid twin swat fab"),
    ("ml_fab", "iam electron swat abin disorder"),
    ("ml_fab", "iam extinction disorder"),
    (
        "distributed",
        "iam electron rounds twin swat abin fab ml_fab disorder released "
        "free_h_ordered shelxl_merge",
    ),
    ("distributed", "table extinction disorder_steps free_h_all"),
    ("distributed", "iam rigid twin swat fab"),
    ("distributed", "ml twin swat fab disorder"),
    ("distributed", "ml fragment extinction"),
    ("exact", "electron swat abin fab disorder"),
    ("exact", "rigid extinction abin fab"),
    ("shelxl", "iam electron twin swat abin fab ml_fab disorder"),
    ("shelxl", "iam electron extinction abin fab disorder"),
    ("shelxl", "iam rigid electron twin swat abin fab ml_fab disorder"),
    ("shelxl", "iam rigid extinction abin fab"),
)
