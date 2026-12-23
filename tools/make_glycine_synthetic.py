"""Build the synthetic glycine fixture from scratch. Nothing here comes from measured data.

The model is an alpha-glycine-like zwitterion in P2_1/n (Z = 4) in the cell of alpha-glycine at
23 K (COD entry 2310002). The atom positions and displacement parameters below are the heavy
atoms of that entry, each moved at random by 0.04 to 0.16 A, with the diagonal U components
changed at random by up to 20 %; they are not the result of a refinement against any data set.

Every file is written to the folder ``OUT`` given on the command line; ``ml08.tscb`` is read from
``tests/data/glycine`` unless ``--model`` rebuilds it there. Steps (all deterministic; the noise
seed is ``SEED``):

1. instruction files ``m.ins``, ``swat.ins``, ``twin.ins``, ``abin.ins``, ``abin_twin.ins``,
   ``delu.ins``, ``swat_lowq.ins``, ``exti.ins``, ``electron.ins`` (200 kV, the electron
   scattering factors of Peng as long-form ``SFAC`` cards) and ``cycles.ins`` (four cycles of
   least squares with one restraint);
2. with ``--model PATH``: ``ml08.tscb``, ML Hirshfeld form factors of the model on every symmetry
   image of the d >= 0.8 A reflections;
3. ``m08.hkl``: F_c^2 of the model with the ML table (aspherical atoms, as the fixture's ML
   refinements expect), intensity-dependent sigmas and Gaussian noise;
4. ``mask.fab``: an ``ABIN`` term, 0.7 F of the model atoms displaced by (0.03, -0.02, 0.04),
   for the observed indices and their twin partners;
5. with ``--shelxl PATH``: SHELXL on the instruction files with the matching reflections, its
   ``LIST 4``/``LIST 6`` output stored as ``m.fcf``, ``swat.fcf``, ``twin.fcf``, ``abin.fcf``,
   ``abin_twin.fcf``, ``exti.fcf``, ``electron.fcf``, ``cycles.fcf`` (with the
   ``cycles.res`` of that run) and ``swat_lowq.fcf`` (constant F_o^2 on a 20 x 25 x 22 A cell).

``m.fcf`` uses spherical atoms (the ML table stops at 0.8 A); everything else uses the ML table.

The stored ``m08.hkl`` was written with the ML table of an earlier formfactory and is the data of
every stored listing. With the current code, step 3 gives intensities that differ from it in the
second decimal for about a fifth of the reflections, so replacing the files of
``tests/data/glycine`` with those of ``OUT`` means regenerating the listings and the hashes of
``tests/data/golden.sha256`` with them.
Run from the repository:

    python tools/make_glycine_synthetic.py OUT --model MODEL.ckpt --shelxl /path/to/shelxl
"""

import argparse
import itertools
import shutil
import tempfile
from pathlib import Path

import numpy as np
from _fixture import run_shelxl

from formfactory.structure.shelx import write_hkl

DATA = Path(__file__).resolve().parents[1] / "tests" / "data" / "glycine"
SEED = 20260915
D_FULL, D_08, D_LOWQ = 0.43643672, 0.8, 2.5
CELL = (5.087, 11.773, 5.460, 111.99)
CELL_LOWQ = (20.3, 25.0, 22.0, 100.0)
OSF = 1.0388

#: SHELXL variance model: sigma^2 = A + B I + (C I)^2, with I the noise-free intensity.
SIGMA_A, SIGMA_B, SIGMA_C = 0.1, 0.2, 0.02

#: name, SFAC index, x, y, z, U11 U22 U33 U23 U13 U12 (hydrogens: riding group, x, y, z)
HEAVY = {
    "O1": (
        1,
        (-0.168980, 0.146798, 0.106638),
        (0.00373, 0.00741, 0.00614, -0.00046, 0.00288, 0.00029),
    ),
    "O2": (
        1,
        (0.289380, 0.089784, 0.256722),
        (0.00497, 0.00761, 0.00378, 0.00071, 0.00098, 0.00122),
    ),
    "N3": (
        2,
        (0.289741, 0.097680, -0.259225),
        (0.00472, 0.00609, 0.00520, 0.00022, 0.00236, 0.00096),
    ),
    "C7": (
        3,
        (0.062879, 0.144542, -0.207211),
        (0.00438, 0.00664, 0.00438, 0.00078, 0.00182, 0.00093),
    ),
    "C10": (
        3,
        (0.066560, 0.120082, 0.068848),
        (0.00445, 0.00420, 0.00425, -0.00006, 0.00212, -0.00006),
    ),
}
HYDROGEN = {
    "H4": ("N3", (0.296158, 0.010739, -0.228017), -3.0),
    "H5": ("N3", (0.477941, 0.133846, -0.134433), -3.0),
    "H6": ("N3", (0.262927, 0.113793, -0.453698), -3.0),
    "H8": ("C7", (-0.134896, 0.111856, -0.352623), -2.4),
    "H9": ("C7", (0.063850, 0.236456, -0.233705), -2.4),
}
ORDER = ("O1", "O2", "N3", "H4", "H5", "H6", "C7", "H8", "H9", "C10")
AFIX = {"H4": "AFIX 137 1.036", "H8": "AFIX 23 1.092", "C7": "AFIX   0", "C10": "AFIX   0"}

#: Electron scattering factors of Peng, Micron 30, 625 (1999), Table 3, as long-form SFAC cards.
ELECTRON_SFAC = [
    "SFAC O 0.1433 0.3055 0.5103 2.2683 0.937 8.2625 0.3923 25.6645 =",
    "   0 0 0 0 0.63 15.999",
    "SFAC N 0.1372 0.3287 0.5344 2.6733 1.0862 10.3165 0.4547 32.7631 =",
    "   0 0 0 0 0.71 14.007",
    "SFAC C 0.1361 0.3731 0.5482 3.2814 1.2266 13.0456 0.5971 41.0202 =",
    "   0 0 0 0 0.75 12.011",
    "SFAC H 0.0367 0.5608 0.1269 3.7913 0.236 13.5557 0.129 37.7229 =",
    "   0 0 0 0 0.32 1.008",
]

#: instruction file -> extra cards
VARIANTS = {
    "m": dict(exti=True, list=6),
    "swat": dict(swat="SWAT 0.5 0.3", list=6),
    "twin": dict(swat="SWAT 0.5 0.3", twin=True, list=4),
    "abin": dict(swat="SWAT 0.5 0.3", abin=True, list=6),
    "abin_twin": dict(swat="SWAT 0.5 0.3", abin=True, twin=True, list=4),
    "delu": dict(swat="SWAT 0.5 0.3", delu=True, list=6, cell=(5.087, 11.773, 5.460, 90.0)),
    "swat_lowq": dict(swat="SWAT 0.5 2.0", list=6, cell=CELL_LOWQ, riding=False, omit=False),
    "exti": dict(exti=True, list=4),
    "electron": dict(electron=True, list=6),
    "cycles": dict(exti=True, list=4, cycles=4, cards=["DFIX 1.20 0.01 C10 O1"]),
}

#: instruction file -> (reflection set, form factors)
FCF_RUNS = {
    "m": (D_FULL, "iam"),
    "swat": (D_08, "ml"),
    "twin": (D_08, "ml"),
    "abin": (D_08, "ml"),
    "abin_twin": (D_08, "ml"),
    "exti": (D_08, "ml"),
    "electron": (D_08, "ml"),
    "cycles": (D_08, "ml"),
}


def ins_text(name: str, shift: tuple[float, float, float] = (0.0, 0.0, 0.0)) -> str:
    """Instruction file of variant ``name``, atoms displaced by ``shift`` (fractional)."""
    v = VARIANTS[name]
    cell = v.get("cell", CELL)
    riding = v.get("riding", True)
    electron = v.get("electron", False)
    wavelength = "0.0251" if electron else "0.7107"
    lines = [
        'TITL synthetic alpha-glycine in space group "P1 21/n1"',
        f"CELL    {wavelength} " + " ".join(f"{x:9.4f}" for x in (*cell[:3], 90.0, cell[3], 90.0)),
        "ZERR    4.0000    0.0000    0.0000    0.0000    0.0000    0.0000    0.0000",
        "LATT  1",
        "SYMM 1/2-x, 1/2+y, 1/2-z",
    ]
    if electron:
        lines += ELECTRON_SFAC
    else:
        lines += [
            "SFAC  O  N  C  H",
            "DISP $O 0.0106 0.0060 0",
            "DISP $N 0.0061 0.0033 0",
            "DISP $C 0.0033 0.0016 0",
            "DISP $H 0.0000 0.0000 0",
        ]
    lines += ["UNIT  8  4  8  20"]
    if v.get("abin"):
        lines += ["ABIN", ""]
    if v.get("omit", True):
        lines += ["OMIT 1 0 1"]
    lines += [
        f"LIST {v['list']}",
        f"L.S. {v.get('cycles', 0)}",
        "PLAN -20",
        "REM ACTA",
        "WPDB -1",
        "BOND $H",
        "CONF",
        "TEMP -250",
        "FMAP",
        "WGHT    0.030000    0.020000",
    ]
    if v.get("swat"):
        lines += [v["swat"]]
    if v.get("exti"):
        lines += ["EXTI    1.000000"]
    if v.get("twin"):
        lines += ["TWIN -1 0 0 0 -1 0 0 0 1", "BASF 0.3"]
    if v.get("delu"):
        lines += ["DELU", "DEFS 0.02 0.1 0.01 0.04 1"]
    lines += v.get("cards", [])
    lines += ["FVAR       1.03880   0.24000   0.16000   0.44000"]
    for atom in ORDER:
        if atom in AFIX and riding:
            lines += [AFIX[atom]]
        if atom in HEAVY:
            sfac, xyz, u = HEAVY[atom]
            u = list(u)
            if v.get("delu"):
                u[0] += 0.12 if atom == "O1" else 0.0
                u[1] += 0.10 if atom == "N3" else 0.0
            x = " ".join(f"{c + s:11.6f}" for c, s in zip(xyz, shift, strict=True))
            lines += [
                f"{atom:<4s}{sfac}  {x}    11.00000 {u[0]:10.5f} {u[1]:10.5f} =",
                f"         {u[2]:10.5f} {u[3]:10.5f} {u[4]:10.5f} {u[5]:10.5f}",
            ]
        else:
            _, xyz, uiso = HYDROGEN[atom]
            x = " ".join(f"{c + s:10.6f}" for c, s in zip(xyz, shift, strict=True))
            lines += [f"{atom:<4s}4  {x} 11.00000 {uiso:8.5f}"]
    lines += ["", "REM <hkl>", "REM GLY.hkl", "REM </hkl>", "HKLF 4", "", "END", ""]
    return "\n".join(lines)


def unique_reflections(cell: tuple[float, ...], d_min: float) -> np.ndarray:
    """Allowed unique reflections of P2_1/n to ``d_min``, one per Laue-class orbit, sorted."""
    a, b, c, beta = cell
    beta = np.radians(beta)
    top = [int(np.ceil(2 * x / d_min)) for x in (a, b, c)]
    found = set()
    for h, k, m in itertools.product(*(range(-n, n + 1) for n in top)):
        absent = (h == 0 and m == 0 and k % 2) or (k == 0 and (h + m) % 2)
        if (h, k, m) == (0, 0, 0) or absent:
            continue
        inv = (h * h / a**2 + m * m / c**2 - 2 * h * m * np.cos(beta) / (a * c)) / np.sin(beta) ** 2
        inv += k * k / b**2
        if inv <= 1 / d_min**2:
            found.add(max([(h, k, m), (-h, -k, -m), (-h, k, -m), (h, -k, m)]))
    return np.array(sorted(found))


def synthetic_data(
    out: Path,
    hkl: np.ndarray,
    form_factors: str,
) -> tuple[np.ndarray, np.ndarray]:
    """Return ``fo2, sigma`` of ``out/m.ins`` for ``hkl`` (``form_factors``: ``iam`` or ``ml``)."""
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.engine.refinement.core import Engine
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.shelx import read_shelx
    from formfactory.tables.read import table_form_factors

    structure = read_shelx(out / "m.ins")
    ff = (
        iam_form_factors(structure)
        if form_factors == "iam"
        else table_form_factors(out / "ml08.tscb", structure)
    )
    engine = Engine(
        RefinementProblem.of(structure),
        Reflections(hkl, np.ones(len(hkl)), np.ones(len(hkl))),
        ff,
        device="cpu",
        solvent=None,
    )
    table = engine.loss.reflection_table()
    true = np.asarray(table["fc2"], dtype=float) * OSF**2 / float(table["scale"])
    sigma = np.sqrt(SIGMA_A + SIGMA_B * np.clip(true, 0, None) + (SIGMA_C * true) ** 2)
    noise = np.array(
        [np.random.default_rng([SEED, *(int(x) + 100 for x in h)]).standard_normal() for h in hkl]
    )
    return true + sigma * noise, sigma


def write_mask_fab(out: Path, hkl: np.ndarray) -> None:
    """Write ``out/mask.fab`` for the indices ``hkl`` and their twin partners."""
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.refine.engine.refinement.core import Engine
    from formfactory.refine.engine.refinement.problem import RefinementProblem
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.shelx import read_shelx
    from formfactory.tables.fab import write_fab

    with tempfile.TemporaryDirectory() as tmp:
        (Path(tmp) / "d.ins").write_text(ins_text("m", shift=(0.03, -0.02, 0.04)))
        structure = read_shelx(Path(tmp) / "d.ins")
    partners = hkl * np.array([-1, -1, 1])
    listed = list(dict.fromkeys(map(tuple, np.concatenate([hkl, partners]))))
    index = np.array(listed)
    engine = Engine(
        RefinementProblem.of(structure, riding="idealised"),
        Reflections(index, np.ones(len(index)), np.ones(len(index))),
        iam_form_factors(structure),
        device="cpu",
        solvent=None,
    )
    write_fab(out / "mask.fab", index, 0.7 * engine.fc())


def write_ml_table(out: Path, model_path: str, hkl: np.ndarray) -> None:
    """Write ``out/ml08.tscb``, the ML table of the model at ``model_path`` for ``hkl``."""
    from formfactory.core.settings import Settings
    from formfactory.model.model import load_density_model
    from formfactory.structure.shelx import read_shelx
    from formfactory.tables.tsc import write_ml_tsc

    model = load_density_model(model_path, "cpu")
    write_ml_tsc(
        out / "ml08.tscb",
        read_shelx(out / "m.ins"),
        hkl,
        model,
        settings=Settings.resolve(partition="hirshfeld"),
        title="synthetic glycine d>=0.8 fixture",
        binary=True,
    )


def write_fcf_files(out: Path, shelxl: str) -> None:
    """Run SHELXL on every instruction file of ``FCF_RUNS`` and on ``swat_lowq``, into ``out``."""
    cache = {}
    for name, (d_min, form_factors) in FCF_RUNS.items():
        hkl = cache.setdefault(d_min, unique_reflections(CELL, d_min))
        fo2, sigma = synthetic_data(out, hkl, form_factors)
        run_one(out, shelxl, name, hkl, fo2, sigma)
    hkl = unique_reflections(CELL_LOWQ, D_LOWQ)
    run_one(out, shelxl, "swat_lowq", hkl, np.full(len(hkl), 333.33), np.full(len(hkl), 10.0))


def run_one(
    out: Path,
    shelxl: str,
    name: str,
    hkl: np.ndarray,
    fo2: np.ndarray,
    sigma: np.ndarray,
) -> None:
    """Run SHELXL on ``out/name.ins`` with the given data and store its ``.fcf`` in ``out``.

    A run with cycles of least squares also keeps its ``.res``.
    """
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp)
        if name.startswith("abin"):
            shutil.copy(out / "mask.fab", work / "s.fab")
        write_hkl(work / "data.hkl", hkl, fo2, sigma)
        run_shelxl(shelxl, (out / f"{name}.ins").read_text(), work / "data.hkl", "s", work)
        for suffix in ("fcf", "res") if VARIANTS[name].get("cycles") else ("fcf",):
            shutil.copy(work / f"s.{suffix}", out / f"{name}.{suffix}")
    print(f"{name}.fcf: {len(hkl)} reflections")


def main() -> None:
    """Write the fixture files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="folder the files are written to")
    parser.add_argument("--model", help="density model (.ckpt); rebuilds ml08.tscb")
    parser.add_argument("--shelxl", help="SHELXL binary; rebuilds the .fcf files")
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    for name in VARIANTS:
        (out / f"{name}.ins").write_text(ins_text(name))
    hkl = unique_reflections(CELL, D_08)
    if args.model:
        write_ml_table(out, args.model, hkl)
    else:
        shutil.copy(DATA / "ml08.tscb", out / "ml08.tscb")
    fo2, sigma = synthetic_data(out, hkl, "ml")
    write_hkl(out / "m08.hkl", hkl, fo2, sigma)
    print(f"m08.hkl: {len(hkl)} reflections")
    write_mask_fab(out, hkl)
    if args.shelxl:
        write_fcf_files(out, args.shelxl)


if __name__ == "__main__":
    main()
