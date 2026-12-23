"""Build the rigid-group fixture ``tests/data/rigid`` from the morphine of ``tests/data/riders``.

Nothing here comes from measured data. The aromatic ring C4 C3 C2 C1 C11 C12 of
``MORPHINE.ins`` becomes an ``AFIX 66`` group, its two hydrogens riding inside it (``AFIX 43``,
then ``AFIX 65``), and the water O4 H41 H42 an ``AFIX 6`` group, the patterns of the waters and
tyrosine rings of a SHELXL protein model.

Steps (deterministic; the noise seed is ``SEED``):

1. ``rigid.hkl``: F_c^2 of ``MORPHINE.ins`` as SHELXL computes it (``L.S. 0``, ``LIST 4``) for
   every unique reflection with d >= ``D_MIN``, with Gaussian noise of standard deviation
   ``0.03 F_c^2 + 1``;
2. ``rigid.ins``: the model with the two groups, the ring turned by 4 degrees about its centroid
   and moved by 0.06 A, the water turned by 12 degrees about O4 and moved by 0.05 A, the
   hydroxyl hydrogens rotating (``AFIX 147`` for ``AFIX 143``), the weights ``1 / sigma^2`` of
   the noise (``WGHT 0``), which unlike SHELXL's default ``WGHT 0.1`` do not follow F_c and so
   leave the engine's damped weight refresh nothing to catch up with, and every riding hydrogen
   where SHELXL places it on the moved model (from a run with ``L.S. 0``): formfactory's riders
   keep their input geometry about their frame, SHELXL's are idealised every cycle;
3. SHELXL on ``rigid.ins`` with ``L.S. 0`` (``start``), with ``L.S. 30`` (``refined``) and with
   ``L.S. 30`` and the water as ``AFIX 9`` (``size``); their ``.res`` and ``.lst`` give the
   idealised start and the refined models that
   ``tests/refine/engine/refinement/test_rigid_groups.py`` compares with (copied by hand from
   the directory ``--work``).

Run from the repository:

    python tools/make_rigid_group_fixture.py --shelxl /path/to/shelxl
"""

import argparse
import re
import tempfile
from pathlib import Path

import numpy as np
from _fixture import noisy_fc2, reflections, run_shelxl

from formfactory.structure.shelx import read_shelx, write_hkl

ROOT = Path(__file__).resolve().parents[1] / "tests" / "data"
OUT = ROOT / "rigid"
SEED = 20261118
D_MIN = 0.9
RING = ["C4", "C3", "C2", "C1", "C11", "C12"]
#: the hydrogens of the third and fourth ring atom
RING_H = ["H2", "H1"]
WATER = ["O4", "H41", "H42"]


def _rotation(axis: np.ndarray, degrees: float) -> np.ndarray:
    axis = axis / np.linalg.norm(axis)
    k = np.array([[0, -axis[2], axis[1]], [axis[2], 0, -axis[0]], [-axis[1], axis[0], 0]])
    a = np.radians(degrees)
    return np.eye(3) + np.sin(a) * k + (1 - np.cos(a)) * k @ k


def _atom_lines(text: str, labels: list[str]) -> dict[str, list[str]]:
    """The lines of the atoms ``labels`` of an instruction text, continuation line included."""
    out: dict[str, list[str]] = {}
    lines = text.splitlines()
    for i, line in enumerate(lines):
        label = line.split()[0] if line.strip() and not line.startswith(" ") else ""
        if label in labels:
            out[label] = [line] + ([lines[i + 1]] if line.rstrip().endswith("=") else [])
    return out


def _moved(text: str) -> str:
    """``MORPHINE.ins`` with the two groups written as AFIX groups and moved off their sites."""
    structure = read_shelx(ROOT / "riders" / "MORPHINE.ins")
    labels = [a.label for a in structure.atoms]
    xyz = structure.frac @ structure.cell.matrix
    ring = [labels.index(a) for a in RING + RING_H]
    centre = xyz[ring[:6]].mean(0)
    xyz[ring] = (xyz[ring] - centre) @ _rotation(np.array([1.0, 2.0, 0.5]), 4.0).T + centre
    xyz[ring] += [0.04, -0.03, 0.035]
    water = [labels.index(a) for a in WATER]
    o = xyz[water[0]].copy()
    xyz[water] = (xyz[water] - o) @ _rotation(np.array([-0.3, 1.0, 1.0]), 12.0).T + o
    xyz[water] += [-0.03, 0.03, 0.025]
    frac = xyz @ structure.cell.inverse
    atoms = _atom_lines(text, RING + RING_H + WATER)

    def line(label: str) -> list[str]:
        first, *rest = atoms[label]
        tokens = first.split()
        x, y, z = frac[labels.index(label)]
        return [
            f"{tokens[0]:5s} {tokens[1]} {x:10.6f} {y:10.6f} {z:10.6f} " + " ".join(tokens[5:]),
            *rest,
        ]

    block = [
        "AFIX 66",
        *line(RING[0]),
        *line(RING[1]),
        *line(RING[2]),
        "AFIX 43",
        *line(RING_H[0]),
        "AFIX 65",
        *line(RING[3]),
        "AFIX 43",
        *line(RING_H[1]),
        "AFIX 65",
        *line(RING[4]),
        *line(RING[5]),
        "AFIX 0",
    ]
    water_block = ["AFIX 6", *(row for label in WATER for row in line(label)), "AFIX 0"]
    drop = {item for label in RING + RING_H + WATER for item in atoms[label]}
    first = next(row for row in text.splitlines() if row.split()[:1] and row.split()[0] in RING)
    out, skip_afix = [], False
    for row in text.splitlines():
        if row == first:
            out += block
        if row.startswith(f"{WATER[0]} "):
            out += water_block
            skip_afix = True
            continue
        if row in drop or (skip_afix and row.startswith("AFIX")):
            continue
        if row.startswith("AFIX") and out and out[-1].startswith("AFIX"):
            out[-1] = row
            continue
        if row.strip() == "" and skip_afix:
            skip_afix = False
        out.append(row)
    return "\n".join(out) + "\n"


def main() -> None:
    """Write the fixture files and run SHELXL on them."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shelxl", required=True)
    parser.add_argument("--work", help="directory that keeps the SHELXL runs (a temporary one)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    text = (ROOT / "riders" / "MORPHINE.ins").read_text()
    structure = read_shelx(ROOT / "riders" / "MORPHINE.ins")
    hkl = reflections(structure, D_MIN)
    riders = [
        a.label
        for a, z in zip(structure.atoms, structure.numbers, strict=True)
        if z == 1 and a.label not in WATER
    ]
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.work or tmp)
        work.mkdir(parents=True, exist_ok=True)
        write_hkl(work / "dummy.hkl", hkl, np.ones(len(hkl)), np.ones(len(hkl)))
        run_shelxl(args.shelxl, text, work / "dummy.hkl", "truth", work)
        write_hkl(OUT / "rigid.hkl", *noisy_fc2(work / "truth.fcf", SEED))
        text = re.sub(
            r"^WGHT .*$", "WGHT 0", text.replace("AFIX 143", "AFIX 147"), flags=re.MULTILINE
        )
        moved = _moved(text)
        run_shelxl(args.shelxl, moved, OUT / "rigid.hkl", "placed", work)
        placed = _atom_lines((work / "placed.res").read_text(), riders)
        for label in riders:
            old, new = _atom_lines(moved, riders)[label][0], placed[label][0].split()
            moved = moved.replace(old, " ".join(old.split()[:2] + new[2:5] + old.split()[5:]))
        (OUT / "rigid.ins").write_text(moved)
        for name, cycles, water in (("start", 0, 6), ("refined", 30, 6), ("size", 30, 9)):
            ins = moved.replace("L.S. 0", f"L.S. {cycles}\nMORE 3\nBOND").replace(
                "AFIX 6\n", f"AFIX {water}\n"
            )
            run_shelxl(args.shelxl, ins, OUT / "rigid.hkl", name, work)


if __name__ == "__main__":
    main()
