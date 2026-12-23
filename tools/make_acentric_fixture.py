"""Build the acentric fixture ``tests/data/acentric`` from the L-alanine of ``tests/data/riders``.

Nothing here comes from measured data. ``ALA.ins`` (space group P2_12_12_1) is moved to Cu K-alpha
(``CELL 1.54178``), where SHELXL's dispersion of O, N and C is about five times its Mo K-alpha
value.

Steps (deterministic; the noise seed is ``SEED``):

1. SHELXL with ``ACTA`` (and so ``L.S. 1``) on the model without ``DISP`` cards; the ``f'`` and
   ``f''`` that its ``.cif`` lists become the ``DISP`` cards of the model;
2. SHELXL with ``L.S. 0`` and ``LIST 4`` on every reflection with d >= ``D_MIN`` and its Friedel
   opposite; its ``.res`` is ``acentric.ins`` (the riding hydrogens where SHELXL places them,
   ``LIST 6``) and its F_c^2 with Gaussian noise of standard deviation ``0.03 F_c^2 + 1`` is
   ``acentric.hkl``;
3. SHELXL with ``L.S. 0`` on ``acentric.ins`` and ``acentric.hkl`` writes ``acentric.fcf``
   (``LIST 6``: F_c and its phase, Friedel opposites merged and dispersion removed) and, with
   ``LIST 4``, ``acentric_list4.fcf`` (F_c^2 of h and -h apart, dispersion included).

Run from the repository:

    python tools/make_acentric_fixture.py --shelxl /path/to/shelxl
"""

import argparse
import re
import shutil
import tempfile
from pathlib import Path

import numpy as np
from _fixture import dispersion, noisy_fc2, reflections, run_shelxl

from formfactory.structure.shelx import read_shelx, write_hkl

ROOT = Path(__file__).resolve().parents[1] / "tests" / "data"
OUT = ROOT / "acentric"
SEED = 20261118
D_MIN = 1.0
DROP = ("DISP", "OMIT", "PLAN", "CONF", "BOND", "FMAP", "MORE", "WGHT", "REM", "LIST")


def _model(text: str) -> str:
    """``ALA.ins`` at Cu K-alpha without ``DISP`` cards."""
    rows = [r for r in text.splitlines() if not r.startswith(DROP)]
    rows = [re.sub(r"^CELL +\S+", "CELL 1.54178", r) for r in rows]
    rows = [r.replace("L.S. 0", "L.S. 0\nLIST 4") for r in rows]
    return "\n".join(rows) + "\n"


def main() -> None:
    """Write the fixture files."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shelxl", required=True)
    parser.add_argument("--work", help="directory that keeps the SHELXL runs (a temporary one)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    text = _model((ROOT / "riders" / "ALA.ins").read_text())
    hkl = reflections(read_shelx(ROOT / "riders" / "ALA.ins"), D_MIN)
    hkl = np.concatenate([hkl, -hkl])
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.work or tmp)
        work.mkdir(parents=True, exist_ok=True)
        write_hkl(work / "dummy.hkl", hkl, np.ones(len(hkl)), np.ones(len(hkl)))
        run_shelxl(
            args.shelxl,
            text.replace("L.S. 0", "L.S. 1\nACTA"),
            work / "dummy.hkl",
            "dispersion",
            work,
        )
        cards = dispersion((work / "dispersion.cif").read_text())
        text = text.replace("UNIT", "\n".join(cards) + "\nUNIT")
        run_shelxl(args.shelxl, text, work / "dummy.hkl", "truth", work)
        write_hkl(OUT / "acentric.hkl", *noisy_fc2(work / "truth.fcf", SEED))
        res = (work / "truth.res").read_text()
        ins = [
            r
            for r in res[: res.index("HKLF")].splitlines()
            if not r.startswith("WGHT") and not r.strip().startswith(("truth", "created"))
        ]
        ins = "\n".join(ins).replace("LIST 4", "LIST 6") + "\nHKLF 4\n\nEND\n"
        (OUT / "acentric.ins").write_text(ins)
        for name, code in (("acentric", 6), ("acentric_list4", 4)):
            run_shelxl(
                args.shelxl, ins.replace("LIST 6", f"LIST {code}"), OUT / "acentric.hkl", name, work
            )
            shutil.copy(work / f"{name}.fcf", OUT / f"{name}.fcf")


if __name__ == "__main__":
    main()
