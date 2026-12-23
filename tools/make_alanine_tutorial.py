"""Build the input of the alanine tutorials ``docs/tutorials_data/alanine`` from COD entry 1566428.

The entry (L-alanine at 23 K, Mo K-alpha; P. N. Ruth, R. Herbst-Irmer & D. Stalke, IUCrJ 9, 286
(2022)) embeds the SHELXL model and the reflections of its deposit (``_shelx_res_file``,
``_shelx_hkl_file``). The deposited model is an independent-atom refinement with free isotropic
hydrogens; the tutorials start from the riding-hydrogen model of the same data:

1. ``ALA.hkl`` is the deposited reflection file;
2. the deposited model with its hydrogens riding (``AFIX 137`` on N1 and C2, ``AFIX 13`` on C1,
   U_iso 1.5 and 1.2 times that of the parent), ``L.S. 10``, ``LIST 6`` and the weights SHELXL
   suggests at the end of the deposited model, is refined with SHELXL; the ``f'`` and ``f''`` that
   its ``.cif`` lists become ``DISP`` cards;
3. SHELXL refines the model again, with the weights it suggested in the previous run, until the
   suggested weights no longer change; the last ``.res`` is ``ALA.res``.

Run from the repository:

    python tools/make_alanine_tutorial.py --shelxl /path/to/shelxl --cif 1566428.cif
"""

import argparse
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import gemmi
from _fixture import dispersion

OUT = Path(__file__).resolve().parents[1] / "docs" / "tutorials_data" / "alanine"
#: AFIX code and U_iso factor of the hydrogens of each parent atom
RIDING = {"N1": (137, -1.5), "C1": (13, -1.2), "C2": (137, -1.5)}


def _riding(res: str) -> str:
    """The deposited instructions with riding hydrogens, ``L.S. 10``, ``LIST 6`` and its weights."""
    head, _, tail = res.partition("HKLF")
    weights = re.findall(r"^WGHT .*$", tail, re.MULTILINE)[-1]
    rows, parent = [], None
    for row in head.splitlines():
        tokens = row.split()
        if not tokens or row.startswith(" ") and not tokens[0][0].isalpha():
            rows.append(row)
            continue
        key = tokens[0].upper()
        if key in ("ALA", "IAM.RES", "CREATED") or row.startswith("    "):
            continue
        if key == "L.S.":
            row = "L.S. 10"
        elif key == "LIST":
            row = "LIST 6"
        elif key == "WGHT":
            row = weights
        elif key.startswith("H") and parent in RIDING and tokens[1] == "2":
            afix, factor = RIDING[parent]
            first = not rows[-1].startswith(("H", "AFIX"))
            rows += [f"AFIX {afix}"] if first else []
            row = " ".join(tokens[:6]) + f" {factor:.5f}"
        elif parent in RIDING and rows[-1].startswith("H"):
            rows.append("AFIX 0")
        if len(tokens) > 5 and tokens[1].isdigit() and not key.startswith("H"):
            parent = tokens[0]
        rows.append(row)
    return "\n".join(rows) + "\nHKLF 4\n\nEND\n"


def _shelxl(shelxl: str, ins: str, work: Path) -> str:
    """Run SHELXL on ``ins`` as ``ALA`` in ``work``; return its ``.res``."""
    (work / "ALA.ins").write_text(ins)
    subprocess.run([shelxl, "ALA"], cwd=work, check=True, capture_output=True)
    return (work / "ALA.res").read_text()


def _next(res: str) -> str:
    """The instructions of a ``.res`` for the next run, with the weights it suggests."""
    head, _, tail = res.partition("HKLF")
    weights = re.findall(r"^WGHT .*$", tail, re.MULTILINE)[-1]
    head = re.sub(r"^WGHT .*$", weights, head, count=1, flags=re.MULTILINE)
    return head + "HKLF 4\n\nEND\n"


def main() -> None:
    """Write ``ALA.hkl`` and ``ALA.res``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shelxl", required=True)
    parser.add_argument("--cif", type=Path, required=True, help="the CIF of COD entry 1566428")
    parser.add_argument("--work", help="directory that keeps the SHELXL runs (a temporary one)")
    args = parser.parse_args()
    block = gemmi.cif.read_file(str(args.cif)).sole_block()
    res, hkl = (
        block.find_value(f"_shelx_{k}_file").strip(";").strip("\n") + "\n" for k in ("res", "hkl")
    )
    (OUT / "ALA.hkl").write_text(hkl)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.work or tmp)
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy(OUT / "ALA.hkl", work / "ALA.hkl")
        ins = _riding(res)
        out = _shelxl(args.shelxl, ins, work)
        cards = dispersion((work / "ALA.cif").read_text())
        ins = _next(out).replace("\nUNIT", "\n" + "\n".join(cards) + "\nUNIT", 1)
        weights = None
        while True:
            out = _shelxl(args.shelxl, ins, work)
            suggested = re.findall(r"^WGHT .*$", out.partition("HKLF")[2], re.MULTILINE)[-1]
            if suggested == weights:
                break
            weights, ins = suggested, _next(out)
    (OUT / "ALA.res").write_text(out)


if __name__ == "__main__":
    main()
