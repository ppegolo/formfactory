"""Build the riding-hydrogen models ``tests/data/riders`` from structures of the COD.

Each model is the deposited structure of one COD entry (``MODELS``), written as a SHELXL
instruction file with its hydrogens riding on their parent atoms, in the order of the CIF:

- a parent with three hydrogens gets ``AFIX 137``, a carbon with two ``AFIX 23``, a nitrogen with
  two ``AFIX 93``, a water oxygen ``AFIX 3``, a hydroxyl ``AFIX 143``, a carbon with one hydrogen
  ``AFIX 13`` (three heavy neighbours) or ``AFIX 43`` (two), a nitrogen with one ``AFIX 43``;
- labels lose their parentheses (``C(1)`` becomes ``C1``);
- ``DISP`` cards hold the ``f'`` and ``f''`` of SHELXL at the wavelength of the entry, which
  SHELXL lists in the ``.cif`` of a run with ``ACTA``;
- SHELXL with ``L.S. 0`` on unit reflections to d = ``D_MIN`` places the hydrogens of each group
  from the deposited ones (its ``.res`` is the model).

Derived files: ``ALA_afix33.ins`` (``AFIX 137`` written ``AFIX 33``), ``ALA_reversed.ins`` (the
hydrogen lines of each group in reverse order), ``DLASP_free.ins`` (the deposited hydrogens free,
with their deposited U_iso), and ``ALA_olex2.res`` and ``GLY_olex2.res``, the files Olex2
(``olex2c``, ``olex2.refine``) saves after one cycle of ``ALA.ins`` and ``GLY.ins`` against their
F_c^2 from the SHELXL run above with Gaussian noise (seed ``SEED``).

The CIFs are read from ``--cif-dir`` and fetched there from https://www.crystallography.net when
missing. Run from the repository:

    python tools/make_rider_models.py --shelxl SHELXL --olex2-dir OLEX2_DIR --cif-dir DIR
"""

import argparse
import re
import sys
import tempfile
import urllib.request
from pathlib import Path

import gemmi
import numpy as np
from _fixture import dispersion, noisy_fc2, reflections, run_shelxl

from formfactory.structure.shelx import read_shelx, write_hkl

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "docs" / "acceptance"))
from olex2_loop import olex2c  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "tests" / "data" / "riders"
#: file name -> COD entry
MODELS = {"ALA": 1566428, "GLY": 2310002, "MORPHINE": 2100203, "DLASP": 4116704}
SEED = 20261124
D_MIN = 0.6
LATTICE = {"P": 1, "I": 2, "R": 3, "F": 4, "A": 5, "B": 6, "C": 7}


def _cif(cif_dir: Path, entry: int) -> Path:
    """The CIF of a COD entry, fetched into ``cif_dir`` when missing."""
    path = cif_dir / f"{entry}.cif"
    if not path.exists():
        cif_dir.mkdir(parents=True, exist_ok=True)
        with urllib.request.urlopen(f"https://www.crystallography.net/cod/{entry}.cif") as url:
            path.write_bytes(url.read())
    return path


def _label(site: gemmi.SmallStructure.Site) -> str:
    return re.sub(r"[()]", "", site.label)


def _symmetry(ops: gemmi.GroupOps, hm: str) -> list[str]:
    """``LATT`` and ``SYMM`` cards of a space group."""
    centric = ops.is_centrosymmetric()
    cards = [f"LATT {LATTICE[hm[0]] * (1 if centric else -1)}"]
    for op in ops.sym_ops[1:]:
        if op.det_rot() > 0 or not centric:
            cards.append(f"SYMM {op.triplet().upper()}")
    return cards


def _instructions(name: str, path: Path) -> tuple[str, dict[str, float]]:
    """The model of a CIF before SHELXL places the hydrogens, and the deposited U_iso of each H."""
    block = gemmi.cif.read_file(str(path)).sole_block()
    st = gemmi.read_small_structure(str(path))
    st.setup_cell_images()
    sites = list(st.sites)
    heavy = [s for s in sites if s.element.name != "H"]
    hydrogens = [s for s in sites if s.element.name == "H"]
    cart = {s.label: st.cell.orthogonalize(s.fract) for s in sites}

    def distance(a: gemmi.SmallStructure.Site, b: gemmi.SmallStructure.Site) -> float:
        return st.cell.find_nearest_image(cart[a.label], cart[b.label], gemmi.Asu.Any).dist()

    parent = {h.label: min(heavy, key=lambda a: distance(a, h)).label for h in hydrogens}
    bonded = {
        a.label: [
            b.label
            for b in heavy
            if b is not a and distance(a, b) < 1.15 * (a.element.covalent_r + b.element.covalent_r)
        ]
        for a in heavy
    }
    elements = list(dict.fromkeys(s.element.name for s in heavy)) + ["H"]
    n_ops = len(list(st.spacegroup.operations()))
    unit = [n_ops * sum(1 for s in sites if s.element.name == e) for e in elements]
    wavelength = float(block.find_value("_diffrn_radiation_wavelength").split("(")[0])
    cell = st.cell
    lines = [
        f'TITL {name} from COD {path.stem} in space group "{st.spacegroup.hm}"',
        f"CELL {wavelength:.5f} {cell.a:.4f} {cell.b:.4f} {cell.c:.4f} {cell.alpha:.3f} "
        f"{cell.beta:.3f} {cell.gamma:.3f}",
        f"ZERR {block.find_value('_cell_formula_units_Z')} 0 0 0 0 0 0",
        *_symmetry(st.spacegroup.operations(), st.spacegroup.hm),
        "SFAC " + " ".join(elements),
        "UNIT " + " ".join(str(u) for u in unit),
        "L.S. 0",
        "LIST 4",
        "FMAP 2",
        "PLAN 5",
        "WGHT 0.1",
        "FVAR 1.0",
    ]
    for atom in heavy:
        sfac = elements.index(atom.element.name) + 1
        x, y, z = atom.fract.x, atom.fract.y, atom.fract.z
        if atom.aniso.nonzero():
            u = atom.aniso
            lines += [
                f"{_label(atom):5s} {sfac} {x:10.6f} {y:10.6f} {z:10.6f} 11.00000 "
                f"{u.u11:8.5f} {u.u22:8.5f} =",
                f"    {u.u33:8.5f} {u.u23:8.5f} {u.u13:8.5f} {u.u12:8.5f}",
            ]
        else:
            lines.append(
                f"{_label(atom):5s} {sfac} {x:10.6f} {y:10.6f} {z:10.6f} 11.00000 {atom.u_iso:8.5f}"
            )
        riders = [h for h in hydrogens if parent[h.label] == atom.label]
        if not riders:
            continue
        n_heavy = len(bonded[atom.label])
        element = atom.element.name
        afix = {3: 137, 2: 23 if element == "C" else 93 if element == "N" else 3}.get(len(riders))
        if len(riders) == 1:
            afix = 143 if element == "O" else 13 if n_heavy == 3 else 43
        factor = -1.5 if afix in (137, 143, 3) else -1.2
        lines.append(f"AFIX {afix}")
        lines += [
            f"{_label(h):5s} {len(elements)} {h.fract.x:10.6f} {h.fract.y:10.6f} "
            f"{h.fract.z:10.6f} 11.00000 {factor:8.5f}"
            for h in riders
        ]
        lines.append("AFIX 0")
    lines += ["HKLF 4", "", "END", ""]
    return "\n".join(lines), {_label(h): h.u_iso for h in hydrogens}


def _placed(shelxl: str, text: str, work: Path, name: str) -> str:
    """SHELXL's ``.res`` of ``text`` with its ``DISP`` cards and ``L.S. 0`` on unit reflections."""
    (work / f"{name}_in.ins").write_text(text)
    hkl = reflections(read_shelx(work / f"{name}_in.ins"), D_MIN)
    write_hkl(work / f"{name}_unit.hkl", hkl, np.ones(len(hkl)), np.ones(len(hkl)))
    run_shelxl(
        shelxl,
        text.replace("L.S. 0", "L.S. 1\nACTA"),
        work / f"{name}_unit.hkl",
        f"{name}_disp",
        work,
    )
    cards = dispersion((work / f"{name}_disp.cif").read_text())
    text = text.replace("\nUNIT", "\n" + "\n".join(cards) + "\nUNIT", 1)
    run_shelxl(shelxl, text, work / f"{name}_unit.hkl", name, work)
    res = (work / f"{name}.res").read_text()
    rows = [
        r
        for r in res[: res.index("HKLF")].splitlines()
        if not r.strip().startswith((name, "created by"))
    ]
    rows = ["FVAR 1.0" if r.startswith("FVAR") else r for r in rows]
    return "\n".join(rows) + "\nHKLF 4\n\nEND\n"


def _reversed(text: str) -> str:
    """The hydrogen lines of each riding group in reverse order."""
    out, group = [], []
    for row in text.splitlines():
        if group and (row.startswith("AFIX") or not row.startswith("H")):
            out += group[::-1]
            group = []
        if (
            row.startswith("H")
            and out
            and out[-1].startswith("AFIX")
            and out[-1] != "AFIX 0"
            or group
        ):
            group.append(row)
            continue
        out.append(row)
    return "\n".join(out + group[::-1]) + "\n"


def _free(text: str, u_iso: dict[str, float]) -> str:
    """The model with every hydrogen free, at its deposited U_iso."""
    out = []
    for row in text.splitlines():
        if row.startswith("AFIX"):
            continue
        tokens = row.split()
        if tokens and tokens[0] in u_iso:
            row = " ".join(tokens[:6]) + f" {u_iso[tokens[0]]:8.5f}"
        out.append(row)
    return "\n".join(out) + "\n"


def _olex2_saved(olex2_dir: Path, model: str, name: str, work: Path) -> str:
    """The ``.res`` Olex2 saves after one cycle of ``model`` against its F_c^2 with noise."""
    folder = work / f"{name}_olex2"
    folder.mkdir(exist_ok=True)
    (folder / f"{name}.ins").write_text(model)
    write_hkl(folder / f"{name}.hkl", *noisy_fc2(work / f"{name}.fcf", SEED))
    olex2c(
        olex2_dir,
        [
            f"reap {folder / name}.ins",
            "spy.SetParam(snum.refinement.program, olex2.refine)",
            "refine 1",
        ],
        folder / "olex2.log",
    )
    return (folder / f"{name}.res").read_text()


def main() -> None:
    """Write the models and their variants."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--shelxl", required=True)
    parser.add_argument("--cif-dir", type=Path, required=True)
    parser.add_argument(
        "--olex2-dir", type=Path, required=True, help="the Olex2 installation that holds olex2c"
    )
    parser.add_argument("--work", help="directory that keeps the SHELXL runs (a temporary one)")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(args.work or tmp)
        work.mkdir(parents=True, exist_ok=True)
        for name, entry in MODELS.items():
            text, u_iso = _instructions(name, _cif(args.cif_dir, entry))
            model = _placed(args.shelxl, text, work, name)
            (OUT / f"{name}.ins").write_text(model)
            if name in ("ALA", "GLY"):
                saved = _olex2_saved(args.olex2_dir, model, name, work)
                (OUT / f"{name}_olex2.res").write_text(saved)
            if name == "ALA":
                (OUT / "ALA_afix33.ins").write_text(model.replace("AFIX 137", "AFIX 33"))
                (OUT / "ALA_reversed.ins").write_text(_reversed(model))
            if name == "DLASP":
                (OUT / "DLASP_free.ins").write_text(_free(model, u_iso))


if __name__ == "__main__":
    main()
