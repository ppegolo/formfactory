"""X-H bond lengths of refined L-alanine models next to the neutron values.

Hydrogens are paired per parent atom: the X-H lengths of the model and of the neutron structure on
the same parent are sorted and matched in order (methyl and ammonium hydrogens are permutable).

    python xh_lengths.py NEUTRON.cif OUT.json NAME=FILE.res [NAME=FILE.res ...]
"""

import itertools
import json
import re
import sys

import gemmi
import numpy as np


def read_res(path: str) -> tuple[gemmi.UnitCell, list[tuple[str, str, np.ndarray]]]:
    """Cell and (label, element, fractional position) of the atoms of a SHELX ``.res``."""
    text = re.sub(r"=\s*\n\s*", " ", open(path).read())
    sfac, sites, cell, atoms = [], [], None, False
    for line in text.splitlines():
        tokens = line.split("!")[0].split()
        if not tokens:
            continue
        key = tokens[0].upper()
        if key == "CELL":
            cell = gemmi.UnitCell(*(float(x) for x in tokens[2:8]))
        elif key == "SFAC":
            sfac += tokens[1:]
        elif key == "FVAR":
            atoms = True
        elif key == "HKLF":
            break
        elif atoms and len(tokens) >= 5 and tokens[1].isdigit() and key not in ("AFIX", "PART"):
            sites.append((tokens[0], sfac[int(tokens[1]) - 1].upper(), np.array([float(x) for x in tokens[2:5]])))
    return cell, sites


def read_sites(path: str) -> tuple[gemmi.UnitCell, list[tuple[str, str, np.ndarray]]]:
    """Cell and (label, element, fractional position) of the atoms of a CIF or a SHELX ``.res``."""
    if not path.endswith(".cif"):
        return read_res(path)
    small = gemmi.read_small_structure(path)
    return small.cell, [(s.label, s.element.name, np.array([s.fract.x, s.fract.y, s.fract.z])) for s in small.sites]


def distance(cell: gemmi.UnitCell, a: np.ndarray, b: np.ndarray) -> float:
    """Shortest distance (A) between two fractional positions, periodic images included."""
    images = np.array(list(itertools.product((-1, 0, 1), repeat=3)), float)
    d = a - b
    d -= np.round(d)
    return float(np.linalg.norm((d + images) @ np.array(cell.orth.mat.tolist()).T, axis=1).min())


def xh_by_parent(path: str, neutron: str) -> dict[str, tuple[str, list[tuple[float, str]]]]:
    """Per heavy atom, keyed by the label of the neutron atom at its position: its own label and
    its X-H lengths (A) with the hydrogen labels, sorted by length."""
    cell, sites = read_sites(path)
    ref_cell, ref_sites = read_sites(neutron)
    heavy = [site for site in sites if site[1] != "H"]
    ref_heavy = [site for site in ref_sites if site[1] != "H"]
    parents: dict[str, tuple[str, list[tuple[float, str]]]] = {}
    for name, element, frac in sites:
        if element != "H":
            continue
        length, label, position, parent_element = min(
            (distance(cell, frac, other), label, other, el) for label, el, other in heavy)
        _, key = min((distance(ref_cell, position, ref_position), ref_label)
                     for ref_label, el, ref_position in ref_heavy if el == parent_element)
        parents.setdefault(key, (label, []))[1].append((length, name))
    return {key: (label, sorted(pairs)) for key, (label, pairs) in parents.items()}


def main(neutron: str, out: str, *models: str) -> None:
    """Write the X-H lengths of the models (NAME=FILE) beside the neutron ones, paired per parent atom."""
    ref = xh_by_parent(neutron, neutron)
    by_model = {name: xh_by_parent(path, neutron) for name, path in (m.split("=") for m in models)}
    first = next(iter(by_model.values()))
    rows = []
    for key, (parent, pairs) in sorted(first.items(), key=lambda item: int(re.sub(r"\D", "", item[1][1][0][1]))):
        for rank, (_, hydrogen) in enumerate(pairs):
            row = {"h": hydrogen, "parent": parent, "neutron": ref[key][1][rank][0]}
            row.update({name: parents[key][1][rank][0] for name, parents in by_model.items()})
            rows.append(row)
    rows.sort(key=lambda row: int(re.sub(r"\D", "", row["h"])))
    json.dump(rows, open(out, "w"), indent=1)


if __name__ == "__main__":
    main(*sys.argv[1:])
