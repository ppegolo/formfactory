"""R1 per sin(theta)/lambda shell of Olex2 .fcf files (LIST 6).

    python shell_r1.py OUT.json NAME=FILE.fcf [NAME=FILE.fcf ...]
"""

import json
import sys

import gemmi
import numpy as np

EDGES = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]


def shell_r1(fcf: str) -> list[dict]:
    """R1 over all reflections of each shell: edges, count and R1 (in %)."""
    block = gemmi.cif.read(fcf).sole_block()
    cell = gemmi.UnitCell(*(gemmi.cif.as_number(block.find_value(f"_cell_{t}")) for t in (
        "length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")))
    cols = ["_refln_index_h", "_refln_index_k", "_refln_index_l", "_refln_F_squared_meas", "_refln_F_calc"]
    rows = np.array([[float(v) for v in row] for row in block.find(cols)])
    s = np.array([0.5 / cell.calculate_d([int(h), int(k), int(ell)]) for h, k, ell in rows[:, :3]])
    fo, fc = np.sqrt(np.clip(rows[:, 3], 0, None)), rows[:, 4]
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        m = (s >= lo) & (s < hi)
        out.append({"s_lo": lo, "s_hi": hi, "n": int(m.sum()),
                    "R1": 100 * float(np.abs(fo[m] - fc[m]).sum() / fo[m].sum())})
    return out


if __name__ == "__main__":
    json.dump({name: shell_r1(path) for name, path in (a.split("=") for a in sys.argv[2:])},
              open(sys.argv[1], "w"), indent=1)
