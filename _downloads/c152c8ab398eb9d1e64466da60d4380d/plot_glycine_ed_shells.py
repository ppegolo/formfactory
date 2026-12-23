"""Plot the kinematical glycine R1 by resolution shell."""

from itertools import pairwise

import gemmi
import matplotlib.pyplot as plt
import numpy as np

EDGES = [0.0, 0.3, 0.4, 0.5, 0.6, 0.7, 0.85]


def shell_r1(path: str) -> list[float]:
    """Return R1 (%) over all reflections of each sin(theta)/lambda shell."""
    block = gemmi.cif.read(path).sole_block()
    tags = ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma")
    cell = gemmi.UnitCell(*(gemmi.cif.as_number(block.find_value(f"_cell_{tag}")) for tag in tags))
    columns = ["index_h", "index_k", "index_l", "F_squared_meas", "F_calc"]
    rows = np.array([[float(value) for value in row] for row in block.find("_refln_", columns)])
    s = np.array([0.5 / cell.calculate_d(hkl.tolist()) for hkl in rows[:, :3].astype(int)])
    fo, fc = np.sqrt(np.clip(rows[:, 3], 0, None)), rows[:, 4]
    result = []
    for lo, hi in pairwise(EDGES):
        mask = (s >= lo) & (s < hi)
        total = fo[mask].sum()
        result.append(float(100 * np.abs(fo[mask] - fc[mask]).sum() / total) if total else np.nan)
    return result


def main() -> None:
    """Read the tutorial output and save the plot in the working directory."""
    x = np.arange(len(EDGES) - 1)
    for name, label, shift in (("iam.fcf", "spherical", -0.2), ("ml.fcf", "ML", 0.2)):
        plt.bar(x + shift, shell_r1(name), width=0.4, label=label)
    plt.xticks(x, [f"{lo}–{hi}" for lo, hi in pairwise(EDGES)])
    plt.xlabel("sin θ/λ (Å$^{-1}$)")
    plt.ylabel("$R_1$ (%)")
    plt.legend()
    plt.savefig("glycine-ed-shells.png", dpi=150)


if __name__ == "__main__":
    main()
