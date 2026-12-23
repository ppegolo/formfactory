"""Compare the L-alanine free-hydrogen refinements from SHELXL and Olex2."""

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

# neutron X-H distances (Å) at 60 K, COD 7050084, sorted on each parent atom
neutron = {"N1": [1.0406, 1.0441, 1.0594], "C1": [1.0974], "C2": [1.0950, 1.0967, 1.1039]}


def xh_rms(res: str | Path) -> float:
    """Return the X–H rms difference (mÅ) from neutron distances, paired by parent."""
    lines = Path(res).read_text().replace("=\n", " ").splitlines()
    abc = np.array(next(line.split()[2:5] for line in lines if line.startswith("CELL")), float)
    atoms = {
        w[0]: np.array(w[2:5], float) * abc
        for w in map(str.split, lines)
        if len(w) > 6 and w[0][0] in "CHNO" and w[1].isdigit()
    }  # orthorhombic cell
    heavy = [label for label in atoms if label[0] != "H"]
    bonds = {}
    for label in (label for label in atoms if label[0] == "H"):
        d, parent = min((np.linalg.norm(atoms[label] - atoms[p]), p) for p in heavy)
        bonds.setdefault(parent, []).append(d)
    diff = [d - n for p in neutron for d, n in zip(sorted(bonds[p]), neutron[p], strict=True)]
    return float(1000 * np.sqrt(np.mean(np.square(diff))))


def r1(cif: str | Path) -> float:
    """Read the R factor on observed reflections from a refinement CIF."""
    with open(cif) as stream:
        return next(
            float(line.split()[1]) for line in stream if line.startswith("_refine_ls_R_factor_gt")
        )


def main() -> None:
    """Read the tutorial output and save the plot in the working directory."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--console", action="store_true", help="read the Olex2 console runs")
    args = parser.parse_args()
    olex2 = []
    for model in ("iam", "ml"):
        if args.console:
            run = Path(f"olex2_console_{model}")
            history = json.loads((run / "result.json").read_text())["history"]
            percentage = 100 * history[-1]["R1"]
        else:
            run = Path(f"olex2_{model}")
            percentage = 100 * r1(run / "ALA_free.cif")
        olex2.append((percentage, xh_rms(run / "ALA_free.res")))
    runs = {
        "SHELXL": [
            (100 * r1(f"{r}/ALA.cif"), xh_rms(f"{r}/ALA.res")) for r in ("iam_free", "ml_free")
        ],
        "Olex2": olex2,
    }
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5))
    for i, values in enumerate(runs.values()):
        for j, label in enumerate(("spherical", "ML")):
            for ax, value in zip(axes, values[j], strict=True):
                ax.bar(
                    i + 0.4 * j - 0.2,
                    value,
                    width=0.4,
                    color=f"C{j}",
                    label=label if i == 0 else None,
                )
    for ax, ylabel in zip(axes, ("$R_1$ (%)", "X–H rms from neutron (mÅ)"), strict=True):
        ax.set_xticks([0, 1], list(runs))
        ax.set_ylabel(ylabel)
    axes[0].legend()
    plt.tight_layout()
    plt.savefig("alanine-programs.png", dpi=150)


if __name__ == "__main__":
    main()
