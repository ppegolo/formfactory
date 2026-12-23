"""Plot L-alanine X–H distances from the SHELXL tutorial."""

import matplotlib.pyplot as plt
import numpy as np

import formfactory

# neutron X-H distances (Å) at 60 K, COD 7050084, sorted on each parent atom
neutron = {"N1": [1.0406, 1.0441, 1.0594], "C1": [1.0974], "C2": [1.0950, 1.0967, 1.1039]}


def xh(run: str) -> np.ndarray:
    """X-H distances of a run, sorted on each parent atom like the neutron ones."""
    structure = formfactory.load(f"{run}/ALA.res", f"{run}/ALA.hkl").structure
    labels = [atom.label for atom in structure.atoms]
    found = []
    for parent in neutron:
        vectors = (structure.frac - structure.frac[labels.index(parent)]) @ structure.cell.matrix
        lengths = np.linalg.norm(vectors, axis=1)
        found += sorted(lengths[(structure.numbers == 1) & (lengths < 1.3)])
    return np.array(found)


def main() -> None:
    """Read the tutorial output and save the plot in the working directory."""
    reference = np.concatenate(list(neutron.values()))
    x = np.arange(len(reference))
    plt.scatter(x, reference, marker="_", s=400, color="k", label="neutron")
    for run, label, shift in (("iam_free", "spherical", -0.1), ("ml_free", "ML", 0.1)):
        lengths = xh(run)
        rms = 1000 * np.sqrt(np.mean((lengths - reference) ** 2))
        plt.scatter(x + shift, lengths, label=f"{label}, rms {rms:.0f} mÅ")
    plt.xticks(x, [parent for parent, values in neutron.items() for _ in values])
    plt.ylabel("X–H bond length (Å)")
    plt.legend(loc="lower right")
    plt.savefig("alanine-xh.png", dpi=150)


if __name__ == "__main__":
    main()
