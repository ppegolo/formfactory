"""Plot the held-out R factors for the dynamical glycine refinements."""

import json
from pathlib import Path

import matplotlib.pyplot as plt


def main() -> None:
    """Read the tutorial output and save the plot in the working directory."""
    runs = {ff: json.loads(Path(f"runs/{ff}/result.json").read_text()) for ff in ("iam", "ml")}
    folds = {
        ff: [100 * fold["free"]["Robs"] for fold in run["folds"]["per_fold"].values()]
        for ff, run in runs.items()
    }
    for ff, run in runs.items():
        print(
            ff,
            f"R(obs) {100 * run['R1']:.2f}, held-out R {100 * run['R1_free']:.2f}, folds",
            [round(r, 2) for r in folds[ff]],
        )
    for k, pair in enumerate(zip(folds["iam"], folds["ml"], strict=True)):
        plt.plot([0, 1], pair, "o-", color="0.5")
        plt.annotate(f"fold {k}", (1.03, pair[1]), va="center")
    plt.xticks([0, 1], ["spherical", "ML"])
    plt.xlim(-0.3, 1.4)
    plt.ylabel("held-out R (%)")
    plt.savefig("glycine-dynamical-folds.png", dpi=150)


if __name__ == "__main__":
    main()
