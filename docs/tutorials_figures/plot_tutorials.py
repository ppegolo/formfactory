"""Draw the figures of the refinement tutorials from the result files next to this script.

    python plot_tutorials.py [OUT_DIR]

Reads ``results/*.json`` and writes one SVG per example into ``docs/src/tutorials`` (or OUT_DIR). The
background is transparent and the colours are mid-tones, so the figures read on light and dark pages.
"""

import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

HERE = Path(__file__).resolve().parent
IAM, ML, REF = "#3987e5", "#eb6834", "#8a8a85"
INK = "#7d7c78"
plt.rcParams.update({
    "svg.fonttype": "none", "font.size": 9, "axes.edgecolor": INK, "axes.labelcolor": INK,
    "xtick.color": INK, "ytick.color": INK, "text.color": INK, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.color": INK, "grid.alpha": 0.2,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "legend.frameon": False,
    "figure.facecolor": "none", "axes.facecolor": "none", "savefig.transparent": True,
})
LABEL = {"iam": "spherical (IAM)", "ml": "ML"}


def load(name: str) -> object:
    return json.loads((HERE / "results" / name).read_text())


def legend(ax) -> None:
    """Legend of the two form-factor models above the axes."""
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, label=LABEL[k]) for k, c in (("iam", IAM), ("ml", ML))]
    ax.legend(handles=handles, ncol=2, loc="lower center", bbox_to_anchor=(0.5, 1.0))


def alanine_xh(out: Path) -> None:
    rows = load("alanine_xh.json")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    x = np.arange(len(rows))
    ax.scatter(x, [r["neutron"] for r in rows], marker="_", s=420, color=REF, lw=2.2, label="neutron", zorder=2)
    ax.scatter(x - 0.08, [r["shelxl_iam"] for r in rows], s=28, color=IAM, zorder=3)
    ax.scatter(x + 0.08, [r["shelxl_ml"] for r in rows], s=28, color=ML, zorder=3)
    ax.set_xticks(x, [f'{r["h"]}\n({r["parent"]})' for r in rows])
    ax.set_ylabel("X–H bond length (Å)")
    handles = [plt.Line2D([], [], marker="_", ls="", color=REF, ms=12, mew=2.2, label="neutron (60 K)"),
               *(plt.Line2D([], [], marker="o", ls="", color=c, label=LABEL[k]) for k, c in (("iam", IAM), ("ml", ML)))]
    ax.legend(handles=handles, ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0))
    fig.tight_layout()
    fig.savefig(out / "alanine-xh.svg")


def alanine_programs(out: Path) -> None:
    res = load("alanine_programs.json")
    fig, axes = plt.subplots(1, 2, figsize=(6.2, 2.8))
    x = np.arange(2)
    for ax, key, unit, fmt in zip(axes, ("R1", "xh_rms_mA"), ("R1 (%)", "X–H rms against neutron (mÅ)"),
                                  ("{:.2f}", "{:.0f}")):
        for j, (ff, c) in enumerate((("iam", IAM), ("ml", ML))):
            vals = [res[p][ff][key] for p in ("shelxl", "olex2")]
            bars = ax.bar(x + (j - 0.5) * 0.36, vals, 0.34, color=c)
            for b, v in zip(bars, vals):
                ax.text(b.get_x() + b.get_width() / 2, v, fmt.format(v), ha="center", va="bottom", fontsize=8)
        ax.set_xticks(x, ["SHELXL", "Olex2"])
        ax.set_ylabel(unit)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.1)
    legend(axes[0])
    fig.tight_layout()
    fig.savefig(out / "alanine-programs.svg")


def glycine_shells(out: Path) -> None:
    shells = load("glycine_ed_shells.json")
    fig, ax = plt.subplots(figsize=(6.2, 3.0))
    n = len(shells["iam"])
    x = np.arange(n)
    for j, (ff, c) in enumerate((("iam", IAM), ("ml", ML))):
        ax.bar(x + (j - 0.5) * 0.38, [s["R1"] for s in shells[ff]], 0.36, color=c)
    ax.set_xticks(x, [f'{s["s_lo"]:.1f}–{s["s_hi"]:.2f}' for s in shells["iam"]])
    ax.set_xlabel("sin θ/λ shell (Å$^{-1}$)")
    ax.set_ylabel("R1 of the shell (%)")
    legend(ax)
    fig.tight_layout()
    fig.savefig(out / "glycine-ed-shells.svg")


def dynamical(out: Path) -> None:
    res = load("glycine_dynamical.json")
    fig, ax = plt.subplots(figsize=(4.8, 3.0))
    folds = np.arange(len(res["iam"]))
    for i in range(len(folds)):
        ax.plot([folds[i]] * 2, [res["iam"][i], res["ml"][i]], color=INK, alpha=0.5, lw=1)
    ax.scatter(folds, res["iam"], color=IAM, s=30, zorder=3)
    ax.scatter(folds, res["ml"], color=ML, s=30, zorder=3)
    ax.set_xticks(folds)
    ax.set_xlabel("held-out fold")
    ax.set_ylabel("held-out R (%)")
    legend(ax)
    fig.tight_layout()
    fig.savefig(out / "glycine-dynamical-folds.svg")


if __name__ == "__main__":
    target = Path(sys.argv[1]) if len(sys.argv) > 1 else HERE.parent / "src" / "tutorials"
    target.mkdir(parents=True, exist_ok=True)
    for draw in (alanine_xh, alanine_programs, glycine_shells, dynamical):
        draw(target)
