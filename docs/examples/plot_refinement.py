"""
Refining L-alanine with spherical and ML form factors
=====================================================

How far do the hydrogen atoms move when we switch from spherical atoms to machine-learned
(ML) form factors? We'll compare the X–H distances with neutron measurements and check
how well each model fits the X-ray data.
"""

# %%
# Use the :doc:`experimental refinement engine </guides/engine>` with
# ``--free-h ordered`` so the hydrogen positions can change. In the ML run,
# the engine updates the form factors between rounds. Each run saves its fit
# statistics in a separate ``result.json``.

import json
import subprocess
import sys
import tempfile
from pathlib import Path

import chemiscope
import matplotlib.pyplot as plt
import numpy as np
from ase import Atoms

import formfactory

folder = formfactory.example_data("alanine")
out = Path(tempfile.mkdtemp())
summaries = {}
for ff in ("iam", "ml"):
    subprocess.run(
        [
            sys.executable,
            "-m",
            "formfactory",
            "refine",
            "kinematical",
            str(folder / "ALA.res"),
            str(folder / "ALA.hkl"),
            str(out / ff),
            "--ff",
            ff,
            "--free-h",
            "ordered",
            "--device",
            "cpu",
        ],
        check=True,
        capture_output=True,
    )
    summaries[ff] = json.loads((out / ff / "result.json").read_text())

print(*sorted(p.name for p in (out / "ml").iterdir()), sep="\n")
print(f"{'form factors':<13} {'R1 (%)':>7} {'wR2 (%)':>8} {'GooF':>6}")
for ff, summary in summaries.items():
    print(f"{ff:<13} {100 * summary['R1']:7.2f} {100 * summary['wR2']:8.2f} {summary['goof']:6.2f}")
for h in summaries["ml"]["har_iterations"]:
    print(f"HAR round {h['iteration']}: R1 {100 * h['R1']:.2f} %, largest shift {h['shift']:.4f} Å")

# %%
# With ML form factors :math:`R_1` falls from 2.62 to 1.97 % and :math:`wR_2` from 6.96 to 5.27 %.
# The HAR loop of the ML run converges in five rounds, with the largest coordinate shift falling
# from 0.15 Å in the first round, when the hydrogens move away from their riding positions, to
# 0.0002 Å in the last.
#
# ``result.json`` also lists :math:`R_1` in ten resolution shells of equal size. The gain is
# largest at low angle, where the valence electrons scatter: in the lowest shell
# (:math:`d > 1` Å) :math:`R_1` falls from 2.82 to 1.28 %, while in the three highest shells the
# two runs are within 0.25 percentage points. This is the dependence on angle of
# :math:`f_\mathrm{ML} - f_\mathrm{IAM}` in :doc:`/examples/plot_form_factors`.

fig, ax = plt.subplots(figsize=(6.0, 3.6))
for ff, label in (("iam", "spherical atoms"), ("ml", "ML")):
    shells = summaries[ff]["shells"]
    centre = [0.5 / shell["d_min"] + 0.5 / shell["d_max"] for shell in shells]
    ax.plot(centre, [100 * shell["R1"] for shell in shells], "o-", label=label)
ax.set(xlabel=r"$1/d$ (Å$^{-1}$), shell centre", ylabel="$R_1$ (%)", ylim=(0, None))
ax.legend()
fig.tight_layout()
for ff in summaries:
    shells = summaries[ff]["shells"]
    print(ff, " ".join(f"{100 * shell['R1']:.2f}" for shell in shells))
plt.show()

# %%
# ``geometry.json`` lists the bonds, angles and hydrogen bonds of the refined model with their
# standard uncertainties. The X–H bonds show the best-known effect of aspherical form factors.
# A spherical hydrogen atom is centred on its single electron, which the bond pulls towards the
# parent atom, so its refined position is too close to the parent. The neutron structure of
# L-alanine at 60 K (COD entry 7050084) gives the positions of the nuclei as a reference. With
# spherical atoms the X–H bonds are 0.10 to 0.16 Å shorter than the neutron ones (129 mÅ rms);
# with ML form factors they lie within 0.03 Å of them (17 mÅ rms).

neutron = {"N1": [1.0406, 1.0441, 1.0594], "C1": [1.0974], "C2": [1.0950, 1.0967, 1.1039]}
reference = np.concatenate(list(neutron.values()))
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.plot(reference, "k_", markersize=14, label="neutron (60 K)")
for ff, label, marker in (("iam", "spherical atoms", "o"), ("ml", "ML", "s")):
    geometry = json.loads((out / ff / "geometry.json").read_text())
    lengths = {parent: [] for parent in neutron}
    for bond in geometry["bonds"]:
        if bond["atom2"].startswith("H") and bond["atom1"] in neutron:
            lengths[bond["atom1"]].append(bond["d"])
    x_h = np.concatenate([sorted(lengths[parent]) for parent in neutron])
    ax.plot(x_h, marker, label=label)
    diff = 1000 * (x_h - reference)
    print(
        f"{ff}: X-H minus neutron from {diff.min():+.0f} to {diff.max():+.0f} mÅ, "
        f"rms {np.sqrt(np.mean(diff**2)):.0f} mÅ"
    )
ax.set_xticks(range(7), ["N1–H", "N1–H", "N1–H", "C1–H", "C2–H", "C2–H", "C2–H"])
ax.set(ylabel="X–H (Å)")
ax.legend()
fig.tight_layout()
plt.show()

# %%
# ``refined.npz`` contains fractional coordinates and Cartesian displacement tensors
# :math:`U` in Å\ :sup:`2`. Drag to rotate the refined ML structure. The ellipsoid
# semiaxes show three times the root-mean-square displacements along the principal
# axes. At 23 K these displacements are below 0.1 Å for carbon, nitrogen and oxygen.

refined = np.load(out / "ml" / "refined.npz")
structure = formfactory.load(folder / "ALA.res").structure
atoms = Atoms(
    [atom.element for atom in structure.atoms],
    positions=refined["frac"] @ structure.cell.matrix,
    cell=structure.cell.matrix,
    pbc=True,
)
atoms.arrays["adp"] = refined["u"].reshape(len(atoms), 9)
heavy = [i for i, atom in enumerate(structure.atoms) if atom.element != "H"]
rms = np.sqrt(np.linalg.eigvalsh(refined["u"][heavy])).max()
print(f"largest root-mean-square displacement of C, N, O: {rms:.3f} Å")
chemiscope.show(
    [atoms],
    shapes={"adp": chemiscope.ase_tensors_to_ellipsoids([atoms], "adp", scale=3.0)},
    mode="structure",
    settings=chemiscope.quick_settings(
        periodic=True, structure_settings={"shape": ["adp"], "atoms": False, "bonds": True}
    ),
)

# %%
# ``refined.cif`` is the model for publication: cell, atoms with displacement parameters and the
# geometry loops. The first lines:

print(*(out / "ml" / "refined.cif").read_text().splitlines()[:12], sep="\n")
