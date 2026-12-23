"""
Writing and reading the tables
==============================

Write a SHELXL correction table and an Olex2 atomic form-factor table for L-alanine.
Read both files back into NumPy arrays to see what the two programs receive.
"""

# %%
# Work on a copy because ``make_fab`` edits the SHELXL instructions.

import shutil
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

import formfactory

folder = formfactory.example_data("alanine")
out = Path(tempfile.mkdtemp())
shutil.copy(folder / "ALA.res", out / "alanine.ins")
shutil.copy(folder / "ALA.hkl", out / "alanine.hkl")
experiment = formfactory.load(out / "alanine.ins")
structure, data = experiment.structure, experiment.require_data()
settings = formfactory.Settings.resolve(out / "alanine.ins", device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)
print(f"{len(structure.atoms)} atoms, {len(data.hkl)} reflections")

# %%
# ``make_fab`` writes ``alanine.fab`` and adds ``ABIN`` to ``alanine.ins``.
# SHELXL then reads one complex correction per reflection from ``alanine.fab``.

formfactory.make_fab(out / "alanine.ins", settings, model=model)
print(*(out / "alanine.fab").read_text().splitlines()[:6], sep="\n")

# %%
# Each line is ``h k l A B``, the real and imaginary part of
# :math:`F_\mathrm{ML} - F_\mathrm{IAM}` in electrons. ``numpy.loadtxt`` reads the file back into
# the indices and the complex values.

table = np.loadtxt(out / "alanine.fab")
hkl, f = table[:, :3].astype(int), table[:, 3] + 1j * table[:, 4]
peak = abs(f).argmax()
print(f"{len(hkl)} lines, largest |A + iB| = {abs(f[peak]):.2f} electrons at {hkl[peak].tolist()}")

# %%
# Valence electrons scatter at low angles, where the correction is largest.
# The median :math:`|\Delta F|` is 0.75 electrons
# below :math:`s = 0.3` Å\ :sup:`-1` and 0.05 electrons beyond :math:`s = 0.5` Å\ :sup:`-1`, where
# 2128 of the 2404 reflections of this data set lie and the spherical atoms describe the
# scattering almost entirely.

s = np.linalg.norm(structure.cell.q(hkl), axis=1) / (4 * np.pi)
fig, ax = plt.subplots(figsize=(6.0, 3.6))
ax.plot(s, abs(f), ".", markersize=3)
ax.set(
    xlabel=r"$s = \sin\theta/\lambda$ (Å$^{-1}$)",
    ylabel=r"$|F_\mathrm{ML} - F_\mathrm{IAM}|$ (electrons)",
    yscale="log",
)
fig.tight_layout()
for lo, hi in ((0.0, 0.3), (0.3, 0.5), (0.5, 1.1)):
    band = (s >= lo) & (s < hi)
    print(
        f"s in [{lo}, {hi}): {band.sum():4d} reflections, "
        f"median |dF| = {np.median(abs(f[band])):.3f} electrons"
    )
plt.show()

# %%
# Each row of the Olex2 ``.tsc`` gives atomic form factors at one symmetry image of
# a measured index. See :doc:`/reference/tables` for the two file formats.

formfactory.write_ml_tsc(
    out / "alanine.tsc", structure, data.hkl, model, settings=settings, title="alanine"
)
header, _, body = (out / "alanine.tsc").read_text().partition("DATA:")
print(header + "DATA:")
for line in body.strip().splitlines()[:2]:
    print(line[:96] + " ...")

# %%
# Each data row starts with ``h k l``, followed by one ``real,imaginary`` pair per atom
# in ``SCATTERERS`` order. Olex2 reorders riding hydrogens in these ``AFIX 137`` groups.
# To match that order, formfactory swaps labels H2 and H3 in the ammonium group and
# H6 and H7 in the methyl group. Both pairs appear in ``TITLE``.

labels = header.split("SCATTERERS:")[1].split()
rows = [line.split() for line in body.strip().splitlines()]
hkl_t = np.array([[int(x) for x in row[:3]] for row in rows])
values = np.array([[complex(*map(float, pair.split(","))) for pair in row[3:]] for row in rows])
print(f"indices {hkl_t.shape}, form factors {values.shape} (reflections x atoms)")

# %%
# At the lowest angle, (0 -2 0) with :math:`s = 0.08` Å\ :sup:`-1`, the ML form factors
# differ from the spherical values by about +0.3 electrons for the carboxylate oxygens
# and −0.12 to −0.14 for the ammonium hydrogens. The imaginary parts reach 0.06
# electrons. For spherical atoms without dispersion, they would be zero.

row = np.linalg.norm(structure.cell.q(hkl_t), axis=1).argmin()
iam = formfactory.iam_form_factors(structure, anomalous=False)(structure.cell.q(hkl_t[row]))[0]
order = [atom.label for atom in structure.atoms]
print(f"form factors at {hkl_t[row].tolist()}, ML and ML - IAM:")
for label, value in zip(labels, values[row], strict=True):
    delta = value.real - iam[order.index(label)].real
    print(f"  {label:<4} {value.real:7.3f} {value.imag:+7.3f}i {delta:+7.3f}")
