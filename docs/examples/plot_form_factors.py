"""
Atomic form factors: IAM and ML
===============================

In the independent atom model (IAM), every oxygen atom scatters like a free, neutral oxygen.
A machine-learned (ML) density accounts for each atom's surroundings. We'll compare the two
predictions for L-alanine and see which atoms gain or lose electrons.
"""

# %%
# The package includes the model and reflections for L-alanine at 23 K (Mo K\ :math:`\alpha`,
# COD 1566428). The first run downloads and caches the density model.

import matplotlib.pyplot as plt
import numpy as np

import formfactory

folder = formfactory.example_data("alanine")
structure = formfactory.load(folder / "ALA.res", folder / "ALA.hkl").structure
settings = formfactory.Settings.resolve(device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)

# %%
# Each function returns one column per atom. We sample the real part along the
# Cartesian :math:`q_x` axis, with :math:`s = \sin\theta/\lambda = |q|/(4\pi)`.
# We omit anomalous dispersion. Build the ML expansion up to the largest
# :math:`|q|` in the sample.

q = np.zeros((41, 3))
q[:, 0] = np.linspace(0.0, 8.0, 41)
s = q[:, 0] / (4 * np.pi)
iam = formfactory.iam_form_factors(structure, anomalous=False)(q).real
ml = formfactory.expansion_form_factors(structure, model, 8.0, settings=settings)(q).real
labels = [atom.label for atom in structure.atoms]
print(labels)

# %%
# Alanine crystallises as a zwitterion, :math:`\mathrm{NH_3^+{-}CH(CH_3){-}COO^-}`. Four atoms
# stand for its chemical groups: the carboxylate oxygen O1 and carbon C3, the ammonium nitrogen N1
# and the methyl carbon C2. Each curve starts at the number of electrons of the atom and falls off
# with :math:`s`. On this scale the IAM (solid) and ML (dashed) curves lie almost on top of each
# other: the spherical atom accounts for nearly all of the scattering.

fig, ax = plt.subplots(figsize=(6.0, 4.0))
for label, colour in zip(("O1", "N1", "C3", "C2"), ("C3", "C0", "C1", "C2"), strict=True):
    i = labels.index(label)
    ax.plot(s, iam[:, i], color=colour, label=f"{label} IAM")
    ax.plot(s, ml[:, i], color=colour, linestyle="--", label=f"{label} ML")
ax.set(xlabel=r"$s = \sin\theta/\lambda$ (Å$^{-1}$)", ylabel="$f$ (electrons)")
ax.legend(ncols=2)
fig.tight_layout()
plt.show()

# %%
# The difference :math:`f_\mathrm{ML} - f_\mathrm{IAM}` is the part that a spherical neutral atom
# cannot describe. Its value at :math:`s = 0` is the number of electrons the atom gains (positive)
# or loses (negative) in the crystal, since a form factor at :math:`s = 0` counts the electrons of
# the atom.

fig, ax = plt.subplots(figsize=(6.0, 4.0))
for label, colour in zip(
    ("O1", "N1", "C3", "C2", "H1"), ("C3", "C0", "C1", "C2", "C4"), strict=True
):
    i = labels.index(label)
    ax.plot(s, ml[:, i] - iam[:, i], color=colour, label=label)
ax.axhline(0.0, color="0.6", linewidth=0.8)
ax.set(
    xlabel=r"$s = \sin\theta/\lambda$ (Å$^{-1}$)",
    ylabel=r"$f_\mathrm{ML} - f_\mathrm{IAM}$ (electrons)",
)
ax.legend()
fig.tight_layout()
plt.show()

# %%
# The charges of the zwitterion appear at :math:`s = 0` without being given to the model. Each
# carboxylate oxygen gains about 0.3 electrons and the carboxyl carbon C3 loses 0.16, so the
# :math:`\mathrm{COO}` group carries 0.42 extra electrons; each ammonium hydrogen loses 0.13, and
# the :math:`\mathrm{NH_3}` group as a whole 0.36. The molecule stays neutral within 0.01
# electrons.
#
# In this sample, the differences above :math:`s = 0.5` Å\ :sup:`-1` stay below
# 0.03 electrons. The spatially diffuse valence density contributes primarily at low
# angles, where the aspherical correction is largest. The difference for N1 peaks
# near :math:`s = 0.2` Å\ :sup:`-1`, even though the electron count rises by only
# 0.03 electrons. Its valence density has redistributed with little net charge transfer.
#
# For electron diffraction the low-angle differences, and the net charges above all, are amplified
# by the :math:`1/s^2` of the Mott–Bethe formula: see
# :doc:`/examples/plot_electron_form_factors` and the electron-diffraction tutorials in
# :doc:`/tutorials/index`.

print("atom    f_IAM(0)   f_ML(0)   f_ML(0) - f_IAM(0)")
for i, label in enumerate(labels):
    print(f"{label:<6} {iam[0, i]:9.3f} {ml[0, i]:9.3f} {ml[0, i] - iam[0, i]:12.3f}")
groups = {"COO": ("O1", "O2", "C3"), "NH3": ("N1", "H1", "H2", "H3")}
for name, members in groups.items():
    gain = sum(ml[0, labels.index(m)] - iam[0, labels.index(m)] for m in members)
    print(f"{name}: {gain:+.2f} electrons")
print(f"molecule: {(ml[0] - iam[0]).sum():+.3f} electrons")
high = s > 0.5
print(f"largest |f_ML - f_IAM| beyond s = 0.5: {abs(ml[high] - iam[high]).max():.3f} electrons")
