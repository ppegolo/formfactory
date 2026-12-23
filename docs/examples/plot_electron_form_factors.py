"""
Electron form factors from X-ray form factors
=============================================

Atomic charges have a much larger effect on electron diffraction than on X-ray diffraction
at low angles. The carboxylate oxygen in L-alanine illustrates why.
"""

# %%
# X-rays probe the electron density. Electrons probe the electrostatic potential, which
# also depends on the nuclear charge :math:`Z`. The Mott–Bethe formula relates the two.
#
# .. math::
#
#    f_e(s) = \frac{m_e e^2}{8\pi\varepsilon_0 h^2}\,\frac{Z - f_x(s)}{s^2},
#    \qquad s = \frac{\sin\theta}{\lambda},
#
# Here :math:`m_e` and :math:`e` are the electron mass and elementary charge,
# :math:`\varepsilon_0` is the vacuum permittivity and :math:`h` is Planck's constant.
# The function below returns :math:`f_e` in Å.

import matplotlib.pyplot as plt
import numpy as np

import formfactory


def mott_bethe(z: np.ndarray, f_x: np.ndarray, s: np.ndarray) -> np.ndarray:
    """Electron form factors (Å) from X-ray ones, one column per atom of nuclear charge ``z``."""
    return 0.023934 * (z - f_x) / s[:, None] ** 2


# %%
# The alanine X-ray file has no electron scattering coefficients. We'll convert its
# spherical X-ray form factors and compare with the ML prediction from
# ``radiation="electron"``. Start above zero to avoid dividing by :math:`s^2 = 0`.

folder = formfactory.example_data("alanine")
structure = formfactory.load(folder / "ALA.res", folder / "ALA.hkl").structure
xray = formfactory.Settings.resolve(device="cpu", radiation="xray")
electron = formfactory.Settings.resolve(device="cpu", radiation="electron")
model = formfactory.load_density_model(xray.model, xray.device)

s = np.linspace(0.04, 0.64, 61)
q = np.zeros((len(s), 3))
q[:, 0] = 4 * np.pi * s
labels = [atom.label for atom in structure.atoms]
z = np.array([atom.atomic_number for atom in structure.atoms], dtype=float)

f_iam = formfactory.iam_form_factors(structure, anomalous=False)(q).real
f_ml = formfactory.expansion_form_factors(structure, model, q.max(), settings=xray)(q).real
e_iam = mott_bethe(z, f_iam, s)
e_ml = formfactory.expansion_form_factors(structure, model, q.max(), settings=electron)(q).real
i = labels.index("O1")
print(f"O1: ML electron form factor < 0 below s = {s[e_ml[:, i] < 0].max():.2f}")
print(f"largest |e_ML - Mott-Bethe(f_ML)|: {abs(e_ml - mott_bethe(z, f_ml, s)).max():.1e} Å")

# %%
# The printed maximum checks that the package's ML electron form factors agree
# with the Mott–Bethe transform of the X-ray values to numerical precision.
#
# The carboxylate oxygen O1 gains 0.3 electrons in the crystal. In the X-ray panel this is a
# small shift of a curve that starts at 8 electrons. In the electron panel the same 0.3 electrons
# enter :math:`Z - f_x`, which tends to zero at :math:`s = 0` for the neutral atom, so the ML curve
# drops away from the IAM curve at low angle and turns negative below :math:`s = 0.06`
# Å\ :sup:`-1`. An atom with more electrons than its nuclear charge repels the incident electrons
# at long range.

fig, axes = plt.subplots(1, 2, figsize=(9.0, 3.8))
axes[0].plot(s, f_iam[:, i], label="IAM")
axes[0].plot(s, f_ml[:, i], "--", label="ML")
axes[0].set(xlabel=r"$s$ (Å$^{-1}$)", ylabel=r"$f_x$ (electrons)", title="X-ray, O1")
axes[1].plot(s, e_iam[:, i], label="IAM")
axes[1].plot(s, e_ml[:, i], "--", label="ML")
axes[1].axhline(0.0, color="0.6", linewidth=0.8)
axes[1].set(xlabel=r"$s$ (Å$^{-1}$)", ylabel=r"$f_e$ (Å)", title="electron, O1")
axes[0].legend()
fig.tight_layout()
plt.show()

# %%
# The relative change of the form factor by the ML density,
# :math:`|f_\mathrm{ML}/f_\mathrm{IAM} - 1|`, for both radiations and three atoms. For X-rays the
# change stays below 6 % at all angles. At :math:`s = 0.4` Å\ :sup:`-1` the electron change is as
# small, between 0.3 and 1.4 %, but at :math:`s = 0.04` Å\ :sup:`-1` it reaches 33 % for N1, 92 %
# for C3 and 226 % for O1. The low-angle reflections of an electron data set are therefore the
# ones most sensitive to the charges of the atoms. The electron-diffraction tutorials in
# :doc:`/tutorials/index` refine glycine with these form factors.

fig, ax = plt.subplots(figsize=(6.0, 3.8))
for label, colour in zip(("O1", "C3", "N1"), ("C3", "C1", "C0"), strict=True):
    k = labels.index(label)
    ax.plot(s, 100 * abs(e_ml[:, k] / e_iam[:, k] - 1), color=colour, label=f"{label} electron")
    ax.plot(
        s,
        100 * abs(f_ml[:, k] / f_iam[:, k] - 1),
        color=colour,
        linestyle="--",
        label=f"{label} X-ray",
    )
ax.set(xlabel=r"$s$ (Å$^{-1}$)", ylabel="relative change by ML (%)", yscale="log")
ax.legend(ncols=2)
fig.tight_layout()

for label in ("O1", "C3", "N1"):
    k = labels.index(label)
    for at in (0.04, 0.4):
        j = abs(s - at).argmin()
        print(
            f"{label} at s = {s[j]:.2f}: X-ray {100 * abs(f_ml[j, k] / f_iam[j, k] - 1):5.1f} %, "
            f"electron {100 * abs(e_ml[j, k] / e_iam[j, k] - 1):6.1f} %"
        )
plt.show()
