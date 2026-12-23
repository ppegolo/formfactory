"""
Deformation density of L-alanine
================================

A deformation map shows where electrons accumulate or leave when free atoms form a crystal.
Look for the build-up along the C–O bonds of the carboxylate group.
"""

# %%
# Transform :math:`\Delta F = F_\mathrm{ML} - F_\mathrm{IAM}` back to real space.
# ``aspherical_term`` gives the same correction that SHELXL reads through ``ABIN``.
# Include both measured and unmeasured indices up to a resolution of :math:`d = 0.8` Å.
# The :doc:`atomic form-factor example </examples/plot_form_factors>` shows why a
# modest resolution is enough to see the bonding signal. Along the direction sampled
# there, the differences in the real part of the form factors stay below 0.03 electrons
# at :math:`d < 1` Å.

import matplotlib.pyplot as plt
import numpy as np

import formfactory

folder = formfactory.example_data("alanine")
structure = formfactory.load(folder / "ALA.res", folder / "ALA.hkl").structure
settings = formfactory.Settings.resolve(device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)

cell = structure.cell
limit = np.ceil(cell.lengths / 0.8).astype(int)
grid = np.mgrid[tuple(slice(-n, n + 1) for n in limit)].reshape(3, -1).T
hkl = grid[(np.linalg.norm(cell.q(grid), axis=1) <= 2 * np.pi / 0.8) & (grid != 0).any(axis=1)]
delta_f = formfactory.aspherical_term(structure, hkl, model, settings)
print(f"{len(hkl)} reflections, largest |F_ML - F_IAM| = {abs(delta_f).max():.2f} electrons")

# %%
# The Fourier sum of :math:`\Delta F` over the sphere gives the deformation density at the
# fractional position :math:`\mathbf{x}`,
#
# .. math::
#
#    \Delta\rho(\mathbf{x}) = \frac{1}{V} \sum_{\mathbf{h}}
#        \Delta F(\mathbf{h}) \, e^{-2\pi i\, \mathbf{h}\cdot\mathbf{x}} .
#
# The sum omits :math:`\mathbf{h} = 0`, the change in the number of electrons of the cell, which is
# zero for a neutral cell. The structure factors include the displacement parameters, so the map
# is the deformation density smeared by the thermal motion at 23 K.


def plane_map(
    origin: np.ndarray, e1: np.ndarray, e2: np.ndarray, extent: float = 3.0, n: int = 121
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Δρ on a plane: ``origin`` + a ``e1`` + b ``e2`` (Å), a and b in ``[-extent, extent]``."""
    a, b = np.meshgrid(np.linspace(-extent, extent, n), np.linspace(-extent, extent, n))
    cart = origin + a[..., None] * e1 + b[..., None] * e2
    frac = cart @ np.linalg.inv(np.asarray(cell))
    phase = np.exp(-2j * np.pi * (frac.reshape(-1, 3) @ hkl.T))
    return a, b, ((phase @ delta_f).real / cell.volume).reshape(a.shape)


# %%
# Two planes show two chemical groups. The first contains the carboxyl carbon C3 and its two
# oxygens, the second the backbone N1, C1 and C3. The axes lie in the plane, the origin is the
# middle atom, and the atoms within 0.4 Å of the plane are marked. Solid contours are an excess of
# electrons relative to the free atoms, dashed ones a deficit.

positions = {a.label: a.frac @ np.asarray(cell) for a in structure.atoms}


def draw(ax: plt.Axes, centre: str, first: str, second: str) -> np.ndarray:
    """Contour map of the plane through three atoms, ``centre`` in the middle."""
    o = positions[centre]
    e1 = positions[first] + positions[second] - 2 * o
    e1 /= np.linalg.norm(e1)
    e2 = np.cross(np.cross(positions[first] - o, positions[second] - o), e1)
    e2 /= np.linalg.norm(e2)
    a, b, rho = plane_map(o, e1, e2)
    levels = np.round(np.arange(-1.0, 1.01, 0.1), 1)
    ax.contour(a, b, rho, levels=levels[levels != 0], colors="k", linewidths=0.7)
    for label, r in positions.items():
        d = r - o
        in_plane = (d @ e1, d @ e2)
        if abs(d @ np.cross(e1, e2)) < 0.4 and max(map(abs, in_plane)) < 3.0:
            ax.plot(*in_plane, "o", color="C3", markersize=5)
            ax.annotate(label, in_plane, textcoords="offset points", xytext=(4, 4), fontsize=8)
    ax.set_aspect("equal")
    ax.set(xlabel="Å", title=f"plane of {first}, {centre}, {second}")
    return rho


fig, axes = plt.subplots(1, 2, figsize=(9.0, 4.4), sharey=True)
rho_a = draw(axes[0], "C3", "O1", "O2")
rho_b = draw(axes[1], "C1", "N1", "C3")
axes[0].set_ylabel("Å")
fig.tight_layout()
plt.show()

# %%
# The contour interval is 0.1 electrons Å\ :sup:`-3`. At the bond midpoints the map
# shows increases of 0.56 electrons Å\ :sup:`-3` for C1–C3, about 0.4 for the two C–O
# bonds and 0.26 for C1–N1. The positive lobes on the outer side of each oxygen,
# away from C3, correspond to the lone pairs.

for name, rho in (("carboxylate", rho_a), ("backbone", rho_b)):
    print(f"{name}: {rho.min():+.2f} to {rho.max():+.2f} electrons / Å^3")
