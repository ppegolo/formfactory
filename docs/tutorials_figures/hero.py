"""Draw the three renders of the overview figure of the documentation homepage, on L-alanine.

    python hero.py [OUT_DIR]

Needs formfactory and pyvista. Computes Δρ = ρ_ML - ρ_IAM of the alanine example on a 3D grid around
the molecule of the asymmetric unit, as the Fourier sum of ``formfactory.aspherical_term`` to
d = 0.6 Å, and renders three images off screen with one camera:

- ``hero-model.png``: the ball-and-stick model;
- ``hero.png``: Δρ as isosurfaces at +0.25 (blue) and -0.15 (orange) electrons Å^-3 over the model;
- ``hero-atom.png``: the Hirshfeld share of the density of the carboxylate carbon,
  w ρ_ML with w = ρ_free / Σ ρ_free over the atoms of the crystal and ρ_ML = Σ ρ_free + Δρ, as
  isosurfaces at 0.12 and 0.5 electrons Å^-3 over the faded model.

Writes PNGs of the same size with a transparent background, cropped to the molecule, to
``docs/src/_static`` (or OUT_DIR). Takes a few minutes on a CPU.
"""

import sys
from pathlib import Path

import numpy as np
import pyvista as pv
from PIL import Image

import formfactory
from formfactory.formfactors.partition.atoms import free_atom_density

OUT = (
    Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).resolve().parents[1] / "src/_static"
)
D_MIN, STEP, LEVELS = 0.6, 0.1, (0.25, -0.15)
ISO = {0.25: "#1f8fd1", -0.15: "#f08a24"}
ATOM = {
    "C": ("#5a5d63", 0.26),
    "N": ("#6a5acd", 0.26),
    "O": ("#d9473c", 0.26),
    "H": ("#eeeeee", 0.15),
}
TARGET, SHARE_LEVELS = "C3", {0.12: 0.2, 0.5: 0.4}
BOHR = 0.529177
WIDTH, HEIGHT = 1100, 550

folder = formfactory.example_data("alanine")
structure = formfactory.load(folder / "ALA.res", folder / "ALA.hkl").structure
settings = formfactory.Settings.resolve(device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)
cell = structure.cell
limit = np.ceil(cell.lengths / D_MIN).astype(int)
grid = np.mgrid[tuple(slice(-n, n + 1) for n in limit)].reshape(3, -1).T
hkl = grid[(np.linalg.norm(cell.q(grid), axis=1) <= 2 * np.pi / D_MIN) & (grid != 0).any(axis=1)]
delta_f = formfactory.aspherical_term(structure, hkl, model, settings)

# Δρ on a box around the molecule.
xyz = np.array([a.frac @ np.asarray(cell) for a in structure.atoms])
elements = [a.label.rstrip("0123456789") for a in structure.atoms]
label = {a.label: i for i, a in enumerate(structure.atoms)}
volume = pv.ImageData(
    dimensions=np.ceil((np.ptp(xyz, 0) + 4.0) / STEP).astype(int),
    spacing=(STEP,) * 3,
    origin=xyz.min(0) - 2.0,
)
frac = volume.points @ np.linalg.inv(np.asarray(cell))
rho = (
    np.concatenate(
        [(np.exp(-2j * np.pi * f @ hkl.T) @ delta_f).real for f in np.array_split(frac, 400)]
    )
    / cell.volume
)
# Faded out beyond 1.45 Å from the atoms of the molecule to drop the neighbours.
near = np.linalg.norm(volume.points[:, None] - xyz[None], axis=-1).min(axis=1)
volume.point_data["rho"] = rho * np.clip((1.45 - near) / 0.3, 0, 1)

# The promolecule of the crystal on the box, from the atoms within 6 Å, and the target's share.
shifts = np.mgrid[-2:3, -2:3, -2:3].reshape(3, -1).T
promolecule = np.zeros(volume.n_points)
for atom, z in zip(structure.atoms, structure.numbers, strict=True):
    for rot, trans in structure.operations:
        for r in (rot @ atom.frac + trans + shifts) @ np.asarray(cell):
            if (np.abs(r - np.asarray(volume.center)) < np.ptp(xyz, 0) / 2 + 8.0).all():
                distance = np.linalg.norm(volume.points - r, axis=1)
                promolecule += free_atom_density(z, distance / BOHR) / BOHR**3
free = free_atom_density(
    structure.numbers[label[TARGET]],
    np.linalg.norm(volume.points - xyz[label[TARGET]], axis=1) / BOHR,
)
volume.point_data["share"] = free / BOHR**3 * (1 + rho / promolecule)


def scene(opacity: float = 1.0) -> pv.Plotter:
    """A plotter with the ball-and-stick model; ``opacity`` fades every atom but the target."""
    plotter = pv.Plotter(
        off_screen=True, window_size=(2 * WIDTH, 2 * HEIGHT), lighting="three lights"
    )
    for i, (r, e) in enumerate(zip(xyz, elements, strict=True)):
        colour, radius = ATOM[e]
        plotter.add_mesh(
            pv.Sphere(radius=radius, center=r, theta_resolution=48, phi_resolution=48),
            color=colour,
            opacity=1.0 if i == label[TARGET] else opacity,
            smooth_shading=True,
            specular=0.4,
            specular_power=30,
            ambient=0.15,
        )
    for i in range(len(xyz)):
        for j in range(i):
            bonded = 1.2 if "H" in (elements[i], elements[j]) else 1.7
            if np.linalg.norm(xyz[i] - xyz[j]) < bonded:
                plotter.add_mesh(
                    pv.Tube(pointa=xyz[i], pointb=xyz[j], radius=0.07, n_sides=32),
                    color="#8d9096",
                    opacity=opacity,
                    smooth_shading=True,
                    specular=0.3,
                    ambient=0.15,
                )
    plotter.enable_depth_peeling(50, occlusion_ratio=0.0)
    return plotter


def surface(plotter: pv.Plotter, scalars: str, level: float, colour: str, opacity: float) -> None:
    """Add the isosurface of ``scalars`` at ``level``."""
    plotter.add_mesh(
        volume.contour([level], scalars=scalars, compute_normals=True),
        color=colour,
        opacity=opacity,
        smooth_shading=True,
        specular=0.25,
        specular_power=20,
        ambient=0.1,
    )


plain, density, share = scene(), scene(), scene(opacity=0.3)
for level in LEVELS:
    surface(density, "rho", level, ISO[level], 0.5)
for level, opacity in SHARE_LEVELS.items():
    surface(share, "share", level, ISO[0.25], opacity)

# Look down the normal of the carboxylate plane, the long axis of the projected molecule horizontal.
c3, o1, o2 = xyz[label["C3"]], xyz[label["O1"]], xyz[label["O2"]]
normal = np.cross(o1 - c3, o2 - c3)
normal /= np.linalg.norm(normal)
centre = xyz.mean(0)
flat = (xyz - centre) - np.outer((xyz - centre) @ normal, normal)
density.camera.focal_point = centre
density.camera.position = centre + 20 * normal
density.camera.up = -np.linalg.svd(flat)[2][1]
density.reset_camera()
density.camera.zoom(1.6)
images = {}
for name, plotter in {"hero-model": plain, "hero": density, "hero-atom": share}.items():
    plotter.camera = density.camera.copy()
    image = plotter.screenshot(transparent_background=True, return_img=True)
    images[name] = Image.fromarray(image).resize((WIDTH, HEIGHT), Image.LANCZOS)
boxes = np.array([image.getbbox() for image in images.values()])
left, top = boxes[:, :2].min(0)
right, bottom = boxes[:, 2:].max(0)
for name, image in images.items():
    image.crop((left - 24, top - 20, right + 24, bottom + 20)).save(
        OUT / f"{name}.png", optimize=True
    )
    print(f"wrote {OUT / name}.png")
