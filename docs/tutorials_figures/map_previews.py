"""Render static previews from the interactive map data.

python docs/tutorials_figures/map_previews.py docs/src/_static/maps
"""

import argparse
import base64
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import PolyCollection
from matplotlib.colors import to_rgb

ATOM_COLORS = {"C": "#666a70", "H": "#e6e6e6", "N": "#4f7be8", "O": "#e0443c"}
# Use the same projection and scale for both residual maps.
ANGLE = np.deg2rad(22)
WIDE_AXIS = np.array([1.0, 0.0, 0.0])
UP_AXIS = np.array([0.0, np.cos(ANGLE), np.sin(ANGLE)])
CAMERA = np.stack((WIDE_AXIS, UP_AXIS, np.cross(WIDE_AXIS, UP_AXIS)), axis=1)


def render(path: Path) -> None:
    """Save a PNG beside the map JSON, with one panel per view.

    Args:
        path: Map data containing atom coordinates and triangulated contours.
    """
    views = json.loads(path.read_text())["views"]
    fig, axes = plt.subplots(
        1, len(views), figsize=(3.8 * len(views), 3.4), squeeze=False, sharex=True, sharey=True
    )
    for ax, view in zip(axes[0], views, strict=True):
        triangles, colors = [], []
        for surface in view["surfaces"]:
            vertices = np.frombuffer(base64.b64decode(surface["vertices"]), "<i2").reshape(-1, 3)
            faces = np.frombuffer(base64.b64decode(surface["faces"]), "<u2").reshape(-1, 3)
            mesh = (0.005 * vertices @ CAMERA)[faces]
            normals = np.cross(mesh[:, 1] - mesh[:, 0], mesh[:, 2] - mesh[:, 0])
            lengths = np.linalg.norm(normals, axis=1)
            light = np.abs(normals @ np.array([-0.36, 0.48, 0.8])) / np.maximum(lengths, 1e-12)
            colors.append((0.6 + 0.4 * light[:, None]) * to_rgb(surface["colour"]))
            triangles.append(mesh)
        mesh = np.concatenate(triangles)
        order = np.argsort(mesh[:, :, 2].mean(axis=1))
        ax.add_collection(
            PolyCollection(
                mesh[order, :, :2],
                facecolors=np.concatenate(colors)[order],
                edgecolors="face",
                linewidths=0.25,
                alpha=0.74,
            )
        )
        atoms = [row.split() for row in view["xyz"].splitlines()[2:]]
        elements = [row[0] for row in atoms]
        xyz = np.array([row[1:] for row in atoms], dtype=float)
        xy = (xyz @ CAMERA)[:, :2]
        for i, element in enumerate(elements):
            for j in range(i):
                cutoff = 1.2 if "H" in (element, elements[j]) else 1.7
                if np.linalg.norm(xyz[i] - xyz[j]) < cutoff:
                    ax.plot(*xy[[i, j]].T, color="#666a70", linewidth=1.6)
        ax.scatter(
            *xy.T,
            c=[ATOM_COLORS[e] for e in elements],
            s=[24 if e == "H" else 60 for e in elements],
            edgecolors="#494949",
            linewidths=0.5,
            zorder=3,
        )
        ax.update_datalim(mesh[:, :, :2].reshape(-1, 2))
        ax.autoscale_view()
        ax.set_aspect("equal", adjustable="box")
        ax.set_axis_off()
        if view["title"]:
            ax.set_title(view["title"], color="#252525")
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.03, top=0.89, wspace=0.06)
    fig.savefig(path.with_suffix(".png"), dpi=180, facecolor="#fafafa")
    plt.close(fig)


def main() -> None:
    """Render the deformation and residual maps."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("maps", type=Path)
    folder = parser.parse_args().maps
    for name in ("ala-deformation", "ala-residual"):
        render(folder / f"{name}.json")


if __name__ == "__main__":
    main()
