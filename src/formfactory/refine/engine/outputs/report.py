"""The structure report of an engine run directory (``formfactory refine report``)."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from formfactory.core.errors import InputError
from formfactory.refine.engine.outputs.format import format_su, percent
from formfactory.refine.engine.outputs.statistics import (
    analysis_of_variance,
    completeness,
    disagreeable,
    shells,
    suggest_weights,
)
from formfactory.refine.run import RunSummary
from formfactory.structure.geometry import neighbour_pairs
from formfactory.structure.shelx import read_shelx
from formfactory.structure.structure import Structure

#: pairs of one block of the X--H distance search, which bounds its memory
_BLOCK_PAIRS = 2_000_000

#: distance (Å) within which the symmetry copies of a heavy atom are searched for the parent of a
#: hydrogen
_SYMMETRY_REACH = 2.0

#: the entries of ``reflections.npz`` besides the per-reflection arrays that the report reads
_TABLE_SCALARS = ("extinction", "scale", "n_parameters", "weight_ab")


def _fixed(value: float | None) -> str:
    """``value`` with three decimals, ``-`` for None."""
    return "-" if value is None else f"{value:.3f}"


def xh_distances(structure: Structure, frac: np.ndarray | None = None) -> dict[str, float]:
    """Distance from every hydrogen to its nearest non-hydrogen atom of a compatible PART, Å.

    The nearest atom may be a symmetry copy or a lattice translation of one in the asymmetric
    unit; its label is the one of the atom it copies. Keys carry the hydrogen's residue and PART,
    since a protein repeats its backbone atom names in every residue and an alternate conformer
    repeats the side chain.

    Args:
        structure: Structure to measure.
        frac: Fractional coordinates to use in place of the structure's, one row per atom.

    Returns:
        Distance in Å by ``[residue:]parent-hydrogen[^part]`` key.
    """
    cell = structure.cell.matrix
    frac = structure.frac if frac is None else np.asarray(frac, dtype=float)
    hydrogens = np.flatnonzero(structure.numbers == 1)
    heavy = np.flatnonzero(structure.numbers != 1)
    if not len(heavy):
        return {}
    distance = np.full(len(structure.atoms), np.inf)
    parent = np.zeros(len(structure.atoms), dtype=int)
    block = max(1, _BLOCK_PAIRS // len(heavy))
    for start in range(0, len(hydrogens), block):
        h = hydrogens[start : start + block]
        d = frac[h][:, None] - frac[heavy][None]
        d -= np.round(d)
        r = np.linalg.norm(d @ cell, axis=2)
        h_part, heavy_part = structure.parts[h][:, None], structure.parts[heavy][None]
        r[(h_part != 0) & (heavy_part != 0) & (heavy_part != h_part)] = np.inf
        nearest = r.argmin(axis=1)
        distance[h] = r[np.arange(len(h)), nearest]
        parent[h] = heavy[nearest]
    pairs = neighbour_pairs(
        structure,
        _SYMMETRY_REACH,
        frac=frac,
        partners=structure.numbers != 1,
        radii=None,
        symmetry=True,
        wrap=True,
        min_distance=0.3,
    )
    for i, j, d in zip(pairs.i, pairs.j, pairs.distance, strict=True):
        if structure.numbers[i] == 1 and d < distance[i]:
            distance[i], parent[i] = d, j
    out: dict[str, float] = {}
    for i in hydrogens:
        if np.isfinite(distance[i]):
            atom = structure.atoms[i]
            prefix = f"{atom.residue}:" if atom.residue else ""
            suffix = f"^{atom.part}" if atom.part else ""
            out[f"{prefix}{structure.atoms[parent[i]].label}-{atom.label}{suffix}"] = float(
                distance[i]
            )
    return out


def npd_hydrogens(structure: Structure) -> list[str]:
    """Labels of anisotropic hydrogens whose displacement tensor is not positive definite.

    Positive definiteness is invariant under the change of basis between the
    CIF/SHELX convention and Cartesian axes, so the raw tensor is tested.

    Args:
        structure: Structure to check.

    Returns:
        Labels of the offending hydrogens.
    """
    return [
        a.label
        for a in structure.atoms
        if a.atomic_number == 1 and a.aniso is not None and np.linalg.eigvalsh(a.aniso).min() <= 0
    ]


def structure_report(run: str | Path) -> str:
    """Build a Markdown structure report of one run directory, as Olex2 writes one.

    The report covers statistics and provenance, the peaks and holes of the residual map,
    resolution shells, analysis of variance, a weighting suggestion, atom sites, bonds, angles
    and hydrogen bonds, X-H distances, hydrogens with non-positive-definite U, and the most
    disagreeable reflections.

    Args:
        run: Run directory holding a result.json and, for the corresponding sections,
            peaks.json, reflections.npz, refined.res, refined.cif and geometry.json.

    Returns:
        The report text.

    Raises:
        InputError: ``reflections.npz`` lacks entries the report reads (an older formfactory
            wrote it).
    """
    run = Path(run)
    r = RunSummary.read(run / "result.json")
    prov = r.provenance
    git = (prov.get("formfactory") or {}).get("git") or {}
    device = (r.options.get("settings") or {}).get("device")
    dynamical = r.radiation == "electron-dynamical"
    exti = r.details.get("exti")
    out = [
        f"# {run.name}: refinement report",
        "",
        f"Form factors {r.ff}, solvent {r.options.get('solvent')}, radiation "
        f"{r.radiation}; formfactory "
        f"{(prov.get('formfactory') or {}).get('version', '?')} "
        f"({(git.get('commit') or '')[:8]}), device {device} "
        f"on {prov.get('host', '?')}; model "
        f"{((prov.get('model') or {}).get('sha256') or '-')[:12]}.",
        "",
        f"| {'R(obs) (I > 3σ)' if dynamical else 'R1 (Fo > 4σ)'} | "
        f"{'R(all)' if dynamical else 'R1 (all)'} | wR2 | GooF | R_free | reflections | EXTI |",
        "|---|---|---|---|---|---|---|",
        f"| {percent(r.R1)} | {percent(r.R1_all)} | {percent(r.wR2)} | "
        f"{'-' if r.goof is None else f'{r.goof:.3f}'} | {percent(r.R1_free)} | "
        f"{'-' if r.n_refl is None else r.n_refl} | "
        f"{'-' if exti is None else f'{exti:.4g}'} |",
    ]
    residual = (r.details.get("maps") or {}).get("residual")
    if residual:
        out += [
            "",
            f"Residual map: largest peak {residual['max']:.3f}, deepest hole "
            f"{residual['min']:.3f}, rms {residual['rms']:.3f} e/Å³.",
        ]
    if (run / "peaks.json").exists():
        listed = json.loads((run / "peaks.json").read_text())
        out += [
            "",
            "## Residual-map peaks and holes",
            "",
            "| peak | height (e/Å³) | height/rms | nearest atom | distance (Å) |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {q['label']} | {q['height']:.3f} | {q['height_rms']:.1f} | {q['nearest']} | "
            f"{q['distance']:.2f} |"
            for q in listed["peaks"] + listed["holes"]
        ]
    if (run / "reflections.npz").exists():
        table = dict(np.load(run / "reflections.npz"))
        if missing := [key for key in _TABLE_SCALARS if key not in table]:
            version = (prov.get("formfactory") or {}).get("version", "?")
            raise InputError(
                f"{run / 'reflections.npz'} has no {', '.join(missing)}: formfactory "
                f"{version} ({(git.get('commit') or '?')[:8]}) wrote it before "
                "these were stored; refine again with --force to regenerate it"
            )
        model = run / "refined.res"
        if model.exists():
            c = completeness(read_shelx(model), table["hkl"])
            out += [
                "",
                f"Completeness {100 * c['completeness']:.1f} % ({c['measured']} of "
                f"{c['possible']} unique reflections, Laue group) to {c['d_min']:.3f} Å.",
            ]
        out += [
            "",
            "## Resolution shells",
            "",
            "| d (Å) | n | R1 | wR2 | <Fo²/σ> | ΣFo²/ΣFc² |",
            "|---|---|---|---|---|---|",
        ]
        for s in shells(table, 8):
            out.append(
                f"| {s['d_max']:.3f}–{s['d_min']:.3f} | {s['n']} | "
                f"{percent(s['R1'])} | {100 * s['wR2']:.2f} % | "
                f"{s['I_sigma']:.1f} | {_fixed(s['Fo2_Fc2'])} |"
            )
        groups = analysis_of_variance(table)
        out += [
            "",
            "## Analysis of variance",
            "",
            "Work reflections in groups of equal count; K = <Fo²>/<Fc²>.",
            "",
        ]
        for key, head in (("fc", "Fc/Fc(max) from"), ("resolution", "d min (Å)")):
            rows = groups[key]
            edge = [g["Fc/Fc(max)"] if key == "fc" else g["d_min"] for g in rows]
            out += [
                "| " + head + " | " + " | ".join(f"{e:.3f}" for e in edge) + " |",
                "|---" * (len(rows) + 1) + "|",
                "| n | " + " | ".join(str(g["n"]) for g in rows) + " |",
                "| GooF | " + " | ".join(f"{g['GooF']:.3f}" for g in rows) + " |",
                "| K | " + " | ".join(_fixed(g["K"]) for g in rows) + " |",
                "",
            ]
        w = suggest_weights(table)
        out.append(
            f"Weighting scheme `WGHT {w['a_current']:.4f} {w['b_current']:.4f}`; "
            f"flattest GooF with overall GooF 1: `WGHT {w['a']:.4f} {w['b']:.4f}`."
        )
    if (run / "refined.cif").exists():
        import gemmi

        block = gemmi.cif.read(str(run / "refined.cif")).sole_block()
        sites = block.find(
            "_atom_site_",
            [
                "label",
                "type_symbol",
                "fract_x",
                "fract_y",
                "fract_z",
                "U_iso_or_equiv",
                "occupancy",
            ],
        )
        out += [
            "",
            "## Atom sites",
            "",
            "| atom | x | y | z | U_eq (Å²) | occ |",
            "|---|---|---|---|---|---|",
        ]
        out += [f"| {s[0]} | {s[2]} | {s[3]} | {s[4]} | {s[5]} | {s[6]} |" for s in sites]
    if (run / "geometry.json").exists():
        g = json.loads((run / "geometry.json").read_text())
        out += ["", "## Bonds", "", "| bond | d (Å) | symmetry |", "|---|---|---|"]
        out += [
            f"| {b['atom1']}–{b['atom2']} | {format_su(b['d'], b['su'], 4)} | {b['symm']} |"
            for b in g["bonds"]
        ]
        out += ["", "## Angles", "", "| angle | (°) | symmetry |", "|---|---|---|"]
        out += [
            f"| {a['atom1']}–{a['atom2']}–{a['atom3']} | "
            f"{format_su(a['angle'], a['su'], 1)} | {a['symm1']} {a['symm3']} |"
            for a in g["angles"]
        ]
        if g.get("hbonds"):
            out += [
                "",
                "## Hydrogen bonds",
                "",
                "| D–H···A | D–H (Å) | H···A (Å) | D···A (Å) | D–H···A (°) | A symmetry |",
                "|---|---|---|---|---|---|",
            ]
            out += [
                f"| {h['donor']}–{h['hydrogen']}···{h['acceptor']} | "
                f"{format_su(h['d_DH'], h['su_DH'], 4)} | "
                f"{format_su(h['d_HA'], h['su_HA'], 4)} | "
                f"{format_su(h['d_DA'], h['su_DA'], 4)} | "
                f"{format_su(h['angle_DHA'], h['su_angle'], 1)} | {h['symm']} |"
                for h in g["hbonds"]
            ]
    if (run / "refined.res").exists():
        structure = read_shelx(run / "refined.res")
        xh = xh_distances(structure)
        if xh:
            out += ["", "## X–H distances", "", "| bond | d (Å) |", "|---|---|"]
            out += [f"| {bond} | {d:.4f} |" for bond, d in xh.items()]
        npd = npd_hydrogens(structure)
        if npd:
            out += ["", f"Hydrogens with non-positive-definite U: {', '.join(npd)}."]
    if (run / "reflections.npz").exists():
        out += [
            "",
            "## Most disagreeable reflections",
            "",
            "| h k l | Fo² | Fc² | (Fo²−Fc²)/σ | d (Å) |",
            "|---|---|---|---|---|",
        ]
        out += [
            f"| {d['h']} {d['k']} {d['l']} | {d['Fo2']:.2f} | {d['Fc2']:.2f} | "
            f"{d['delta_sigma']:+.1f} | {d['d']:.3f} |"
            for d in disagreeable(table, 15)
        ]
    return "\n".join(out) + "\n"
