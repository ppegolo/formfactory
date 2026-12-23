"""Engine input from a CIF and its reflections (``formfactory refine prepare cif``).

:func:`prepare_cif` takes a COD/CSD CIF with its reflections (embedded or a separate Fobs file)
and writes ``m.ins``, ``m.hkl`` and ``check.json`` into the output directory. The model has every
symmetry operation as SYMM with ``LATT -1``, every site with its occupancy (divided by the site
multiplicity, as SHELX writes it) and displacements (hydrogens isotropic and free), the deposited
weights and extinction, and SHELXL's dispersion for the wavelength.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.core.textfile import write_text
from formfactory.structure.cell import Cell
from formfactory.structure.cif import excluded_rows, refln_reflections
from formfactory.structure.constants import MO_KA
from formfactory.structure.geometry import special_positions
from formfactory.structure.shelx import rescale_for_hkl, write_hkl
from formfactory.structure.structure import Atom, Structure
from formfactory.structure.symmetry import SymOps

if TYPE_CHECKING:
    import gemmi

    from formfactory.structure.structure import Structure

log = logging.getLogger(__name__)


def _cif_value(block: gemmi.cif.Block, *tags: str) -> str | None:
    """First defined value among ``tags``, or None."""
    import gemmi

    for tag in tags:
        v = block.find_value(tag)
        if v not in (None, "?", "."):
            return gemmi.cif.as_string(v)
    return None


def _num(s: str | None) -> float | None:
    """Parse a CIF numeric value, stripping a trailing esd in parentheses."""
    return float(re.sub(r"\(.*\)", "", s)) if s else None


def _fixed(value: float) -> str:
    """``value`` in fixed notation, which SHELXL reads (it splits ``5.8e-05`` at the ``e``)."""
    return np.format_float_positional(value, trim="0")


def _sole_block(path: Path) -> gemmi.cif.Block:
    """The data block of a CIF file that holds exactly one.

    Raises:
        InputError: The file holds no block or several.
    """
    import gemmi

    doc = gemmi.cif.read(str(path))
    if len(doc) != 1:
        names = ", ".join(block.name for block in doc)
        raise InputError(f"{path} holds {len(doc)} data blocks ({names}); it must hold exactly one")
    return doc[0]


def _site_multiplicities(ss: gemmi.SmallStructure, ops: gemmi.GroupOps) -> list[int]:
    """Number of operations of ``ops`` that fix each site of ``ss``, 1 for a general position."""
    import gemmi

    c = ss.cell
    structure = Structure(
        cell=Cell.from_parameters(c.a, c.b, c.c, c.alpha, c.beta, c.gamma),
        operations=SymOps.from_pairs(
            (np.array(op.rot) / gemmi.Op.DEN, np.array(op.tran) / gemmi.Op.DEN) for op in ops
        ),
        atoms=tuple(
            Atom(
                s.label,
                "C",
                np.array([s.fract.x, s.fract.y, s.fract.z]),
                negative_part=s.disorder_group < 0,
            )
            for s in ss.sites
        ),
    )
    special = special_positions(structure)
    return [len(special[i]) if i in special else 1 for i in range(len(ss.sites))]


def prepare_cif(cif: str | Path, out: str | Path, fobs: str | Path | None = None) -> dict:
    """Prepare ``m.ins``/``m.hkl`` from a CIF model and its reflections.

    Args:
        cif: COD/CSD model CIF, one data block.
        out: Output directory, created if needed.
        fobs: CIF-format Fobs file as COD serves them, one data block. Without it,
            ``<cif>.hkl`` beside the model is used if it exists, else the reflections of the model
            CIF itself. Rows whose ``_refln_include_status`` or ``_refln_observed_status`` is
            ``x``, ``-``, ``h`` or ``l`` are left out and counted in the report.

    Returns:
        The check report (also written to ``out/check.json``).

    Raises:
        InputError: ``fobs`` is given and does not exist.
        FormfactoryError: If SHELXL fails for a reason other than reporting no dispersion terms.
    """
    import gemmi

    from formfactory.shelxl.dispersion import shelxl_disp

    cif, out = Path(cif), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    block = _sole_block(cif)
    ss = gemmi.make_small_structure_from_block(block)
    wl = _num(_cif_value(block, "_diffrn_radiation_wavelength"))
    if not wl:
        wl = MO_KA
        log.warning(f"{cif.name} has no _diffrn_radiation_wavelength: CELL takes Mo Kα, {MO_KA} Å")
    cell = ss.cell
    ops = ss.spacegroup.operations() if ss.spacegroup else None
    if ops is None:
        xyz = block.find_values("_space_group_symop_operation_xyz") or block.find_values(
            "_symmetry_equiv_pos_as_xyz"
        )
        ops = gemmi.GroupOps([gemmi.Op(gemmi.cif.as_string(x)) for x in xyz])
    sites = ss.sites
    multiplicity = _site_multiplicities(ss, ops)
    elements = []
    for s in sites:
        if s.element.name not in elements:
            elements.append(s.element.name)
    counts = {e: 0.0 for e in elements}
    for s, k in zip(sites, multiplicity, strict=True):
        counts[s.element.name] += s.occ * len(list(ops)) / k
    lines = [
        f"TITL {cif.stem}",
        f"CELL {wl:.5f} {cell.a:.4f} {cell.b:.4f} {cell.c:.4f} "
        f"{cell.alpha:.4f} {cell.beta:.4f} {cell.gamma:.4f}",
        "ZERR 1 0 0 0 0 0 0",
        "LATT -1",
    ]
    for op in ops:
        if op.triplet() != "x,y,z":
            lines.append("SYMM " + op.triplet().upper())
    lines += ["SFAC " + " ".join(e.capitalize() for e in elements)]
    after_sfac = len(lines)
    lines += ["UNIT " + " ".join(f"{max(1, round(counts[e]))}" for e in elements), "L.S. 10"]
    w = _cif_value(block, "_refine_ls_weighting_details") or ""
    quadratic = re.search(r"\(\s*([\d.]+)\s*\*?\s*P\s*\)\s*\^?2\^?", w)
    linear = re.search(r"\+\s*([\d.]+)\s*\*?\s*P", w)
    a, b = (float(m.group(1)) if m else 0.0 for m in (quadratic, linear))
    if not (quadratic or linear):
        a = 0.05
        log.warning(f"{cif.name}: weighting scheme '{w}' not understood, WGHT 0.05 0 written")
    lines.append(f"WGHT {_fixed(a)} {_fixed(b)}")
    ext = _num(_cif_value(block, "_refine_ls_extinction_coef"))
    named = (
        " ".join(
            _cif_value(block, tag) or ""
            for tag in ("_refine_ls_extinction_method", "_refine_ls_extinction_expression")
        )
        .lower()
        .strip()
    )
    shelxl_type = ("shelxl" in named or "0.001x" in named) if named else ext and ext < 1
    if ext and ext > 0:
        # a coefficient of another extinction model is refined again from zero as SHELXL's
        ext = ext if shelxl_type else 0.0
        lines.append(f"EXTI {_fixed(ext)}")
    lines.append("FVAR 1.0")
    labels: set[str] = set()
    renamed, floored = {}, []
    part = 0
    for s, k in zip(sites, multiplicity, strict=True):
        e = elements.index(s.element.name) + 1
        f = s.fract
        label = s.label.translate({ord(c): None for c in "()_"})[:4]
        n = 0
        while label.lower() in labels:
            n += 1
            label = f"{s.element.name.capitalize()}{n}"[:4]
        labels.add(label.lower())
        if label != s.label:
            renamed[s.label] = label
        head = f"{label} {e} {f.x:.6f} {f.y:.6f} {f.z:.6f} {10 + s.occ / k:.5f}"
        if s.disorder_group != part:
            part = s.disorder_group
            lines.append(f"PART {part}")
        if s.aniso.nonzero() and s.element.name not in ("H", "D"):
            u = s.aniso
            lines.append(
                f"{head} {u.u11:.5f} {u.u22:.5f} =\n"
                f"    {u.u33:.5f} {u.u23:.5f} {u.u13:.5f} {u.u12:.5f}"
            )
        else:
            if s.u_iso < 0.005:
                floored.append(label)
            lines.append(f"{head} {max(s.u_iso, 0.005):.5f}")
    if renamed:
        log.warning(
            f"{cif.name}: {len(renamed)} labels renamed to SHELX labels of at most four "
            "characters (listed in check.json): "
            + ", ".join(f"{a} -> {b}" for a, b in list(renamed.items())[:5])
            + (", ..." if len(renamed) > 5 else "")
        )
    if floored:
        log.warning(f"{cif.name}: U_iso raised to 0.005 Å^2 for {', '.join(floored)}")
    if part:
        lines.append("PART 0")
    lines += ["HKLF 4", "END"]
    text = "\n".join(lines) + "\n"
    if fobs:
        fobs = Path(fobs)
        if not fobs.exists():
            raise InputError(f"the reflection file {fobs} does not exist")
    elif cif.with_suffix(".hkl").exists():  # COD: Fobs as a separate CIF file
        fobs = cif.with_suffix(".hkl")
    rblock = _sole_block(fobs) if fobs else block
    refln = gemmi.hkl_cif_as_refln_block(rblock)
    n_excluded = int(excluded_rows(refln).sum())
    data = refln_reflections(refln)
    i, sig = rescale_for_hkl(data.fo2, data.sigma)
    if n_small := int((sig < 0.01).sum()):
        log.warning(
            f"{fobs.name if fobs else cif.name}: sigma(F^2) raised to 0.01 for "
            f"{n_small} of {len(sig)} reflections, the smallest m.hkl writes"
        )
    if n_excluded:
        log.warning(
            f"{fobs.name if fobs else cif.name}: {n_excluded} reflections left out for a status "
            "of unreliable, systematically absent or outside the angle limits"
        )
    write_hkl(out / "m.hkl", data.hkl, i, np.maximum(sig, 0.01))
    disp = []
    try:  # a missing SHELXL is an error (shelxl_binary raises); only an empty report is not
        disp = shelxl_disp(text, out / "m.hkl")
        text = "\n".join(lines[:after_sfac] + disp + lines[after_sfac:]) + "\n"
    except FormfactoryError as err:
        if "wrote no dispersion" not in str(err):
            raise
        log.warning("SHELXL reported no dispersion terms; the model carries no DISP cards")
    write_text(out / "m.ins", text)
    report = {
        "cif": str(cif),
        "fobs": str(fobs) if fobs else None,
        "atoms": len(sites),
        "reflections": len(data.hkl),
        "excluded_reflections": n_excluded,
        "wavelength": wl,
        "weights": [a, b],
        "exti": ext,
        "disp_inserted": disp,
        "renamed": renamed,
        "u_iso_raised": floored,
    }
    (out / "check.json").write_text(json.dumps(report, indent=1))
    return report
