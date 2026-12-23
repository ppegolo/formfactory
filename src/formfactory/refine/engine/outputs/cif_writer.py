"""Writers of the refinement outputs: the ``.fcf`` reflection list and the ``.cif``."""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np

from formfactory.core.provenance import VERSION
from formfactory.refine.engine.outputs.format import format_su
from formfactory.refine.engine.outputs.statistics import completeness
from formfactory.structure.cell import adp_cartesian_to_cif
from formfactory.structure.geometry import special_positions
from formfactory.tables.read import table_labels

if TYPE_CHECKING:
    from formfactory.core.settings import Settings
    from formfactory.refine.engine.refinement.objective import Fit
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.structure import Structure


@dataclass(frozen=True)
class CifRun:
    """What ``refined.cif`` says of a run besides the refined model and its reflections.

    Attributes:
        fit: The agreement of the refined model.
        radiation: ``xray`` or ``electron``.
        ff: The form factors: ``iam``, ``ml`` or ``table``.
        settings: The settings of the run, whose density model, partition and unit name the ML
            form factors.
        solvent: The solvent model: ``swat`` or ``none``.
        rounds: The number of HAR rounds.
        merge: The merged reflections, with the R(int) and R(sigma) of their merge.
        shift_su: The largest shift of a parameter over its standard uncertainty, ``None``
            where it was not measured.
        residual: ``max``, ``min`` and ``rms`` of the residual map, e/Å^3; ``None`` without
            maps.
    """

    fit: Fit
    radiation: str
    ff: str
    settings: Settings
    solvent: str
    rounds: int
    merge: Reflections
    shift_su: float | None = None
    residual: dict[str, Any] | None = None


def _operation_xyz(rotation: np.ndarray, translation: np.ndarray) -> str:
    """A symmetry operation as a CIF ``x,y,z`` string (translations as fractions of 12)."""
    from fractions import Fraction

    out = []
    for row, t in zip(np.rint(rotation).astype(int), translation, strict=True):
        term = "".join(
            ("+" if c > 0 else "-") + ("" if abs(c) == 1 else str(abs(c))) + v
            for c, v in zip(row, "xyz", strict=True)
            if c
        )
        frac = Fraction(float(t)).limit_denominator(12) % 1
        if frac:
            term += f"+{frac.numerator}/{frac.denominator}"
        out.append(term.lstrip("+"))
    return ",".join(out)


def _data_block(name: str) -> str:
    """The ``data_`` line of a block named ``name``, white space replaced by ``_``."""
    return "data_" + re.sub(r"\s+", "_", name)


def write_fcf(
    path: str | Path,
    structure: Structure,
    table: dict[str, Any],
    *,
    name: str = "formfactory",
) -> None:
    """Write a SHELXL ``LIST 4`` reflection file (``.fcf``) of the refined model.

    Columns are h, k, l, F_c^2 on the scale of the data (extinction applied), F_o^2, sigma,
    observed status (``o`` for F_o^2 > 2 sigma, else ``<``), as checkCIF and the deposition
    services read it.

    Args:
        path: Output file.
        structure: The model, whose cell and symmetry the file carries.
        table: The per-reflection comparison
            (``formfactory.refine.engine.refinement.objective.Objective.reflection_table``).
        name: CIF data-block name; white space in it becomes ``_``.
    """
    a, b, c = structure.cell.lengths
    al, be, ga = structure.cell.angles
    lines = [
        "#",
        "# h,k,l, Fc-squared, Fo-squared, sigma(Fo-squared) and status flag",
        "#",
        _data_block(name),
        "_shelx_refln_list_code          4",
        "",
        "loop_",
        " _space_group_symop_operation_xyz",
    ]
    lines += [f" '{_operation_xyz(r, t)}'" for r, t in structure.operations]
    lines += [
        "",
        f"_cell_length_a  {a:.4f}",
        f"_cell_length_b  {b:.4f}",
        f"_cell_length_c  {c:.4f}",
        f"_cell_angle_alpha  {al:.3f}",
        f"_cell_angle_beta  {be:.3f}",
        f"_cell_angle_gamma  {ga:.3f}",
        "",
        "loop_",
        " _refln_index_h",
        " _refln_index_k",
        " _refln_index_l",
        " _refln_F_squared_calc",
        " _refln_F_squared_meas",
        " _refln_F_squared_sigma",
        " _refln_observed_status",
    ]
    for h, fc2, fo2, sig, obs in zip(
        table["hkl"], table["fc2"], table["fo2"], table["sigma"], table["observed"], strict=True
    ):
        lines.append(
            f"{h[0]:4d}{h[1]:4d}{h[2]:4d} {fc2:12.2f} {fo2:12.2f} {sig:10.2f} {'o' if obs else '<'}"
        )
    Path(path).write_text("\n".join(lines) + "\n")


def _diff_density_items(residual: dict[str, Any] | None) -> list[str]:
    """CIF items for the largest peak, deepest hole and rms of the residual map, if present."""
    if residual is None:
        return []
    return [
        f"_refine_diff_density_max        {residual['max']:.3f}",
        f"_refine_diff_density_min        {residual['min']:.3f}",
        f"_refine_diff_density_rms        {residual['rms']:.3f}",
    ]


def _reflns_items(structure: Structure, table: dict[str, Any]) -> list[str]:
    """CIF items for reflection counts, resolution limit and completeness of the refined data.

    ``_reflns_number_gt`` counts the observed reflections of the working set, those behind
    ``_refine_ls_R_factor_gt``. ``_diffrn_measured_fraction_theta_max`` is the fraction of the
    unique reflections possible out to ``_diffrn_reflns_theta_max`` that are in the list, the low
    angles included; both are left out when the wavelength gives no ``theta_max``.
    """
    hkl = np.asarray(table["hkl"], dtype=int)
    n_gt = int((np.asarray(table["observed"]) & np.asarray(table["work"])).sum())
    out = [
        "",
        f"_reflns_number_total            {len(hkl)}",
        f"_reflns_number_gt               {n_gt}",
        "_reflns_threshold_expression    'I > 2\\s(I)'",
    ]
    wavelength = structure.wavelength
    try:
        d_min = completeness(structure, hkl)["d_min"]
        if wavelength and wavelength / (2 * d_min) < 1:
            to_theta_max = completeness(
                structure, hkl, d_range=(d_min, float(max(structure.cell.lengths)))
            )
            theta = np.degrees(np.arcsin(wavelength / (2 * d_min)))
            out += [
                f"_diffrn_reflns_theta_max        {theta:.3f}",
                f"_diffrn_measured_fraction_theta_max {to_theta_max['completeness']:.4f}",
            ]
    except (ValueError, MemoryError):  # a cell too large to enumerate: counts only
        pass
    return out


def _merge_items(merge: Reflections) -> list[str]:
    """CIF items for the R(int) and R(sigma) of the merge of the equivalent reflections.

    Both are written as SHELXL defines them: ``sum|I_i - I| / sum(I_i)`` over the observations
    of the equivalents (``_diffrn_reflns_av_R_equivalents``) and ``sum(sigma) / sum(I)`` over the
    merged list. ``.`` (not applicable) stands for data without equivalent observations.
    """
    r_int, r_sigma = merge.r_int, merge.r_sigma
    return [
        f"_diffrn_reflns_av_R_equivalents {'.' if r_int is None else f'{r_int:.4f}'}",
        f"_diffrn_reflns_av_unetI/netI    {'?' if r_sigma is None else f'{r_sigma:.4f}'}",
    ]


def _volume_su(structure: Structure) -> float:
    """The standard uncertainty of the cell volume (Å^3) from the independent ones of ``ZERR``."""
    lengths = np.asarray(structure.cell.lengths, dtype=float)
    angles = np.radians(structure.cell.angles)
    volume, abc = structure.cell.volume, float(np.prod(lengths))
    cos, sin = np.cos(angles), np.sin(angles)
    by_angle = [abc**2 * sin[k] * (cos[k] - cos[k - 1] * cos[k - 2]) / volume for k in range(3)]
    gradient = np.array([*(volume / lengths), *by_angle])
    esd = np.array([*structure.zerr[:3], *np.radians(structure.zerr[3:])])
    return float(np.linalg.norm(gradient * esd))


def _cell_lines(structure: Structure) -> list[str]:
    """CIF items for the creation method, the cell and its standard uncertainties."""
    a, b, c = structure.cell.lengths
    al, be, ga = structure.cell.angles
    zerr = structure.zerr
    items = [
        ("_audit_creation_method", f"'formfactory refine kinematical ({VERSION})'"),
        *[
            (f"_cell_{k}", format_su(v, e) if e else f"{v:.{d}f}")
            for k, v, e, d in zip(
                ("length_a", "length_b", "length_c", "angle_alpha", "angle_beta", "angle_gamma"),
                (a, b, c, al, be, ga),
                zerr,
                (5, 5, 5, 4, 4, 4),
                strict=True,
            )
        ],
        ("_cell_volume", format_su(structure.cell.volume, _volume_su(structure), 3)),
        ("_cell_formula_units_Z", str(len(structure.operations))),
    ]
    return [f"{k:<32} {v}" for k, v in items]


def _formula_sum(model: RefinedModel) -> str:
    """The formula of the asymmetric unit, from the sites and their occupancies, in Hill order."""
    counts: dict[str, float] = {}
    for atom, occupancy in zip(model.structure.atoms, model.occupancy, strict=True):
        element = atom.element.capitalize()
        counts[element] = counts.get(element, 0.0) + float(occupancy)
    first = [e for e in ("C", "H") if "C" in counts and e in counts]
    order = first + sorted(e for e in counts if e not in first)
    return " ".join(
        e + ("" if abs(counts[e] - 1) < 1e-3 else f"{round(counts[e], 2):g}") for e in order
    )


def _hydrogen_treatment(model: RefinedModel) -> list[str]:
    """``_refine_ls_hydrogen_treatment`` of the model, none without hydrogens.

    A hydrogen refines its position unless it rides or belongs to a rigid group, and its ``U``
    unless that rides on the ``U_eq`` of its pivot (a negative ``U_iso``).
    """
    riding = set(model.riding)
    kinds = {
        (i not in riding and atom.group in (None, i), not atom.ride_u)
        for i, atom in enumerate(model.structure.atoms)
        if atom.atomic_number == 1
    }
    if not kinds:
        return []
    names = {
        (True, True): "refall",
        (True, False): "refxyz",
        (False, True): "refU",
        (False, False): "constr",
    }
    return [
        f"_refine_ls_hydrogen_treatment   "
        f"{names[next(iter(kinds))] if len(kinds) == 1 else 'mixed'}"
    ]


def _space_group_items(structure: Structure) -> list[str]:
    """The crystal system, number and symbol of the space group of the operations; their loop."""
    import gemmi

    xyz = [_operation_xyz(r, t) for r, t in structure.operations]
    group = gemmi.find_spacegroup_by_ops(gemmi.GroupOps([gemmi.Op(op) for op in xyz]))
    if group is None:
        items = ["_space_group_name_H-M_alt       ?"]
    else:
        items = [
            f"_space_group_crystal_system     {group.crystal_system_str()}",
            f"_space_group_IT_number          {group.number}",
            f"_space_group_name_H-M_alt       {group.hm!r}",
        ]
    return ["", *items, "", "loop_", "_space_group_symop_operation_xyz", *(f"'{op}'" for op in xyz)]


def _free_set_note(fit: Fit, table: dict[str, Any]) -> list[str]:
    """The R1 and wR2 of the held-out reflections, for the special-details note.

    The CIF core has no item for them, so they are written as text, as SHELXL writes its
    ``R1(Free)`` in a remark.
    """
    if fit.wR2_free is None:
        return []
    n_free = int((~np.asarray(table["work"])).sum())
    r1 = "n/a" if fit.R1_free is None else f"{fit.R1_free:.4f}"
    return [
        f"Free set of {n_free} reflections: R1 {r1} (F_o > 4 sigma(F_o)), wR2 {fit.wR2_free:.4f}."
    ]


def _refinement_lines(
    model: RefinedModel,
    table: dict[str, Any],
    run: CifRun,
    full_matrix: bool,
) -> list[str]:
    """CIF items for the refinement statistics and weighting, and the special-details note.

    The matrix type is ``full`` when the standard uncertainties come from the full normal matrix
    and ``.`` without them, as the minimiser accumulates no least-squares matrix.
    """
    settings, fit = run.settings, run.fit
    partition = {"hirshfeld": "Hirshfeld", "ri": "RI"}[str(settings.partition)]
    ff = {
        "ml": f"machine-learned aspherical ({partition} partition, {settings.unit} unit)",
        "iam": "independent-atom model",
        "table": "NoSpherA2 table",
    }[run.ff]
    wa, wb = np.asarray(table["weight_ab"], dtype=float)
    shift_su = run.shift_su
    return [
        "",
        "_refine_ls_structure_factor_coef Fsqd",
        f"_refine_ls_matrix_type          {'full' if full_matrix else '.'}",
        "_refine_ls_weighting_scheme     calc",
        f"_refine_ls_weighting_details    'w=1/[\\s^2^(Fo^2^)+({wa:.4f}P)^2^+{wb:.4f}P] "
        "where P=(Fo^2^+2Fc^2^)/3'",
        f"_refine_ls_extinction_coef      {model.exti or 0:.5f}",
        f"_refine_ls_number_reflns        {fit.n_refl}",
        f"_refine_ls_number_parameters    {model.n_parameters}",
        f"_refine_ls_number_restraints    {model.n_restraints}",
        f"_refine_ls_R_factor_all         {fit.R1_all:.4f}",
        f"_refine_ls_R_factor_gt          {fit.R1:.4f}",
        f"_refine_ls_wR_factor_ref        {fit.wR2:.4f}",
        f"_refine_ls_goodness_of_fit_ref  {fit.goof:.3f}",
        f"_refine_ls_shift/su_max         {'?' if shift_su is None else f'{shift_su:.3f}'}",
        *_diff_density_items(run.residual),
        "_refine_special_details",
        ";",
        f"Refined with the formfactory least-squares engine; form factors: {ff}.",
        f"Model: {settings.model if run.ff == 'ml' else 'none'}; "
        f"solvent: {run.solvent}; HAR iterations: {run.rounds}.",
        *_free_set_note(fit, table),
        ";",
    ]


def _atom_lines(model: RefinedModel, su: dict[str, Any]) -> list[str]:
    """The atom-site loop and, when any atom is anisotropic, the ``U^ij`` loop."""
    structure, frac, u_cart, site_occ = model.structure, model.frac, model.u_cart, model.occupancy
    u_cif = adp_cartesian_to_cif(u_cart, structure.cell)
    order = {i: len(ops) for i, ops in special_positions(structure).items()}
    riding = set(model.riding)
    constrained = riding | {
        i
        for i, a in enumerate(structure.atoms)
        if a.group not in (None, i) and a.atomic_number == 1
    }

    def s(i: int, key: str, j: int | None = None) -> float | None:
        if not su or i in constrained:
            return None
        return float(su[key][i] if j is None else su[key][i][j])

    def occupancy(i: int) -> str:
        value = float(site_occ[i] * order.get(i, 1))
        error = float(su["occupancy"][i] * order.get(i, 1)) if su else 0.0
        return format_su(value, error) if error else f"{round(value, 4):g}"

    lines = [
        "",
        "loop_",
        "_atom_site_label",
        "_atom_site_type_symbol",
        "_atom_site_fract_x",
        "_atom_site_fract_y",
        "_atom_site_fract_z",
        "_atom_site_U_iso_or_equiv",
        "_atom_site_adp_type",
        "_atom_site_occupancy",
        "_atom_site_site_symmetry_order",
        "_atom_site_calc_flag",
        "_atom_site_refinement_flags_posn",
        "_atom_site_disorder_group",
    ]
    aniso = []
    labels = table_labels(structure)
    for i, atom in enumerate(structure.atoms):
        ueq = float(np.trace(u_cart[i]) / 3)
        is_aniso = atom.aniso is not None
        if is_aniso:
            aniso.append(i)
        rid = i in riding
        lines.append(
            " ".join(
                [
                    labels[i],
                    atom.element.capitalize(),
                    *(format_su(float(frac[i, k]), s(i, "frac", k)) for k in range(3)),
                    format_su(ueq, s(i, "u_eq")),
                    "Uani" if is_aniso else "Uiso",
                    occupancy(i),
                    str(order.get(i, 1)),
                    "calc" if rid else "d",
                    "R" if rid else "G" if atom.group is not None else ".",
                    str(-atom.part if atom.negative_part else atom.part) if atom.part else ".",
                ]
            )
        )
    if aniso:
        lines += [
            "",
            "loop_",
            "_atom_site_aniso_label",
            "_atom_site_aniso_U_11",
            "_atom_site_aniso_U_22",
            "_atom_site_aniso_U_33",
            "_atom_site_aniso_U_23",
            "_atom_site_aniso_U_13",
            "_atom_site_aniso_U_12",
        ]
        order_ij = [(0, 0), (1, 1), (2, 2), (1, 2), (0, 2), (0, 1)]
        for i in aniso:
            lines.append(
                " ".join(
                    [labels[i]]
                    + [
                        format_su(float(u_cif[i][p, q]), s(i, "u_cif", k))
                        for k, (p, q) in enumerate(order_ij)
                    ]
                )
            )
    return lines


def _twin_lines(model: RefinedModel, su: dict[str, Any]) -> list[str]:
    """The loop of the twin components and their refined fractions, none without ``TWIN``."""
    if model.basf is None:
        return []
    fractions = [1 - sum(model.basf), *model.basf]
    errors = su["twin"] if su else [None] * len(fractions)
    return [
        "",
        "loop_",
        "_twin_individual_id",
        "_twin_individual_mass_fraction_refined",
        *(
            f"{k} {format_su(float(f), None if e is None else float(e))}"
            for k, (f, e) in enumerate(zip(fractions, errors, strict=True), 1)
        ),
    ]


def _geometry_lines(geometry: dict[str, Any]) -> list[str]:
    """The bond, angle and hydrogen-bond loops of the geometry table."""
    lines = [
        "",
        "loop_",
        "_geom_bond_atom_site_label_1",
        "_geom_bond_atom_site_label_2",
        "_geom_bond_distance",
        "_geom_bond_site_symmetry_2",
        "_geom_bond_publ_flag",
    ]
    lines += [
        f"{b['atom1']} {b['atom2']} {format_su(b['d'], b['su'], 4)} {b['symm']} ?"
        for b in geometry["bonds"]
    ]
    lines += [
        "",
        "loop_",
        "_geom_angle_atom_site_label_1",
        "_geom_angle_atom_site_label_2",
        "_geom_angle_atom_site_label_3",
        "_geom_angle",
        "_geom_angle_site_symmetry_1",
        "_geom_angle_site_symmetry_3",
        "_geom_angle_publ_flag",
    ]
    lines += [
        f"{a['atom1']} {a['atom2']} {a['atom3']} {format_su(a['angle'], a['su'], 1)} "
        f"{a['symm1']} {a['symm3']} ?"
        for a in geometry["angles"]
    ]
    if geometry.get("hbonds"):
        lines += [
            "",
            "loop_",
            "_geom_hbond_atom_site_label_D",
            "_geom_hbond_atom_site_label_H",
            "_geom_hbond_atom_site_label_A",
            "_geom_hbond_distance_DH",
            "_geom_hbond_distance_HA",
            "_geom_hbond_distance_DA",
            "_geom_hbond_angle_DHA",
            "_geom_hbond_site_symmetry_A",
        ]
        lines += [
            f"{h['donor']} {h['hydrogen']} {h['acceptor']} "
            f"{format_su(h['d_DH'], h['su_DH'], 4)} "
            f"{format_su(h['d_HA'], h['su_HA'], 4)} "
            f"{format_su(h['d_DA'], h['su_DA'], 4)} "
            f"{format_su(h['angle_DHA'], h['su_angle'], 1)} {h['symm']}"
            for h in geometry["hbonds"]
        ]
    return lines


def write_cif(
    path: str | Path,
    model: RefinedModel,
    table: dict[str, Any],
    run: CifRun,
    *,
    uncertainties: dict[str, Any] | None = None,
    geometry: dict[str, Any] | None = None,
    name: str = "formfactory",
) -> None:
    """Write ``refined.cif`` of an engine refinement.

    Includes the cell, the formula of the asymmetric unit with Z its copies in the cell, the
    radiation, space group and symmetry, the temperature of the ``TEMP`` card, the refinement
    statistics, weighting and treatment of the hydrogens, the form-factor provenance, the
    fractions of the twin components, and the atom sites with anisotropic ``U^ij`` and the signed
    ``PART`` as disorder group.

    Args:
        path: Output path.
        model: The refined model.
        table: Its per-reflection comparison
            (``formfactory.refine.engine.refinement.objective.Objective.reflection_table``).
        run: What the file says of the run.
        uncertainties: Output of
            :meth:`~formfactory.refine.engine.refinement.uncertainties.Uncertainties.site_uncertainties`;
            none on the position and ``U`` of riding atoms (as SHELXL writes them), none at all
            when omitted.
        geometry: Output of
            :func:`formfactory.refine.engine.outputs.geometry.geometry_table`; the bond, angle
            and hydrogen-bond loops are omitted when ``None``.
        name: CIF data-block name; white space in it becomes ``_``.
    """
    structure = model.structure
    lines = [
        _data_block(name),
        "",
        *_cell_lines(structure),
        f"_chemical_formula_sum           '{_formula_sum(model)}'",
        "_diffrn_radiation_probe         " + ("x-ray" if run.radiation == "xray" else "electron"),
    ]
    if structure.wavelength:
        lines.append(f"_diffrn_radiation_wavelength    {structure.wavelength:.5f}")
    temp = next(
        (c.tokens[1] for c in structure.undecoded if c.key == "TEMP" and c.tokens[1:]), None
    )
    if temp is not None:
        lines.append(f"_diffrn_ambient_temperature     {format_su(float(temp) + 273.15, None, 2)}")
    lines += _reflns_items(structure, table)
    lines += _merge_items(run.merge)
    lines += _space_group_items(structure)
    lines += _refinement_lines(model, table, run, bool(uncertainties))
    lines += _hydrogen_treatment(model)
    lines += _twin_lines(model, uncertainties or {})
    lines += _atom_lines(model, uncertainties or {})
    if geometry:
        lines += _geometry_lines(geometry)
    Path(path).write_text("\n".join(lines) + "\n")
