"""``formfactory refine prepare``: the engine's inputs from CIF files."""

import logging

import pytest

from formfactory.shelxl.merge import _merge_instructions

CIF_HEAD = """data_x
_cell_length_a 10.0
_cell_length_b 11.0
_cell_length_c 12.0
_cell_angle_alpha 90
_cell_angle_beta 100
_cell_angle_gamma 90
_space_group_name_H-M_alt '{group}'
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
_atom_site_U_iso_or_equiv
_atom_site_occupancy
"""

HKL_HEAD = """data_x
loop_
_refln_index_h
_refln_index_k
_refln_index_l
_refln_F_squared_meas
_refln_F_squared_sigma
"""

HKL = [(1, 0, 0), (0, 1, 1), (1, 1, 2), (2, 0, -2), (1, 3, 1), (0, 2, 4), (3, 1, -1), (2, 2, 3)]

SPECIAL_POSITION_MODELS = {
    "P -1": ["SI1 Si 0 0 0 0.01 1", "O1 O 0.16 0.2 0.3 0.02 1", "C1 C 0.4 0.1 0.2 0.03 0.8"],
    "C 2/c": ["SI1 Si 0 0 0 0.01 1", "O1 O 0 0.3 0.25 0.02 1", "C1 C 0.1 0.2 0.3 0.03 1"],
}


def _write_fobs(tmp_path):
    path = tmp_path / "fobs.hkl"
    path.write_text(HKL_HEAD + "\n".join(f"{h} {k} {m} 100.0 5.0" for h, k, m in HKL) + "\n")
    return path


@pytest.fixture
def dispersion(monkeypatch):
    monkeypatch.setattr("formfactory.shelxl.dispersion.shelxl_disp", lambda text, hkl: [])


def _p1_reference(tmp_path, cif):
    """The unit cell of ``cif`` in P1, every symmetry image listed once at its own occupancy."""
    import gemmi

    ss = gemmi.make_small_structure_from_block(gemmi.cif.read(str(cif)).sole_block())
    cell = ss.cell
    sites = ss.get_all_unit_cell_sites()
    elements = sorted({s.element.name for s in sites})
    atoms = [
        f"{s.label}_{k} {elements.index(s.element.name) + 1} "
        f"{s.fract.x:.6f} {s.fract.y:.6f} {s.fract.z:.6f} {10 + s.occ:.5f} {s.u_iso:.5f}"
        for k, s in enumerate(sites)
    ]
    path = tmp_path / "p1.ins"
    path.write_text(
        "\n".join(
            [
                f"CELL 0.71073 {cell.a} {cell.b} {cell.c} {cell.alpha} {cell.beta} {cell.gamma}",
                "LATT -1",
                "SFAC " + " ".join(elements),
                "UNIT 1",
                "FVAR 1.0",
                *atoms,
                "HKLF 4",
                "END",
            ]
        )
        + "\n"
    )
    return path


@pytest.mark.parametrize("group", SPECIAL_POSITION_MODELS)
def test_prepare_cif_gives_the_structure_factors_of_the_cif_model(tmp_path, dispersion, group):
    import numpy as np

    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.formfactors.structurefactor.kernel import StructureFactors
    from formfactory.refine.engine.inputs.prepare import prepare_cif
    from formfactory.refine.parameters import Constraints, StructureParameters
    from formfactory.structure.shelx import read_shelx

    cif = tmp_path / "x.cif"
    cif.write_text(CIF_HEAD.format(group=group) + "\n".join(SPECIAL_POSITION_MODELS[group]) + "\n")
    fobs = _write_fobs(tmp_path)
    report = prepare_cif(cif, tmp_path / "prep", fobs=fobs)
    assert report["fobs"] == str(fobs) and report["reflections"] == len(HKL)

    def fc(structure):
        sf = StructureFactors(
            structure,
            np.array(HKL),
            StructureParameters(
                Constraints.of(structure, riding="translate"), device="cpu", precision="double"
            ),
        )
        return sf.complex_fc(iam_form_factors(structure, anomalous=False), table_dtype="float64")

    prepared = read_shelx(tmp_path / "prep" / "m.ins")
    expected = fc(read_shelx(_p1_reference(tmp_path, cif)))
    np.testing.assert_allclose(
        fc(prepared), expected, rtol=1e-5, atol=1e-9 * np.abs(expected).max()
    )


def test_prepare_cif_keeps_labels_unique_within_four_characters(tmp_path, dispersion):
    from formfactory._cli.cli import main
    from formfactory.structure.shelx import read_shelx

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1") + "C1234 C 0.1 0.2 0.3 0.02 1\n"
        "C1235 C 0.4 0.1 0.2 0.02 1\nC12(3) C 0.3 0.4 0.1 0.02 1\n"
    )
    fobs = _write_fobs(tmp_path)
    main(["refine", "prepare", "cif", str(cif), str(tmp_path / "prep"), "--fobs", str(fobs)])
    labels = [a.label for a in read_shelx(tmp_path / "prep" / "m.ins").atoms]
    assert labels == ["C123", "C1", "C2"]


def test_prepare_cif_labels_are_unique_without_regard_to_case_and_carry_no_residue_scope(
    tmp_path, dispersion
):
    from formfactory.refine.engine.inputs.prepare import prepare_cif
    from formfactory.structure.shelx import read_shelx

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1") + "C1 C 0.1 0.2 0.3 0.02 1\n"
        "c1 C 0.4 0.1 0.2 0.02 1\nC1_a C 0.3 0.4 0.1 0.02 1\n"
    )
    prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    assert [a.label for a in read_shelx(tmp_path / "prep" / "m.ins").atoms] == ["C1", "C2", "C1a"]


def test_prepare_cif_reads_quoted_symmetry_operations_of_a_setting_gemmi_does_not_name(
    tmp_path, dispersion
):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    text = CIF_HEAD.format(group="x").replace(
        "_space_group_name_H-M_alt 'x'",
        "loop_\n_space_group_symop_operation_xyz\n'x, y, z'\n'-x+1/2, -y, -z'",
    )
    cif.write_text(text + "C1 C 0.1 0.2 0.3 0.02 1\n")
    prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    assert "SYMM -X+1/2,-Y,-Z" in (tmp_path / "prep" / "m.ins").read_text()


def test_prepare_cif_takes_a_weighting_scheme_without_the_linear_term(tmp_path, dispersion):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1").replace(
            "loop_", "_refine_ls_weighting_details 'w=1/[\\s^2^(Fo^2^)+(0.0300P)^2^]'\nloop_", 1
        )
        + "C1 C 0.1 0.2 0.3 0.02 1\n"
    )
    report = prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    assert report["weights"] == [0.03, 0.0]


@pytest.mark.parametrize(
    ("details", "weights"),
    [
        ("w=1/[\\s^2^(Fo^2^)+(0.0300P)^2^+1.5P]", [0.03, 1.5]),
        ("w=1/[\\s^2^(Fo^2^)+( 0.03P)^2^ + 2.31P]", [0.03, 2.31]),
        ("w=1/[\\s^2^(Fo^2^)+28.7093P]", [0.0, 28.7093]),
        ("w=1/[\\s^2^(Fo^2^)+(0.1P)^2^]", [0.1, 0.0]),
        ("w=1/[\\s^2^(I)+0.0016I^2^]", [0.05, 0.0]),
    ],
)
def test_prepare_cif_reads_each_term_of_the_weighting_scheme(
    tmp_path, dispersion, details, weights
):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1").replace(
            "loop_", f"_refine_ls_weighting_details '{details}'\nloop_", 1
        )
        + "C1 C 0.1 0.2 0.3 0.02 1\n"
    )
    assert prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))["weights"] == weights


@pytest.mark.parametrize(
    ("tags", "written"),
    [
        (
            "_refine_ls_extinction_coef 0.0123(4)\n_refine_ls_extinction_method SHELXL97\n",
            "EXTI 0.0123",
        ),
        (
            "_refine_ls_extinction_coef 20E2(3)\n_refine_ls_extinction_method 'B-C type 1 "
            "Lorentzian isotropic (Becker & Coppens, 1974)'\n",
            "EXTI 0.0",
        ),
        ("_refine_ls_extinction_coef 20E2(3)\n", "EXTI 0.0"),
        ("_refine_ls_extinction_coef 0.0123(4)\n", "EXTI 0.0123"),
        ("_refine_ls_extinction_coef 5.8E-5(3)\n", "EXTI 0.000058"),
    ],
)
def test_prepare_cif_starts_another_extinction_model_from_zero(tmp_path, dispersion, tags, written):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1").replace("loop_", tags + "loop_", 1)
        + "C1 C 0.1 0.2 0.3 0.02 1\n"
    )
    prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    exti = [
        line
        for line in (tmp_path / "prep" / "m.ins").read_text().splitlines()
        if line.startswith("EXTI")
    ]
    assert exti == [written]


def test_prepare_cif_writes_the_disorder_groups_as_part_cards(tmp_path, dispersion):
    import gemmi

    from formfactory.refine.engine.inputs.prepare import prepare_cif
    from formfactory.structure.shelx import read_shelx

    rows = [
        ("C1", 0),
        ("C2", 0),
        ("C3", 1),
        ("C4", 1),
        ("C5", 2),
        ("C6", -1),
        ("C7", -1),
        ("C8", 0),
        ("C9", 2),
    ]
    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1").replace(
            "_atom_site_occupancy\n", "_atom_site_occupancy\n_atom_site_disorder_group\n"
        )
        + "".join(
            f"{label} C {0.05 * (i + 1)} 0.2 0.3 0.02 1 {'.' if g == 0 else g}\n"
            for i, (label, g) in enumerate(rows)
        )
    )
    prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    in_cif = [
        s.disorder_group
        for s in gemmi.make_small_structure_from_block(gemmi.cif.read(str(cif)).sole_block()).sites
    ]
    atoms = read_shelx(tmp_path / "prep" / "m.ins").atoms
    assert in_cif == [g for _, g in rows]
    assert [-a.part if a.negative_part else a.part for a in atoms] == in_cif
    assert (tmp_path / "prep" / "m.ins").read_text().count("PART") == 6


def test_the_merge_run_refines_nothing_and_lists_the_unextinguished_f2():
    text = "\n".join(["TITL t", "L.S. 10", "ACTA", "EXTI 0.1", "FVAR 1", "PLAN 5", "HKLF 4", "END"])
    assert _merge_instructions(text).splitlines() == [
        "TITL t",
        "L.S. 0",
        "REM ACTA",
        "EXTI 0",
        "LIST 4",
        "FVAR 1",
        "REM PLAN 5",
        "HKLF 4",
        "END",
    ]


def test_a_list_card_of_the_file_is_changed_not_repeated():
    text = "\n".join(["TITL t", "LIST 6", "FVAR 1", "HKLF 4", "END"])
    assert _merge_instructions(text).splitlines() == ["TITL t", "LIST 4", "FVAR 1", "HKLF 4", "END"]


ORIGIN_TWO = [
    "x,y,z",
    "-x+1/2,-y+1/2,z",
    "-y+1/2,x,z",
    "y,-x+1/2,z",
    "-x,-y,-z",
    "x-1/2,y-1/2,-z",
    "y-1/2,-x,-z",
    "-y,x-1/2,-z",
]
RHOMBOHEDRAL = ["x,y,z", "z,x,y", "y,z,x", "-x,-y,-z", "-z,-x,-y", "-y,-z,-x"]


@pytest.mark.parametrize(
    ("group", "cell", "symops"),
    [
        ("P 4/n", (10, 10, 8, 90, 90, 90), ORIGIN_TWO),
        ("R -3", (9, 9, 9, 80, 80, 80), RHOMBOHEDRAL),
    ],
)
def test_prepare_cif_writes_the_symmetry_operations_of_the_cif(
    tmp_path, dispersion, group, cell, symops
):
    import gemmi

    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    head = CIF_HEAD.format(group=group)
    for tag, value in zip(("a", "b", "c", "alpha", "beta", "gamma"), cell, strict=True):
        name = f"_cell_{'length' if len(tag) == 1 else 'angle'}_{tag}"
        head = (
            "\n".join(
                f"{name} {value}" if line.startswith(name) else line for line in head.splitlines()
            )
            + "\n"
        )
    ops = "\n".join(f"'{op}'" for op in symops)
    head = head.replace("loop_", f"loop_\n_space_group_symop_operation_xyz\n{ops}\nloop_", 1)
    cif.write_text(head + "C1 C 0.1 0.2 0.3 0.02 1\n")
    prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))
    written = [
        line.split(maxsplit=1)[1]
        for line in (tmp_path / "prep" / "m.ins").read_text().splitlines()
        if line.startswith("SYMM")
    ]

    def key(op):
        return tuple(map(tuple, op.rot)), tuple(t % gemmi.Op.DEN for t in op.tran)

    assert {key(gemmi.Op(op)) for op in ["x,y,z", *written]} == {key(gemmi.Op(op)) for op in symops}


def _prepared(tmp_path, details=None, wavelength=None):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    head = CIF_HEAD.format(group="P -1")
    extra = ("" if details is None else f"_refine_ls_weighting_details '{details}'\n") + (
        "" if wavelength is None else f"_diffrn_radiation_wavelength {wavelength}\n"
    )
    cif = tmp_path / "x.cif"
    cif.write_text(head.replace("loop_", extra + "loop_", 1) + "C1 C 0.1 0.2 0.3 0.02 1\n")
    return prepare_cif(cif, tmp_path / "prep", fobs=_write_fobs(tmp_path))


def test_prepare_cif_takes_a_weighting_scheme_with_a_multiplication_sign(
    tmp_path, dispersion, caplog
):
    report = _prepared(tmp_path, "w=1/[\\s^2^(Fo^2^)+(0.0500*P)^2^+1.5*P]", 0.71073)
    assert report["weights"] == [0.05, 1.5]
    assert not caplog.records


def test_prepare_cif_says_when_it_defaults_the_weights_or_the_wavelength(
    tmp_path, dispersion, caplog
):
    _prepared(tmp_path, "w=1/[\\s^2^(I)+0.0016I^2^]")
    messages = [r.getMessage() for r in caplog.records if r.levelno == logging.WARNING]
    assert any(
        "weighting scheme 'w=1/[\\s^2^(I)+0.0016I^2^]' not understood, WGHT 0.05 0 written" in m
        for m in messages
    )
    assert any("no _diffrn_radiation_wavelength" in m and "Mo Kα" in m for m in messages)


def test_prepare_cif_says_which_values_and_labels_it_changes(tmp_path, dispersion, caplog):
    import json

    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = tmp_path / "x.cif"
    cif.write_text(
        CIF_HEAD.format(group="P -1") + "C12(3) C 0.1 0.2 0.3 0.001 1\nO1 O 0.4 0.1 0.2 0.02 1\n"
    )
    fobs = tmp_path / "fobs.hkl"
    fobs.write_text(
        HKL_HEAD
        + "\n".join(f"{h} {k} {m} 100.0 {0.0 if h == 3 else 5.0}" for h, k, m in HKL)
        + "\n"
    )
    with caplog.at_level(logging.WARNING):
        report = prepare_cif(cif, tmp_path / "prep", fobs=fobs)
    messages = [
        r.getMessage()
        for r in caplog.records
        if r.levelno == logging.WARNING
        and ("raised" in r.getMessage() or "renamed" in r.getMessage())
    ]
    assert messages == [
        "x.cif: 1 labels renamed to SHELX labels of at most four characters (listed in "
        "check.json): C12(3) -> C123",
        "x.cif: U_iso raised to 0.005 Å^2 for C123",
        "fobs.hkl: sigma(F^2) raised to 0.01 for 1 of 8 reflections, the smallest m.hkl writes",
    ]
    stored = json.loads((tmp_path / "prep" / "check.json").read_text())
    assert stored["renamed"] == report["renamed"] == {"C12(3)": "C123"}
    assert stored["u_iso_raised"] == ["C123"]


def _embedded_cif(tmp_path, status):
    cif = tmp_path / "example.cif"
    rows = "".join(f"{h} {k} {m} 100.0 5.0 {s}\n" for (h, k, m), s in zip(HKL, status, strict=True))
    cif.write_text(
        CIF_HEAD.format(group="P -1")
        + "C1 C 0.1 0.2 0.3 0.02 1\n"
        + HKL_HEAD.split("\n", 1)[1]
        + "_refln_include_status\n"
        + rows
    )
    return cif


def test_prepare_cif_reads_capitalised_data_names_like_lowercase_ones(tmp_path, dispersion):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    lower = _embedded_cif(tmp_path, "o<x-hloo").read_text()
    upper = "".join(
        line.split(" ", 1)[0].upper() + line[len(line.split(" ", 1)[0]) :]
        if line.startswith("_")
        else line
        for line in lower.splitlines(keepends=True)
    )
    assert upper != lower
    reports, files = [], []
    for name, text in (("lower", lower), ("upper", upper)):
        (tmp_path / name).mkdir()
        (tmp_path / name / "example.cif").write_text(text)
        reports.append(prepare_cif(tmp_path / name / "example.cif", tmp_path / name / "prep"))
        files.append([(tmp_path / name / "prep" / f).read_text() for f in ("m.hkl", "m.ins")])
    assert reports[1]["excluded_reflections"] == reports[0]["excluded_reflections"] == 4
    assert files[1] == files[0]


def test_prepare_cif_refuses_a_reflection_file_that_does_not_exist(tmp_path, dispersion):
    from formfactory.core.errors import InputError
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = _embedded_cif(tmp_path, "oooooooo")
    with pytest.raises(InputError, match="typo.hkl"):
        prepare_cif(cif, tmp_path / "prep", fobs=tmp_path / "typo.hkl")


def test_prepare_cif_leaves_out_the_excluded_embedded_reflections(tmp_path, dispersion, caplog):
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = _embedded_cif(tmp_path, "o<x-hloo")
    report = prepare_cif(cif, tmp_path / "prep")
    assert report["reflections"] == 4
    assert report["excluded_reflections"] == 4
    written = (tmp_path / "prep" / "m.hkl").read_text().splitlines()
    assert [tuple(int(line[i : i + 4]) for i in (0, 4, 8)) for line in written[:4]] == [
        HKL[0],
        HKL[1],
        HKL[6],
        HKL[7],
    ]
    assert any("4 reflections left out" in r.getMessage() for r in caplog.records)


@pytest.mark.parametrize(
    ("indices", "message"),
    [
        ("0 0 1.8", "Miller indices"),
        ("? 0 0", "Miller indices"),
        ("0 . 0", "Miller indices"),
        ("0 0 inf", "Miller indices"),
        ("1e100 0 0", "Miller indices"),
        ("0 0 0", "terminating record"),
        ("10000 0 0", "four-character"),
        ("-1000 0 0", "four-character"),
    ],
)
def test_prepare_cif_refuses_indices_that_could_corrupt_hkl(tmp_path, dispersion, indices, message):
    from formfactory.core.errors import InputError
    from formfactory.refine.engine.inputs.prepare import prepare_cif

    cif = _embedded_cif(tmp_path, "oooooooo")
    cif.write_text(cif.read_text().replace("0 1 1 100.0 5.0 o", f"{indices} 100.0 5.0 o"))
    out = tmp_path / "prep"
    with pytest.raises(InputError, match=message):
        prepare_cif(cif, out)
    assert not (out / "m.hkl").exists()


def test_prepare_cif_writes_every_reported_reflection(tmp_path, dispersion):
    from formfactory.refine.engine.inputs.prepare import prepare_cif
    from formfactory.structure.shelx import read_hkl

    cif = _embedded_cif(tmp_path, "ooxooooo")
    cif.write_text(cif.read_text().replace("0 1 1 100.0 5.0 o", "-999 9999 1.0 100.0 5.0 o"))
    out = tmp_path / "prep"
    report = prepare_cif(cif, out)
    written = read_hkl(out / "m.hkl")
    assert len(written.hkl) == report["reflections"] == 7
    assert [tuple(hkl) for hkl in written.hkl] == [HKL[0], (-999, 9999, 1), *HKL[3:]]
