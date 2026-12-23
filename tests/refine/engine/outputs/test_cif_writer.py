"""The ``refined.cif`` and ``refined.fcf`` of an engine run."""

import json

import gemmi
import numpy as np
import pytest
from helpers import DATA

from formfactory._cli.cli import main


def test_refined_cif_is_valid_and_carries_uncertainties(iam_run):
    out, result = iam_run
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert block.find_value("_refine_ls_R_factor_gt") == f"{result['R1']:.4f}"
    labels = list(block.find_loop("_atom_site_label"))
    assert labels[0] == "O1" and len(labels) == 10
    x = list(block.find_loop("_atom_site_fract_x"))
    flags = list(block.find_loop("_atom_site_calc_flag"))
    assert "(" in x[0] and all("(" not in v for v, f in zip(x, flags, strict=True) if f == "calc")
    small = gemmi.read_small_structure(str(out / "refined.cif"))
    assert len(small.sites) == 10 and abs(small.cell.a - 5.087) < 0.01


@pytest.mark.parametrize(
    ("value", "su", "text"),
    [
        (1.23456, 0.0094, "1.235(9)"),
        (1.23456, 0.0095, "1.235(10)"),
        (1.23456, 0.0096, "1.235(10)"),
        (1.23456, 0.00099, "1.2346(10)"),
        (1.23456, 0.0194, "1.235(19)"),
        (1.23456, 0.0195, "1.23(2)"),
        (1.23456, 0.0199, "1.23(2)"),
        (1.23456, 0.099, "1.23(10)"),
        (1.23456, 0.95, "1.2(10)"),
        (1.23456, 1.9, "1.2(19)"),
        (1.23456, 2.5, "1(3)"),
        (123.456, 19.4, "123(19)"),
        (123.456, 19.5, "120(20)"),
        (123.456, 25.0, "120(30)"),
        (-1.23456, 0.0096, "-1.235(10)"),
        (0.123456, 0.00034, "0.1235(3)"),
        (0.1234, 0.000185, "0.12340(19)"),
        (1.23456, 0.0, "1.23456"),
        (1.23456, float("nan"), "1.2346"),
        (1.23456, None, "1.2346"),
        (1.2, None, "1.2000"),
        (-1e-9, None, "0.0000"),
        (-1e-9, 0.0, "0"),
    ],
)
def test_format_su_follows_the_rule_of_19(value, su, text):
    from formfactory.refine.engine.outputs.format import format_su

    assert format_su(value, su) == text


def test_refined_cif_geometry_loops(iam_run):
    out, _ = iam_run
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    bonds = block.find("_geom_bond_", ["atom_site_label_1", "atom_site_label_2", "distance"])
    by_pair = {frozenset((r[0], r[1])): r[2] for r in bonds}
    assert "(" in by_pair[frozenset(("O1", "C10"))]  # refined: an s.u.
    assert "(" not in by_pair[frozenset(("N3", "H4"))]  # riding: none
    assert len(list(block.find_loop("_geom_angle"))) == 15
    geometry = json.loads((out / "geometry.json").read_text())
    assert len(geometry["bonds"]) == len(bonds)


def test_refined_fcf_matches_the_statistics(iam_run):
    out, result = iam_run
    rows = [
        line.split()
        for line in (out / "refined.fcf").read_text().splitlines()
        if len(line.split()) == 7 and line.split()[-1] in ("o", "<")
    ]
    fc2, fo2 = (np.array([float(r[k]) for r in rows]) for k in (3, 4))
    obs = np.array([r[-1] == "o" for r in rows])
    assert len(rows) == result["n_refl"]
    # R1 from the listed values: F_c^2 carries the extinction, which R1 takes out, so loosely
    fo, fc = np.sqrt(np.clip(fo2, 0, None)), np.sqrt(np.clip(fc2, 0, None))
    assert abs(np.abs(fo - fc)[obs].sum() / fo[obs].sum() - result["R1"]) < 5e-3


def test_refined_cif_reports_counts_and_completeness_as_shelxl(iam_run):
    """SHELXL on the same files: 616 unique reflections after OMIT, 617 possible (Laue group)
    to d = 0.800 A, 2-theta max 52.73 deg."""
    import gemmi

    out, _ = iam_run
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert block.find_value("_reflns_number_total") == "616"
    assert abs(float(block.find_value("_diffrn_measured_fraction_theta_max")) - 616 / 617) < 1e-4
    assert abs(2 * float(block.find_value("_diffrn_reflns_theta_max")) - 52.73) < 0.01


@pytest.mark.full
def test_refined_cif_reports_the_residual_map_extremes(converged_run):
    """Residual-map extremes in e/A^3 on the synthetic data: peak 0.35, hole -0.29."""
    import gemmi

    out, _ = converged_run
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    peak = float(block.find_value("_refine_diff_density_max"))
    hole = float(block.find_value("_refine_diff_density_min"))
    assert 0.3 < peak < 0.45 and -0.45 < hole < -0.2
    assert float(block.find_value("_refine_diff_density_rms")) > 0


def test_a_translation_that_is_a_whole_cell_up_to_rounding_is_written_as_none():
    from formfactory.refine.engine.outputs.cif_writer import _operation_xyz

    for t in (-1e-17, 1.0 - 1e-16, 1e-17):
        assert _operation_xyz(np.eye(3), np.array([t, 0.5, 0.0])) == "x,y+1/2,z"


def test_a_device_out_of_memory_in_the_uncertainties_still_writes_the_cif_and_the_reason(
    tmp_path, monkeypatch, caplog
):
    import json

    import torch
    from helpers import DATA

    from formfactory._cli.cli import main
    from formfactory.refine.engine.refinement.uncertainties import Uncertainties

    def out_of_memory(self, *args, **kwargs):
        raise torch.cuda.OutOfMemoryError("CUDA out of memory")

    monkeypatch.setattr(Uncertainties, "site_uncertainties", out_of_memory)
    out = tmp_path / "run"
    with caplog.at_level("WARNING"):
        main(
            [
                "refine",
                "kinematical",
                str(DATA / "m.ins"),
                str(DATA / "m08.hkl"),
                str(out),
                "--ff",
                "iam",
                "--device",
                "cpu",
                "--solvent",
                "none",
                "--cycles",
                "1",
                "--iterations",
                "5",
            ]
        )
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert all("(" not in v for v in block.find_loop("_atom_site_fract_x"))
    assert (out / "refined.fcf").exists()
    reason = json.loads((out / "result.json").read_text())["su_skipped"]
    n_par = int(block.find_value("_refine_ls_number_parameters"))
    assert reason == (
        f"the device ran out of memory computing the covariance of the {n_par} parameters; "
        f"run on a device with more memory (--device cpu) or set --su-parameters below {n_par} "
        "to skip them"
    )
    assert f"no standard uncertainties: {reason}" in caplog.text


def test_the_reflection_counts_of_the_cif_are_those_of_the_working_set_and_of_theta_max():
    from helpers import DATA

    from formfactory.refine.engine.outputs.cif_writer import _reflns_items
    from formfactory.structure.shelx import read_hkl, read_shelx

    data = read_hkl(DATA / "m08.hkl")
    n = len(data.hkl)
    work = np.arange(n) % 5 != 0
    table = {
        "hkl": data.hkl,
        "fo2": data.fo2,
        "sigma": data.sigma,
        "observed": data.fo2 > 2 * data.sigma,
        "work": work,
    }
    structure = read_shelx(DATA / "m.ins")
    items = dict(line.split(None, 1) for line in _reflns_items(structure, table) if line)
    assert items["_reflns_number_total"] == str(n)
    assert items["_reflns_number_gt"] == str(int((table["observed"] & work).sum()))
    no_low = {**table, **{k: v[data.hkl[:, 0] != 0] for k, v in table.items()}}
    complete = float(
        dict(line.split(None, 1) for line in _reflns_items(structure, no_low) if line)[
            "_diffrn_measured_fraction_theta_max"
        ]
    )
    assert complete < float(items["_diffrn_measured_fraction_theta_max"])


def _run(ff="iam", radiation="xray", **settings):
    """What the CIF says of a run with ``ff``, ``radiation`` and the ``settings`` given."""
    from formfactory.refine.engine.outputs.cif_writer import CifRun
    from formfactory.refine.engine.refinement.objective import Fit
    from formfactory.refine.options import K, resolve
    from formfactory.structure.reflections import Reflections

    fit = Fit(R1=0.0, R1_all=0.0, wR2=0.0, goof=1.0, n_refl=1)
    merge = Reflections(np.zeros((0, 3)), np.zeros(0), np.zeros(0))
    return CifRun(fit, radiation, ff, resolve(K, settings).settings, "none", 1, merge)


_TABLE = {"weight_ab": np.array([0.1, 0.2]), "work": np.ones(1, dtype=bool)}


def test_the_cif_names_the_partition_and_unit_of_the_run():
    from types import SimpleNamespace

    from formfactory.refine.engine.outputs.cif_writer import _refinement_lines

    run = _run("ml", model="m.pt", partition="ri", unit="molecule")
    model = SimpleNamespace(exti=None, n_parameters=1, n_restraints=0)
    text = "\n".join(_refinement_lines(model, _TABLE, run, True))
    assert "form factors: machine-learned aspherical (RI partition, molecule unit)." in text


def test_refined_cif_carries_the_space_group_temperature_and_free_set_of_the_run(tmp_path):
    """``m.ins`` is in P 1 21/n 1 at TEMP -250 (degrees C); the one round of ``--ff iam``
    measures no HAR shift over standard uncertainty, and the file has that of the last cycle."""
    from helpers import engine_refine

    out, result = engine_refine(tmp_path, "--ff", "iam", "--free-fraction", "0.1")
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert gemmi.cif.as_string(block.find_value("_space_group_name_H-M_alt")) == "P 1 21/n 1"
    assert block.find_value("_diffrn_ambient_temperature") == "23.15"
    assert result["har_shift_su"] is None and result["shift_su"] > 0
    assert block.find_value("_refine_ls_shift/su_max") == f"{result['shift_su']:.3f}"
    assert block.find_value("_refine_ls_matrix_type") == "full"
    n_free = int((~np.load(out / "reflections.npz")["work"]).sum())
    details = gemmi.cif.as_string(block.find_value("_refine_special_details"))
    assert (
        f"Free set of {n_free} reflections: R1 {result['R1_free']:.4f} "
        f"(F_o > 4 sigma(F_o)), wR2 {result['wR2_free']:.4f}."
    ) in details


def test_the_cif_gives_no_matrix_type_and_no_shift_over_su_without_uncertainties(tmp_path):
    from helpers import engine_refine

    out, result = engine_refine(tmp_path, "--ff", "iam", "--su-parameters", "0")
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert "shift_su" not in result
    assert block.find_value("_refine_ls_matrix_type") == "."
    assert block.find_value("_refine_ls_shift/su_max") == "?"


def test_the_cif_gives_the_numbers_of_parameters_and_restraints():
    from types import SimpleNamespace

    from formfactory.refine.engine.outputs.cif_writer import _refinement_lines

    model = SimpleNamespace(exti=None, n_parameters=52, n_restraints=13)
    block = gemmi.cif.read_string(
        "data_x\n" + "\n".join(_refinement_lines(model, _TABLE, _run(), True))
    ).sole_block()
    assert block.find_value("_refine_ls_number_parameters") == "52"
    assert block.find_value("_refine_ls_number_restraints") == "13"


def test_the_disorder_group_keeps_the_sign_of_the_part():
    from helpers import DATA

    from formfactory.refine.engine.outputs.cif_writer import _atom_lines
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.shelx import parse_shelx

    text = (
        (DATA / "m.ins")
        .read_text()
        .replace("O1  1", "PART -1\nO1  1")
        .replace("N3  2", "PART 2\nN3  2")
        .replace("AFIX 137", "PART 0\nAFIX 137")
    )
    structure = parse_shelx(text)
    n = len(structure.atoms)
    model = RefinedModel(
        structure=structure,
        frac=structure.frac,
        u_cart=np.stack([np.eye(3) * 0.05] * n),
        occupancy=np.ones(n),
    )
    block = gemmi.cif.read_string("data_x\n" + "\n".join(_atom_lines(model, {}))).sole_block()
    groups = dict(
        zip(
            block.find_loop("_atom_site_label"),
            block.find_loop("_atom_site_disorder_group"),
            strict=True,
        )
    )
    assert [groups[label] for label in ("O1", "O2", "N3", "H4")] == ["-1", "-1", "2", "."]


def test_the_data_blocks_are_named_after_the_input_and_stay_valid_with_a_space(tmp_path):
    from helpers import DATA

    from formfactory._cli.cli import main

    ins, out = tmp_path / "gly 1.ins", tmp_path / "my run"
    ins.write_text((DATA / "m.ins").read_text())
    main(
        [
            "refine",
            "kinematical",
            str(ins),
            str(DATA / "m08.hkl"),
            str(out),
            "--ff",
            "iam",
            "--device",
            "cpu",
            "--solvent",
            "none",
            "--cycles",
            "1",
            "--iterations",
            "5",
        ]
    )
    for name in ("refined.cif", "refined.fcf"):
        assert gemmi.cif.read(str(out / name)).sole_block().name == "gly_1"


def test_refined_cif_gives_the_formula_space_group_radiation_and_hydrogen_treatment(iam_run):
    """Glycine, C2H5NO2, in P 1 21/n 1 (number 14), Z = 4, its hydrogens riding (AFIX 137, 23)."""
    out, _ = iam_run
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    items = {
        tag: block.find_value(tag)
        for tag in (
            "_chemical_formula_sum",
            "_cell_formula_units_Z",
            "_diffrn_radiation_probe",
            "_space_group_crystal_system",
            "_space_group_IT_number",
            "_refine_ls_hydrogen_treatment",
        )
    }
    assert items == {
        "_chemical_formula_sum": "'C2 H5 N O2'",
        "_cell_formula_units_Z": "4",
        "_diffrn_radiation_probe": "x-ray",
        "_space_group_crystal_system": "monoclinic",
        "_space_group_IT_number": "14",
        "_refine_ls_hydrogen_treatment": "constr",
    }


def test_an_electron_run_says_so_in_the_cif(iam_run, tmp_path):
    from helpers import DATA

    from formfactory.refine.engine.outputs.cif_writer import write_cif
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.shelx import read_shelx

    out, _ = iam_run
    structure = read_shelx(DATA / "m.ins")
    n = len(structure.atoms)
    model = RefinedModel(structure, structure.frac, np.stack([np.eye(3) * 0.02] * n), np.ones(n))
    write_cif(
        tmp_path / "e.cif",
        model,
        dict(np.load(out / "reflections.npz")),
        _run(radiation="electron"),
    )
    block = gemmi.cif.read(str(tmp_path / "e.cif")).sole_block()
    assert block.find_value("_diffrn_radiation_probe") == "electron"


@pytest.mark.parametrize(
    ("riding", "treatment"), [((), "refxyz"), ((3, 4, 5, 7, 8), "constr"), ((3, 4), "mixed")]
)
def test_the_hydrogen_treatment_follows_the_riding_hydrogens(riding, treatment):
    """The hydrogens of ``m.ins`` (atoms 3, 4, 5, 7 and 8) ride on their pivot's U_eq."""
    from helpers import DATA

    from formfactory.refine.engine.outputs.cif_writer import _hydrogen_treatment
    from formfactory.refine.refined import RefinedModel
    from formfactory.structure.shelx import read_shelx

    structure = read_shelx(DATA / "m.ins")
    n = len(structure.atoms)
    assert [i for i, a in enumerate(structure.atoms) if a.atomic_number == 1] == [3, 4, 5, 7, 8]
    model = RefinedModel(structure, structure.frac, np.zeros((n, 3, 3)), np.ones(n), riding)
    assert _hydrogen_treatment(model) == [f"_refine_ls_hydrogen_treatment   {treatment}"]


def test_the_cell_volume_carries_the_uncertainty_of_the_cell():
    from helpers import DATA

    from formfactory.refine.engine.outputs.cif_writer import _cell_lines
    from formfactory.structure.cell import Cell
    from formfactory.structure.shelx import parse_shelx

    text = (
        (DATA / "m.ins")
        .read_text()
        .replace(
            "ZERR    4.0000    0.0000    0.0000    0.0000    0.0000    0.0000    0.0000",
            "ZERR 4 0.001 0.002 0.001 0 0.02 0",
        )
    )
    structure = parse_shelx(text)
    parameters, esd = (
        np.array([*structure.cell.lengths, *structure.cell.angles]),
        np.array([0.001, 0.002, 0.001, 0, 0.02, 0]),
    )
    step = np.eye(6) * 1e-6
    gradient = [
        (
            Cell.from_parameters(*(parameters + d)).volume
            - Cell.from_parameters(*(parameters - d)).volume
        )
        / 2e-6
        for d in step
    ]
    expected = np.linalg.norm(np.array(gradient) * esd)
    volume = dict(line.split(None, 1) for line in _cell_lines(structure))["_cell_volume"]
    assert volume == f"{structure.cell.volume:.2f}({round(expected * 100)})"


def test_refined_cif_labels_each_site_apart_across_residues(tmp_path):
    text = (
        (DATA / "m.ins")
        .read_text()
        .replace("\nO1  1", "\nRESI 1\nO1  1")
        .replace("\nO2  1", "\nRESI 2\nO1  1")
        .replace("\nN3  2", "\nRESI 0\nN3  2")
    )
    (tmp_path / "m.ins").write_text(text)
    out = tmp_path / "run"
    main(
        [
            "refine",
            "kinematical",
            str(tmp_path / "m.ins"),
            str(DATA / "m08.hkl"),
            str(out),
            "--device",
            "cpu",
            "--ff",
            "iam",
            "--cycles",
            "1",
            "--iterations",
            "5",
            "--maps",
            "off",
        ]
    )
    block = gemmi.cif.read(str(out / "refined.cif")).sole_block()
    assert list(block.find_loop("_atom_site_label"))[:3] == ["O1_1", "O1_2", "N3"]
    bonds = block.find("_geom_bond_", ["atom_site_label_1", "atom_site_label_2"])
    assert {frozenset(("O1_1", "C10")), frozenset(("O1_2", "C10"))} <= {
        frozenset((r[0], r[1])) for r in bonds
    }
    u11 = {
        label: float(value.split("(")[0])
        for label, value in block.find("_atom_site_aniso_", ["label", "U_11"])
    }
    sites = gemmi.make_small_structure_from_block(block).sites
    assert len(u11) == 5 and all(
        abs(site.aniso.u11 - u11[site.label]) < 1e-9 for site in sites if site.label in u11
    )
