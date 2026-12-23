"""``formfactory refine report``: the structure report of a run directory, and its X--H
distances, hydrogens with a non-positive-definite U and largest shift."""

import json

import numpy as np
import pytest
from helpers import DATA

from formfactory._cli.cli import main
from formfactory.refine.dynamical.model import with_coordinates
from formfactory.refine.engine.outputs import report
from formfactory.refine.engine.outputs.report import npd_hydrogens, xh_distances
from formfactory.refine.engine.workflow import max_shift
from formfactory.structure.shelx import parse_shelx


def test_full_report(converged_run, capsys):
    out, _ = converged_run
    main(["refine", "report", str(out)])
    text = capsys.readouterr().out
    for section in (
        "Resolution shells",
        "Atom sites",
        "Bonds",
        "Hydrogen bonds",
        "Most disagreeable",
        "Analysis of variance",
    ):
        assert f"## {section}" in text
    assert "| O1 |" in text and "| GooF |" in text
    assert "flattest GooF with overall GooF 1: `WGHT" in text
    assert "Completeness 99.8 % (616 of 617" in text  # SHELXL: 616 found, 617 possible
    assert "Residual map: largest peak" in text
    listed = json.loads((out / "peaks.json").read_text())
    for q in (listed["peaks"][0], listed["holes"][-1]):
        assert (
            f"| {q['label']} | {q['height']:.3f} | {q['height_rms']:.1f} | {q['nearest']} | "
            f"{q['distance']:.2f} |"
        ) in text.splitlines()


@pytest.mark.parametrize(
    "result, row",
    [
        (
            {"R1": 0.0191, "wR2": 0.0521, "goof": 0.796, "R1_free": None},  # formfactory shelxl
            "| 1.91 % | - | 5.21 % | 0.796 | - | - | - |",
        ),
        (
            {"R1": 0.1234, "R1_all": 0.1500, "n_refl": 812},  # formfactory refine dynamical
            "| 12.34 % | 15.00 % | - | - | - | 812 | - |",
        ),
    ],
)
def test_report_reads_shelxl_and_dynamical_runs(tmp_path, capsys, result, row):
    (tmp_path / "result.json").write_text(json.dumps(result))
    main(["refine", "report", str(tmp_path)])
    assert row in capsys.readouterr().out.splitlines()


def test_report_lists_xh_distances_and_npd_hydrogens(tmp_path, capsys):
    from formfactory.refine.engine.outputs.report import xh_distances
    from formfactory.structure.shelx import read_shelx

    text = (
        (DATA / "m.ins")
        .read_text()
        .replace(
            "H4  4    0.296158   0.010739  -0.228017 11.00000 -3.00000",
            "H4  4    0.296158   0.010739  -0.228017 11.00000 -0.01 0.02 0.02 0 0 0",
        )
    )
    (tmp_path / "refined.res").write_text(text)
    (tmp_path / "result.json").write_text(json.dumps({"R1": 0.02}))
    main(["refine", "report", str(tmp_path)])
    lines = capsys.readouterr().out.splitlines()
    xh = xh_distances(read_shelx(tmp_path / "refined.res"))
    assert len(xh) == 5
    assert all(f"| {bond} | {d:.4f} |" in lines for bond, d in xh.items())
    assert "Hydrogens with non-positive-definite U: H4." in lines


def test_a_statistic_that_is_not_defined_is_a_dash_not_a_zero(converged_run, capsys, monkeypatch):
    out, _ = converged_run
    anova = report.analysis_of_variance
    monkeypatch.setattr(
        report,
        "shells",
        lambda table, n: [
            {
                "d_max": 1.0,
                "d_min": 0.9,
                "n": 3,
                "R1": None,
                "wR2": 0.1,
                "I_sigma": 2.0,
                "Fo2_Fc2": None,
            }
        ],
    )
    monkeypatch.setattr(
        report,
        "analysis_of_variance",
        lambda table: {
            key: [{**row, "K": None} for row in rows] for key, rows in anova(table).items()
        },
    )
    main(["refine", "report", str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert "| 1.000–0.900 | 3 | - | 10.00 % | 2.0 | - |" in lines
    assert any(line.startswith("| K | - | -") for line in lines)


def test_a_reflection_table_without_the_entries_the_report_reads_is_refused(
    converged_run, tmp_path
):
    import shutil

    import numpy as np

    out, _ = converged_run
    old = tmp_path / "old"
    shutil.copytree(out, old)
    table = dict(np.load(old / "reflections.npz"))
    for key in ("extinction", "n_parameters", "weight_ab"):
        del table[key]
    np.savez_compressed(old / "reflections.npz", **table)
    version = json.loads((old / "result.json").read_text())["provenance"]["formfactory"]
    with pytest.raises(SystemExit) as stop:
        main(["refine", "report", str(old)])
    assert str(stop.value) == (
        f"formfactory refine report: {old / 'reflections.npz'} has no extinction, n_parameters, "
        f"weight_ab: formfactory {version['version']} "
        f"({((version.get('git') or {}).get('commit') or '?')[:8]}) wrote it before these were "
        "stored; refine again with --force to regenerate it"
    )


def _model(seed=0, n_heavy=40, n_h=25):
    rng = np.random.default_rng(seed)
    lines = [
        "TITL t",
        "CELL 0.71073 9 11 13 90 100 90",
        "ZERR 1 0 0 0 0 0 0",
        "LATT -1",
        "SFAC C N H",
        "UNIT 1 1 1",
        "FVAR 1 0.5",
    ]
    for kind, count, element in (("C", n_heavy, 1), ("H", n_h, 3)):
        for i in range(count):
            lines.append(f"RESI {i // 7 + 1} ALA")
            lines.append(f"PART {rng.integers(0, 3)}")
            x, y, z = rng.random(3)
            lines.append(f"{kind}{i} {element} {x:.5f} {y:.5f} {z:.5f} 11.0 0.02")
    return parse_shelx("\n".join([*lines, "HKLF 4", "END"]))


def _loop(structure, frac):
    """Each hydrogen against every non-hydrogen atom, one pair at a time."""
    cell = structure.cell.matrix
    heavy = [k for k, a in enumerate(structure.atoms) if a.atomic_number != 1]
    out = {}
    for i, h in enumerate(structure.atoms):
        if h.atomic_number != 1:
            continue
        best = None
        for k in heavy:
            a = structure.atoms[k]
            if a.part not in (0, h.part) and h.part != 0:
                continue
            d = frac[i] - frac[k]
            d -= np.round(d)
            r = float(np.linalg.norm(d @ cell))
            if best is None or r < best[0]:
                best = (r, a.label)
        if best:
            prefix = f"{h.residue}:" if h.residue else ""
            suffix = f"^{h.part}" if h.part else ""
            out[f"{prefix}{best[1]}-{h.label}{suffix}"] = best[0]
    return out


@pytest.mark.parametrize("pairs_per_block", [report._BLOCK_PAIRS, 1, 100])
def test_xh_distances_match_the_pair_by_pair_search(monkeypatch, pairs_per_block):
    monkeypatch.setattr(report, "_BLOCK_PAIRS", pairs_per_block)
    structure = _model()
    got = xh_distances(structure)
    want = _loop(structure, structure.frac)
    assert list(got) == list(want) and len(got) == 25
    np.testing.assert_allclose(list(got.values()), list(want.values()), rtol=1e-12)
    moved = structure.frac + np.random.default_rng(1).normal(scale=0.02, size=structure.frac.shape)
    assert xh_distances(structure, moved) == pytest.approx(_loop(structure, moved), rel=1e-12)


def test_a_hydrogen_with_no_compatible_partner_has_no_distance():
    text = "\n".join(
        [
            "TITL t",
            "CELL 0.71073 9 11 13 90 100 90",
            "ZERR 1 0 0 0 0 0 0",
            "LATT -1",
            "SFAC C H",
            "UNIT 1 1",
            "FVAR 1 0.5",
            "PART 1",
            "C1 1 0.1 0.1 0.1 21.0 0.02",
            "PART 2",
            "H1 2 0.1 0.15 0.1 -21.0 0.02",
            "PART 0",
            "H2 2 0.1 0.2 0.1 11.0 0.02",
            "HKLF 4",
            "END",
        ]
    )
    assert list(xh_distances(parse_shelx(text))) == ["C1-H2"]
    assert xh_distances(parse_shelx(text.replace("C1 1", "H3 2"))) == {}


def test_npd_hydrogens_lists_the_hydrogens_with_a_non_positive_definite_tensor():
    structure = parse_shelx(
        "\n".join(
            [
                "TITL t",
                "CELL 0.71073 9 11 13 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT -1",
                "SFAC C H",
                "UNIT 1 1",
                "FVAR 1",
                "C1 1 0.1 0.1 0.1 11.0 -0.01 0.02 0.02 0 0 0",
                "H1 2 0.2 0.1 0.1 11.0 0.03 0.03 0.03 0.0 0.0 0.0",
                "H2 2 0.3 0.1 0.1 11.0 0.03 -0.01 0.03 0.0 0.0 0.0",
                "HKLF 4",
                "END",
            ]
        )
    )
    assert npd_hydrogens(structure) == ["H2"]


def test_max_shift_is_the_largest_displacement_in_angstrom():
    before = _model(n_heavy=3, n_h=1)
    frac = before.frac.copy()
    frac[1] += [1.0 + 0.01, 0.0, 0.0]  # a lattice vector and 0.09 A
    after = with_coordinates(before, frac)
    assert max_shift(before, after) == pytest.approx(0.09, abs=1e-9)


def test_atoms_of_different_parts_sharing_a_label_are_paired_by_part():
    head = [
        "TITL t",
        "CELL 0.71073 10 10 10 90 90 90",
        "ZERR 1 0 0 0 0 0 0",
        "LATT -1",
        "SFAC C H",
        "UNIT 1 1",
        "FVAR 1 0.5",
    ]
    conformers = [
        "PART 1",
        "C1 1 0.10 0.10 0.10 21.0 0.02",
        "PART 2",
        "C1 1 0.40 0.40 0.40 -21.0 0.02",
        "PART 0",
    ]
    before = parse_shelx("\n".join([*head, *conformers, "HKLF 4", "END"]))
    moved = [line.replace("0.10 0.10 0.10", "0.101 0.10 0.10") for line in conformers]
    after = parse_shelx("\n".join([*head, *moved, "H1 2 0.5 0.5 0.5 11.0 0.02", "HKLF 4", "END"]))
    assert max_shift(before, after) == pytest.approx(0.01, abs=1e-9)


def test_a_hydrogen_on_a_symmetry_copy_of_its_parent_gets_that_parent_and_distance():
    structure = parse_shelx(
        "\n".join(
            [
                "TITL t",
                "CELL 0.71073 10 10 10 90 90 90",
                "ZERR 1 0 0 0 0 0 0",
                "LATT 1",
                "SFAC C H",
                "UNIT 1 1",
                "FVAR 1",
                "C1 1 0.05 0.05 0.05 11.0 0.02",
                "C2 1 0.6 0.6 0.6 11.0 0.02",
                "H1 2 -0.15 -0.05 -0.05 11.0 0.02",
                "HKLF 4",
                "END",
            ]
        )
    )
    assert xh_distances(structure) == pytest.approx({"C1-H1": 1.0})
