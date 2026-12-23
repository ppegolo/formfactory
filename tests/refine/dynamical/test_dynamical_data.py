"""CrysAlisPro readers and multi-crystal bookkeeping of the dynamical data layer."""

from __future__ import annotations

import re

import numpy as np
import pytest
import torch
from _dynamical_fixtures import PETS_FILE, toy_data, toy_model, toy_structure
from helpers import DATA as GLYCINE_DATA

from formfactory.core.errors import InputError
from formfactory.refine.compatibility import check
from formfactory.refine.dynamical import workflow
from formfactory.refine.dynamical.data import (
    EDData,
    index_sphere,
    merge_ed_data,
    read_crysalis_dyn,
    read_crysalis_od,
    read_pets_dyn,
)
from formfactory.refine.dynamical.jana_io import JanaZone, apply_jana_geometry
from formfactory.refine.dynamical.model import DynamicalModel
from formfactory.refine.dynamical.settings import DynamicalSettings
from formfactory.refine.dynamical.workflow import (
    _apply_jana,
    _unused_jana_frames,
    read_ed_data,
)
from formfactory.refine.options import D, resolve
from formfactory.structure.cell import Cell
from formfactory.structure.shelx import read_shelx

DATA = GLYCINE_DATA.parent / "crysalis"


def _parameters(cell):
    return np.r_[cell.lengths, cell.angles]


def test_read_crysalis_dyn_fixture():
    data = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    assert data.n_frames == 3
    assert len(data.hkl) == 9
    assert data.wavelength == 0.0251
    assert data.zone_axis_basis == "reciprocal"
    # the _cell_oxdiff_* cell, not the rounded _cell_* one
    assert np.allclose(
        _parameters(data.cell), [5.8283, 6.87094, 21.13643, 89.99986, 89.99978, 90.00009]
    )
    frame = data.frames[1]
    assert frame.index == 2
    assert np.allclose(frame.zone_axis, [-0.13784, -0.20980, -1.0])
    assert (frame.precession, frame.alpha) == (1.35, -51.769)
    # fourth reflection row: (0 -1 2), I 242184.48, sigma 1537.25, second frame
    assert tuple(data.hkl[3]) == (0, -1, 2)
    assert data.intensity[3] == 242184.48
    assert data.sigma[3] == 1537.25
    assert data.frame_index[3] == 1
    assert list(data.frame_index) == [0, 0, 0, 1, 1, 1, 2, 2, 2]


def test_read_crysalis_dyn_without_oxdiff_cell_uses_the_plain_cell(tmp_path):
    lines = (DATA / "tyr_dyn.cif_cap").read_text().splitlines()
    path = tmp_path / "plain.cif_cap"
    path.write_text("\n".join(x for x in lines if not x.startswith("_cell_oxdiff")) + "\n")
    cell = read_crysalis_dyn(path).cell
    assert np.allclose(_parameters(cell), [5.83, 6.87, 21.14, 90.0, 90.0, 90.0])


def test_read_crysalis_od_fixture():
    data = read_crysalis_od(DATA / "tyr.cif_od")
    assert data.n_frames == 5
    assert data.zone_axis_basis == "reciprocal"
    assert data.wavelength == 0.0251
    # this reader takes the refined _cell_* cell
    assert np.allclose(_parameters(data.cell), [5.8283, 6.8709, 21.136, 90.0, 90.0, 90.0])
    assert np.array_equal(data.hkl[1], [4, 3, -13])
    # intensities are divided by the file's own scale factor; one global scale is left
    assert data.intensity[1] == pytest.approx(3177.76 / 0.543)
    assert data.sigma[1] == pytest.approx(585.18 / 0.543)
    assert np.array_equal(data.frame_index, np.arange(5))
    assert np.array_equal(data.scale_group, np.zeros(5, dtype=int))
    frame = data.frames[1]
    assert frame.index == 2
    assert frame.alpha == pytest.approx((-54.130 - 53.830) / 2)
    assert frame.precession == pytest.approx((54.130 - 53.830) / 2)
    # mid-angle -53.98 lies 0.62 of the way from frame 3 (mid -54.166) to frame 4 (mid -53.866)
    t3 = np.array([-0.12361, -0.21568, -1.0])
    t4 = np.array([-0.12538, -0.21495, -1.0])
    mix = 0.38 * t3 / np.linalg.norm(t3) + 0.62 * t4 / np.linalg.norm(t4)
    assert np.allclose(frame.zone_axis, mix / np.linalg.norm(mix), atol=1e-12)


@pytest.mark.parametrize(
    ("name", "read"), [("tyr.cif_od", read_crysalis_od), ("tyr_dyn.cif_cap", read_crysalis_dyn)]
)
def test_read_crysalis_reads_the_loop_columns_by_their_tags(tmp_path, name, read):
    head, *loops = (DATA / name).read_text().split("loop_\n")
    reversed_loops = []
    for chunk in loops:
        lines = chunk.splitlines()
        n = sum(line.startswith("_") for line in lines)
        rows = [" ".join(line.split()[::-1]) for line in lines[n:]]
        reversed_loops.append("\n".join([*lines[:n][::-1], *rows]) + "\n")
    path = tmp_path / name
    path.write_text("loop_\n".join([head, *reversed_loops]))
    written, reordered = read(DATA / name), read(path)
    for a, b in zip(written.frames, reordered.frames, strict=True):
        assert [np.asarray(v).tolist() for v in vars(a).values()] == [
            np.asarray(v).tolist() for v in vars(b).values()
        ]
    for field in ("hkl", "intensity", "sigma", "frame_index", "scale_group", "lorentz"):
        np.testing.assert_array_equal(getattr(written, field), getattr(reordered, field))


def test_a_crysalis_loop_without_a_needed_tag_is_refused(tmp_path):
    path = tmp_path / "tyr_dyn.cif_cap"
    path.write_text((DATA / "tyr_dyn.cif_cap").read_text().replace("_refln_index_k", "_refln_k"))
    with pytest.raises(InputError, match="no _refln_index_k in the loop of _refln_intensity_meas"):
        read_crysalis_dyn(path)


def test_read_ed_data_picks_the_reader_from_the_suffix():
    assert read_ed_data([DATA / "tyr_dyn.cif_cap"]).zone_axis_basis == "reciprocal"
    assert read_ed_data([DATA / "tyr.cif_od"]).scale_group is not None
    assert read_ed_data([DATA / "tyr_dyn.cif_cap"], "crysalis").n_frames == 3
    assert read_ed_data([DATA / "tyr_dyn.cif_cap"] * 2).n_frames == 6


def test_a_file_of_another_format_is_refused_with_its_name(tmp_path):
    cap = DATA / "tyr_dyn.cif_cap"
    with pytest.raises(
        InputError,
        match="^"
        + re.escape(f"{cap} has no loop of _diffrn_zone_axis_u: is it a PETS2 _dyn.cif_pets file?"),
    ):
        read_ed_data([cap], "pets")
    short = tmp_path / "short.cif_pets"
    short.write_text("data_x\n_cell_length_a 5.0\n")
    with pytest.raises(InputError, match=re.escape(f"{short} has no _cell_length_b")):
        read_ed_data([short])
    text = tmp_path / "text.cif_od"
    text.write_text("not a cif\n")
    with pytest.raises(InputError, match=re.escape(f"{text} is not a CrysAlisPro .cif_od file")):
        read_ed_data([text])


def test_an_unknown_suffix_needs_a_format(tmp_path):
    path = tmp_path / "frames.hkl"
    path.write_text(PETS_FILE)
    with pytest.raises(InputError, match="format of a .hkl file is not known.*--format"):
        read_ed_data([path])
    named = tmp_path / "frames.cif_pets"
    named.write_text(PETS_FILE)
    np.testing.assert_array_equal(read_ed_data([path], "pets").hkl, read_ed_data([named]).hkl)


def _two_crystals() -> tuple[EDData, EDData]:
    first = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second.intensity = second.intensity * 2
    return first, second


def test_merge_ed_data_concatenates_and_renumbers():
    first, second = _two_crystals()
    merged = merge_ed_data([first, second])
    assert merged.n_frames == 6
    assert list(merged.crystals) == [0, 0, 0, 1, 1, 1]
    assert np.array_equal(merged.hkl, np.vstack([first.hkl, second.hkl]))
    assert np.array_equal(merged.intensity, np.concatenate([first.intensity, second.intensity]))
    assert np.array_equal(merged.frame_index, np.repeat(np.arange(6), 3))
    # the frame that a reflection of the second crystal points to is that crystal's own
    last = merged.frames[merged.frame_index[-1]]
    assert last is second.frames[2]
    assert merged.zone_axis_basis == "reciprocal"
    assert np.array_equal(merged.cell, first.cell)


def test_merge_keeps_the_scale_groups_of_each_crystal():
    first, second = read_crysalis_od(DATA / "tyr.cif_od"), read_crysalis_od(DATA / "tyr.cif_od")
    merged = merge_ed_data([first, second])
    assert len(np.unique(merged.groups)) == len(np.unique(first.groups)) + len(
        np.unique(second.groups)
    )
    assert np.array_equal(merged.groups, np.r_[first.groups, second.groups + 1])
    plain = merge_ed_data(list(_two_crystals()))
    assert np.array_equal(plain.groups, plain.frame_index)


def test_merged_rotation_axis_is_fitted_per_crystal():
    first = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    # the second crystal sits on the holder rotated by 90 deg about c: same frames, other axis
    for frame in second.frames:
        frame.zone_axis = np.array([-frame.zone_axis[1], frame.zone_axis[0], frame.zone_axis[2]])
    second.cell = first.cell
    merged = merge_ed_data([first, second])
    axis0, axis1 = merged.rotation_axis(0), merged.rotation_axis(1)
    assert np.allclose(axis0, first.rotation_axis())
    assert np.allclose(axis1, second.rotation_axis())
    assert not np.allclose(axis0, axis1)


def test_merge_keeps_the_frozen_axis_of_each_crystal():
    first = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second.cell = first.cell
    first.frozen_axis, second.frozen_axis = np.array([1.0, 0, 0]), np.array([0, 1.0, 0])
    merged = merge_ed_data([first, second])
    assert np.allclose(merged.rotation_axis(0), first.frozen_axis)
    assert np.allclose(merged.rotation_axis(1), second.frozen_axis)
    assert not np.allclose(merged.rotation_axis(0), merged.rotation_axis(1))


def test_merge_reads_each_crystal_in_its_own_cell():
    first = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    second = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    a, b, c, alpha, beta, gamma = (*first.cell.lengths, *first.cell.angles)
    second.cell = Cell.from_parameters(1.01 * a, 0.99 * b, c, alpha, beta + 1.0, gamma)
    for parts in ([first, second], [second, first]):
        merged = merge_ed_data(parts)
        for k, part in enumerate(parts):
            np.testing.assert_allclose(
                merged.beam_directions()[merged.crystals == k], part.beam_directions(), atol=1e-12
            )
            np.testing.assert_allclose(merged.rotation_axis(k), part.rotation_axis(), atol=1e-12)


def test_merge_names_the_cells_when_the_crystals_differ(caplog):
    first, second = _two_crystals()
    with caplog.at_level("WARNING", logger="formfactory"):
        merge_ed_data([first, second])
    assert not caplog.records
    a, b, c, alpha, beta, gamma = (*first.cell.lengths, *first.cell.angles)
    second.cell = Cell.from_parameters(a, b, 1.001 * c, alpha, beta, gamma)
    with caplog.at_level("WARNING", logger="formfactory"):
        merge_ed_data([first, second])
    [record] = caplog.records
    assert record.message.startswith(f"the cells of the crystals differ, {a:.4f} ")
    assert f"{1.001 * c:.4f}" in record.message
    assert record.message.endswith("calculated in the cell of the first")


def test_merge_refuses_crystals_measured_at_different_wavelengths():
    first, second = _two_crystals()
    second.wavelength = 1.01 * first.wavelength
    with pytest.raises(InputError, match="different wavelengths"):
        merge_ed_data([first, second])


def test_the_lorentz_factor_applies_only_to_the_crystals_whose_data_carry_it():
    plain, corrected = toy_data(), toy_data()
    corrected.lorentz = np.ones(corrected.n_frames, dtype=bool)
    merged = toy_model(300.0, data=merge_ed_data([plain, corrected])).lorentz_factor
    alone = toy_model(300.0, data=corrected).lorentz_factor
    half = len(merged) // 2
    assert torch.equal(merged[:half], torch.ones(half, dtype=merged.dtype))
    assert torch.equal(merged[half:], alone)
    assert not torch.allclose(alone, torch.ones_like(alone))


def test_jana_geometry_without_correction_keeps_the_beams_of_reciprocal_basis_data():
    data = read_crysalis_dyn(DATA / "tyr_dyn.cif_cap")
    beams = data.beam_directions()
    zones = [
        JanaZone(
            zone_axis=np.linalg.solve(data.cell.matrix.T, n),
            alpha=f.alpha,
            used=True,
            phi=0.0,
            theta=0.0,
        )
        for f, n in zip(data.frames, beams, strict=True)
    ]
    np.testing.assert_allclose(
        apply_jana_geometry(data, zones).beam_directions(), beams, atol=1e-12
    )


def _toy_parts() -> tuple[EDData, EDData]:
    """The data of the two-frame toy crystal, twice."""
    return toy_data(), toy_data()


def test_two_crystal_model_matches_one_crystal_models_of_each_thickness():
    """Crystals share the structure but have a thickness each: the merged model's intensities
    are the one-crystal intensities at crystal 0's and crystal 1's thickness, in data order."""
    single = {t: toy_model(t, g_max=0.2) for t in (300.0, 450.0)}
    parts = _toy_parts()
    merged = merge_ed_data(list(parts))
    two = DynamicalModel(
        single[300.0].structure,
        merged,
        settings=single[300.0].settings,
        device="cpu",
        thickness=[300.0, 450.0],
    )
    with torch.no_grad():
        calc = two.intensities(checkpoint=False)
        expected = torch.cat([single[t].intensities(checkpoint=False) for t in (300.0, 450.0)])
    assert torch.allclose(calc, expected, rtol=1e-10, atol=0.0)
    half = len(expected) // 2
    assert not torch.allclose(expected[:half], expected[half:], rtol=1e-3)


def test_one_thickness_for_all_crystals_is_the_same_as_one_crystal():
    single = toy_model(300.0, g_max=0.2)
    merged = merge_ed_data(list(_toy_parts()))
    two = DynamicalModel(
        single.structure, merged, settings=single.settings, device="cpu", thickness=300.0
    )
    assert two.thickness.shape == (2,)
    with torch.no_grad():
        one = single.intensities(checkpoint=False)
        calc = two.intensities(checkpoint=False)
    assert torch.allclose(calc, torch.cat([one, one]), rtol=1e-10, atol=0.0)


def _m42(blocks: dict[str, list[tuple[float, float, str]]]) -> str:
    """A ``.m42`` with one zone per (alpha, beta, used) entry in each block, axis along x+z."""
    out = []
    for name, zones in blocks.items():
        out.append(f"Refblock {name}")
        for k, (alpha, beta, used) in enumerate(zones, 1):
            axis = f"{0.01 * k:9.6f}{0.0:9.6f}{1.0:9.6f}"
            out += [
                f"# Zone {k} 10.0",
                f"{axis}{alpha:9.5f}{beta:9.6f}{1.0:9.6f}      {used}   1",
                " 100.0 300.0 0.000000 0.000000                        1100",
                " 0.000000 0.000000                                          00",
            ]
    return "\n".join(out) + "\n"


@pytest.fixture
def two_crystal_inputs(tmp_path):
    paths = []
    for name in ("a", "b"):
        path = tmp_path / f"{name}_dyn.cif_pets"
        path.write_text(PETS_FILE)
        paths.append(path)
    m42 = tmp_path / "x.m42"
    m42.write_text(
        _m42(
            {
                "Block1": [(-5.0, 0.1, "T"), (-4.0, 0.2, "F")],
                "Block2": [(7.0, 0.3, "T"), (8.0, 0.4, "T")],
            }
        )
    )
    return paths, m42


def test_apply_jana_takes_each_crystals_geometry_from_its_own_block(two_crystal_inputs):
    paths, m42 = two_crystal_inputs
    opts = resolve(D, {"jana_m42": str(m42), "jana_blocks": "Block2,Block1"})
    data = _apply_jana([read_ed_data([p]) for p in paths], opts)
    assert list(data.crystals) == [0, 0, 1, 1]
    assert [f.alpha for f in data.frames] == [7.0, 8.0, -5.0, -4.0]
    # per-crystal data are those of the files, frames renumbered across crystals
    one = read_pets_dyn(paths[0])
    assert np.array_equal(data.frame_index, np.concatenate([one.frame_index, one.frame_index + 2]))
    assert np.array_equal(data.hkl, np.vstack([one.hkl, one.hkl]))


def test_jana_blocks_read_every_data_file_once(two_crystal_inputs, monkeypatch):
    paths, m42 = two_crystal_inputs
    read = []
    monkeypatch.setattr(
        workflow, "read_pets_dyn", lambda path: read.append(path) or read_pets_dyn(path)
    )
    monkeypatch.setattr(workflow, "build_model", lambda structure, data, *args, **kwargs: data)
    spec = resolve(D, {"jana_m42": str(m42), "jana_blocks": "Block1,Block2"})
    data = workflow._build_dynamical(
        toy_structure(), paths, spec, DynamicalSettings.of(spec), "cpu"
    )
    assert read == paths
    assert [f.alpha for f in data.frames] == [-5.0, -4.0, 7.0, 8.0]


def test_unused_jana_frames_follow_the_block_order(two_crystal_inputs):
    _, m42 = two_crystal_inputs
    for blocks, unused in (("Block1,Block2", {1}), ("Block2,Block1", {3})):
        options = resolve(D, {"jana_m42": str(m42), "jana_blocks": blocks})
        assert _unused_jana_frames(options) == unused


def test_jana_blocks_errors(two_crystal_inputs):
    paths, m42 = two_crystal_inputs
    parts = [read_ed_data([p]) for p in paths]
    with pytest.raises(
        InputError, match="^" + re.escape("--jana-blocks needs one block name per data file") + "$"
    ):
        _apply_jana(parts, resolve(D, {"jana_m42": str(m42), "jana_blocks": "Block1"}))
    with pytest.raises(InputError, match="^several crystals need --jana-blocks$"):
        _apply_jana(parts, resolve(D, {"jana_m42": str(m42)}))
    with pytest.raises(InputError, match="^--jana-blocks needs --jana-m42$"):
        check(
            resolve(D, {"ff": "iam", "jana_blocks": "Block1"}), read_shelx(GLYCINE_DATA / "m.ins")
        )


def test_an_m90_that_matches_no_reflection_is_refused(two_crystal_inputs, tmp_path):
    paths, m42 = two_crystal_inputs
    m90 = tmp_path / "x.m90"
    m90.write_text("garbage line\n")
    opts = resolve(D, {"jana_m42": str(m42), "jana_blocks": "Block1", "jana_m90": str(m90)})
    with pytest.raises(InputError, match="no reflection of the data matches"):
        _apply_jana([read_ed_data(paths[:1])], opts)


def test_a_cif_od_reflection_outside_the_frame_table_is_refused(tmp_path):
    path = tmp_path / "x.cif_od"
    path.write_text(
        (DATA / "tyr.cif_od").read_text().replace("-54.064  -53.764", "-57.064  -56.764")
    )
    with pytest.raises(InputError, match="1 reflections lie outside"):
        read_crysalis_od(path)


def test_a_single_crystal_with_a_block_name_is_not_merged(two_crystal_inputs):
    paths, m42 = two_crystal_inputs
    opts = resolve(D, {"jana_m42": str(m42), "jana_blocks": "Block2"})
    data = _apply_jana([read_ed_data(paths[:1])], opts)
    assert data.n_frames == 2
    assert [f.alpha for f in data.frames] == [7.0, 8.0]
    assert data.crystal is None


@pytest.mark.full
def test_index_sphere_matches_brute_force_on_oblique_cells():
    mesh = np.mgrid[-80:81, -80:81, -80:81].reshape(3, -1).T
    for parameters in ((20, 10, 15, 90, 110, 90), (12, 13, 14, 80, 100, 70)):
        b = Cell.from_parameters(*parameters).inverse
        hkl, limit = index_sphere(b, 3.8)
        expected = mesh[np.linalg.norm(mesh @ b.T, axis=1) <= 3.8]
        assert np.abs(expected).max() < 80
        assert sorted(map(tuple, hkl)) == sorted(map(tuple, expected))
        assert (np.abs(hkl).max(axis=0) <= limit).all()


@pytest.mark.parametrize("name", ["frames.cif_pets", "tyr.cif_od", "tyr_dyn.cif_cap"])
@pytest.mark.parametrize("index", ["?", "1.8"])
def test_dynamical_cif_refuses_invalid_miller_indices(tmp_path, name, index):
    text = PETS_FILE if name == "frames.cif_pets" else (DATA / name).read_text()
    lines = text.splitlines()
    row = lines.index("_refln_index_h") + 1
    while lines[row].startswith("_"):
        row += 1
    _, rest = lines[row].split(maxsplit=1)
    lines[row] = f"{index} {rest}"
    path = tmp_path / name
    path.write_text("\n".join(lines) + "\n")
    with pytest.raises(InputError, match=rf"{re.escape(name)}: Miller indices"):
        read_ed_data([path])
