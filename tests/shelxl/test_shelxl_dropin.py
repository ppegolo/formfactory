"""``formfactory-shelxl``, the SHELXL drop-in that adds the ML ``ABIN`` term (for ShelXle etc.)."""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest
from _workspace import L_MODEL, RELEASED, SHELXL_BIN, model_gated, shelxl_gated
from helpers import DATA, StoredDensity, electron_sfac, parse_lst

from formfactory._cli.dropin import main
from formfactory.core.settings import Settings, config_path, machine_settings, read_config
from formfactory.shelxl.convergence import TERM_TOLERANCE
from formfactory.shelxl.instructions import with_abin

STAMP = "    created by SHELXL-2025/1 at 12:00:01 on 23-Nov-2026"  # under TITL in a .res


@pytest.mark.skipif(os.name == "nt", reason="the simulated SHELXL is a script")
def test_an_unmocked_exec_fails_the_test_instead_of_replacing_it(
    tmp_path, fake_shelxl, monkeypatch
):
    from formfactory.shelxl.program import run_shelxl

    monkeypatch.setenv("FORMFACTORY_SHELXL", fake_shelxl)
    monkeypatch.chdir(tmp_path)
    (tmp_path / "g.ins").touch()
    message = "os.exec* would replace the test process; mock it"
    with pytest.raises(AssertionError, match=f"^{re.escape(message)}$"):
        run_shelxl(tmp_path / "g.ins", replace=True)


def test_with_abin_goes_after_unit_once():
    text = "TITL t\nCELL 0.71 5 6 7 90 90 90\nSFAC C H\nUNIT 4 =\n 8\nL.S. 4\nHKLF 4\nEND\n"
    out = with_abin(text)
    assert out.splitlines()[3:6] == ["UNIT 4 =", " 8", "ABIN"]
    assert with_abin(out) == out


@shelxl_gated
@model_gated
def test_one_call_writes_the_abin_term_and_refines_below_iam(tmp_path):
    """One ``formfactory-shelxl g`` call: ``g.fab`` is the ML - IAM difference, and SHELXL with it
    reaches a lower R1 than the same SHELXL run on the spherical model alone."""
    from formfactory.model.model import load_density_model
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import aspherical_term

    text = (DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 10")
    for run in ("iam", "ml"):
        (tmp_path / run).mkdir()
        (tmp_path / run / "g.ins").write_text(text)
        shutil.copy(DATA / "m08.hkl", tmp_path / run / "g.hkl")
    subprocess.run([SHELXL_BIN, "g"], cwd=tmp_path / "iam", check=True, capture_output=True)
    env = {
        **os.environ,
        "FORMFACTORY_MODEL": str(L_MODEL),
        "FORMFACTORY_SHELXL": SHELXL_BIN,
        "CUDA_VISIBLE_DEVICES": "",
    }
    subprocess.run(
        [sys.executable, "-m", "formfactory._cli.dropin", "g"],
        cwd=tmp_path / "ml",
        env=env,
        check=True,
        capture_output=True,
    )

    hkl = np.unique(read_hkl(tmp_path / "ml" / "g.hkl").hkl, axis=0)
    expected = aspherical_term(
        read_shelx(tmp_path / "ml" / "g.ins"),
        hkl,
        load_density_model(str(L_MODEL), "cpu"),
        settings=Settings.resolve(device="cpu"),
    )
    fab = np.loadtxt(tmp_path / "ml" / "g.fab")
    assert np.array_equal(fab[:, :3].astype(int), hkl)
    np.testing.assert_allclose(fab[:, 3] + 1j * fab[:, 4], expected, atol=1e-3)
    assert "ABIN" in (tmp_path / "ml" / "g.ins").read_text().split()
    assert parse_lst(tmp_path / "ml" / "g.lst")["R1"] < parse_lst(tmp_path / "iam" / "g.lst")["R1"]


def test_configure_writes_settings_that_the_environment_overrides(tmp_path, monkeypatch, capsys):
    model, shelxl = tmp_path / "m.pt", tmp_path / ("shelxl.exe" if os.name == "nt" else "shelxl")
    model.touch()
    shelxl.touch(mode=0o755)
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "cfg" / "shelxl.toml"))
    for var in ("FORMFACTORY_MODEL", "FORMFACTORY_SHELXL", "FORMFACTORY_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(sys, "argv", [str(tmp_path / "bin" / "formfactory-shelxl")])
    main(["--configure", "--model", str(model), "--shelxl", str(shelxl)])
    main(["--configure", "--device", "cuda"])
    assert read_config() == {"model": str(model), "shelxl": str(shelxl), "device": "cuda"}
    out = capsys.readouterr().out
    assert str(config_path()) in out
    assert out.splitlines()[-1].endswith(f"ShelXle to: {tmp_path / 'bin' / 'formfactory-shelxl'}")
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    assert machine_settings({})["device"] == ("cpu", "environment")


@pytest.mark.full
def test_a_call_needs_no_environment_variables_once_configured(tmp_path, tiny_model, fake_shelxl):
    (tmp_path / "ml").mkdir()
    (tmp_path / "ml" / "g.ins").write_text((DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 1"))
    shutil.copy(DATA / "m08.hkl", tmp_path / "ml" / "g.hkl")
    env = {k: v for k, v in os.environ.items() if not k.startswith("FORMFACTORY_")}
    env |= {"FORMFACTORY_CONFIG": str(tmp_path / "shelxl.toml"), "CUDA_VISIBLE_DEVICES": ""}
    run = [sys.executable, "-m", "formfactory._cli.dropin"]
    subprocess.run(
        [*run, "--configure", "--model", str(tiny_model), "--shelxl", fake_shelxl],
        env=env,
        check=True,
        capture_output=True,
    )
    subprocess.run([*run, "g"], cwd=tmp_path / "ml", env=env, check=True, capture_output=True)
    assert (tmp_path / "ml" / "g.fab").exists()
    assert (tmp_path / "ml" / "g.res").exists()


def _dropin(cwd, **env):
    base = {k: v for k, v in os.environ.items() if not k.startswith("FORMFACTORY_")}
    return subprocess.run(
        [sys.executable, "-m", "formfactory._cli.dropin", "g"],
        cwd=cwd,
        env={**base, "CUDA_VISIBLE_DEVICES": "", **env},
        capture_output=True,
        text=True,
    )


@pytest.fixture
def fake_setup(tmp_path):
    """A directory with ``g.ins``/``g.hkl``, a placeholder model and an executable for SHELXL."""
    (tmp_path / "g.ins").write_text((DATA / "m.ins").read_text())
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    (tmp_path / "model.pt").touch()
    return tmp_path, {
        "FORMFACTORY_MODEL": str(tmp_path / "model.pt"),
        "FORMFACTORY_SHELXL": sys.executable,
        "FORMFACTORY_CONFIG": str(tmp_path / "none.toml"),
    }


def _one_line_error(result, message):
    assert result.returncode == 1
    assert result.stdout.splitlines() == [f"formfactory-shelxl: {message}"]
    assert "Traceback" not in result.stderr


def _call(tmp_path, monkeypatch, capsys):
    import formfactory.shelxl.program as program

    monkeypatch.setattr(program, "run_shelxl", lambda *args, **kwargs: None)
    monkeypatch.chdir(tmp_path)
    for var in ("FORMFACTORY_MODEL", "FORMFACTORY_DEVICE"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setenv("FORMFACTORY_SHELXL", sys.executable)
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    capsys.readouterr()
    try:
        main(["g"])
        code = 0
    except SystemExit as stop:
        code = stop.code
    return code, capsys.readouterr().out.splitlines()


@pytest.mark.full
def test_a_named_model_is_downloaded_once_and_then_read_from_the_cache(
    fake_setup, tiny_model, hub, loads, monkeypatch, capsys
):
    tmp_path, env = fake_setup
    hub.model = tiny_model
    code, lines = _call(tmp_path, monkeypatch, capsys)
    assert code == 0 and hub.downloads == 1
    assert lines[0] == (
        "formfactory-shelxl: downloading density model pet-rho-omol-l (2 MB, "
        f"{RELEASED}) from huggingface.co/lab-cosmo/pet-rho to "
        f"{hub.cache}; later runs use this copy"
    )
    assert (hub.cache / "models" / RELEASED).exists()
    assert (tmp_path / "g.fab").exists()
    hub.online = False
    code, lines = _call(tmp_path, monkeypatch, capsys)
    assert code == 0 and hub.downloads == 1
    assert not any("downloading" in line for line in lines)


@pytest.mark.full
def test_no_network_and_no_cache_stops_with_one_line_on_how_to_fetch_the_model(
    fake_setup, hub, monkeypatch, capsys
):
    tmp_path, env = fake_setup
    hub.online = False
    code, lines = _call(tmp_path, monkeypatch, capsys)
    assert code == 1
    assert lines == [
        f"formfactory-shelxl: downloading density model pet-rho-omol-l ({RELEASED}) from "
        f"huggingface.co/lab-cosmo/pet-rho to {hub.cache}; later runs use this copy",
        f"formfactory-shelxl: density model pet-rho-omol-l: cannot download models/{RELEASED} from "
        "huggingface.co/lab-cosmo/pet-rho (no connection to huggingface.co); on a machine with "
        "internet run formfactory fetch-model pet-rho-omol-l --to DIR, copy the file here and "
        "set model to it",
    ]
    assert not (hub.cache / "models").exists()
    env["FORMFACTORY_MODEL"] = str(tmp_path / "absent.pt")
    _one_line_error(
        _dropin(tmp_path, **env),
        f"density model {tmp_path / 'absent.pt'} does not exist and is not a model name "
        "(pet-rho-omol-l)",
    )


@pytest.mark.full
def test_missing_shelxl_and_input_files(fake_setup):
    tmp_path, env = fake_setup
    _one_line_error(
        _dropin(tmp_path, **{**env, "FORMFACTORY_SHELXL": str(tmp_path / "nope")}),
        f"SHELXL {tmp_path / 'nope'} does not exist; run formfactory configure --shelxl PATH",
    )
    (tmp_path / "g.hkl").unlink()
    _one_line_error(_dropin(tmp_path, **env), f"g.hkl not found in {tmp_path}")
    (tmp_path / "g.ins").unlink()
    _one_line_error(_dropin(tmp_path, **env), f"g.ins not found in {tmp_path}")


@pytest.mark.full
def test_unsupported_element_and_unreadable_instructions(fake_setup):
    tmp_path, env = fake_setup
    text = (tmp_path / "g.ins").read_text()
    (tmp_path / "g.ins").write_text(text.replace("SFAC  O  N  C  H", "SFAC  O  N  C  ES"))
    _one_line_error(_dropin(tmp_path, **env), "no scattering data for element ES (SFAC of g.ins)")
    (tmp_path / "g.ins").write_text(text.replace("CELL ", "CELL x "))
    _one_line_error(
        _dropin(tmp_path, **env),
        "g.ins: cannot read the instruction 'CELL x 0.7107 "
        "5.0870 11.7730 5.4600 90.0000 111.9900 90.0000': the wavelength x is not a "
        "number",
    )
    (tmp_path / "g.ins").write_text(text)
    (tmp_path / "g.fab.json").write_text("")
    _one_line_error(_dropin(tmp_path, **env), "g.fab.json is not valid JSON; delete it and g.fab")
    (tmp_path / "g.fab.json").unlink()
    (tmp_path / "g.ins").chmod(0)
    try:
        result = _dropin(tmp_path, **env)
        debug = _dropin(tmp_path, FORMFACTORY_DEBUG="1", **env)
    finally:
        (tmp_path / "g.ins").chmod(0o644)
    assert result.stdout.startswith("formfactory-shelxl: PermissionError: ")
    assert result.stdout.endswith(" (FORMFACTORY_DEBUG=1 for the traceback)\n")
    assert "Traceback" in debug.stderr


@pytest.mark.full
def test_the_call_reports_what_it_computed(tmp_path, tiny_model, fake_shelxl):
    from formfactory.structure.shelx import read_hkl, read_shelx

    (tmp_path / "g.ins").write_text((DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 1"))
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    result = _dropin(
        tmp_path,
        FORMFACTORY_MODEL=str(tiny_model),
        FORMFACTORY_SHELXL=fake_shelxl,
        FORMFACTORY_CONFIG=str(tmp_path / "none.toml"),
        PYTHONWARNINGS="default",
    )
    n_atoms = len(read_shelx(tmp_path / "g.ins").atoms)
    n_hkl = len(np.unique(read_hkl(tmp_path / "g.hkl").hkl, axis=0))
    first = result.stdout.splitlines()[0]
    assert first.startswith(
        f"formfactory-shelxl: aspherical term for {n_atoms} atoms, {n_hkl} reflections (xray, "
    )
    assert "SHELXL" in result.stdout
    assert not re.search(r"\w+Warning", result.stderr)


def _updates(tmp_path, tiny_model, fake_shelxl, shifts):
    """Calls on ``g`` as ShelXle makes them (the ``.res`` of one becomes the ``.ins`` of the next),
    starting from a model SHELXL has refined, SHELXL moving the first atom by ``shifts`` (Å), one
    entry per call; returns the convergence line of each call after the first."""
    (tmp_path / "g.ins").write_text(
        (DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 1")
        + "REM R1 =  0.0500 for    100 Fo > 4sig(Fo)  and  0.0600 for all    120 data\n"
    )
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    env = {
        "FORMFACTORY_MODEL": str(tiny_model),
        "FORMFACTORY_SHELXL": fake_shelxl,
        "FORMFACTORY_CONFIG": str(tmp_path / "none.toml"),
        "FAKE_SHELXL_SHIFTS": ",".join(map(str, shifts)),
    }
    lines = []
    for call in range(len(shifts)):
        if call:
            shutil.copy(tmp_path / "g.res", tmp_path / "g.ins")
        stdout = _dropin(tmp_path, **env).stdout.splitlines()
        lines += [line for line in stdout if "since the last update" in line]
    return lines


@pytest.mark.full
def test_the_convergence_line_reports_the_shift_and_judges_by_the_term(
    tmp_path, tiny_model, fake_shelxl
):
    big, small = _updates(tmp_path, tiny_model, fake_shelxl, [0.004, 0.0004, 0.0])
    assert "largest shift 0.0040 Å (O1)" in big
    assert "largest shift 0.0004 Å (O1)" in small
    for line in (big, small):
        change = float(re.search(r"term changed by ([\d.]+) %", line).group(1))
        assert line.endswith("; converged") == (change < 100 * TERM_TOLERANCE)


@shelxl_gated
def test_a_merohedral_twin_gets_the_term_at_the_partner_indices(tmp_path, tiny_model):
    """SHELXL looks up the ``ABIN`` term of each twin component at its own index and stops
    when one is missing; the term at a partner index is the untwinned structure's."""
    from formfactory.model.model import load_density_model
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import aspherical_term

    text = (DATA / "twin.ins").read_text().replace("L.S. 0", "L.S. 1")
    (tmp_path / "g.ins").write_text(text)
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    _dropin(
        tmp_path,
        FORMFACTORY_MODEL=str(tiny_model),
        FORMFACTORY_SHELXL=SHELXL_BIN,
        FORMFACTORY_CONFIG=str(tmp_path / "none.toml"),
    )
    fab = np.loadtxt(tmp_path / "g.fab")
    hkl = fab[:, :3].astype(int)
    observed = np.unique(read_hkl(tmp_path / "g.hkl").hkl, axis=0)
    assert {tuple(h) for h in -observed * np.array([1, 1, -1])} <= {tuple(h) for h in hkl}
    assert parse_lst(tmp_path / "g.lst")["R1"] is not None
    untwinned = [line for line in text.splitlines() if line.split()[:1] not in (["TWIN"], ["BASF"])]
    (tmp_path / "plain.ins").write_text("\n".join(untwinned))
    expected = aspherical_term(
        read_shelx(tmp_path / "plain.ins"),
        hkl,
        load_density_model(str(tiny_model), "cpu"),
        settings=Settings.resolve(device="cpu"),
    )
    np.testing.assert_allclose(fab[:, 3] + 1j * fab[:, 4], expected, atol=1e-3)


@pytest.mark.full
def test_a_twin_with_extinction_gets_the_same_term_as_without(tmp_path, tiny_model):
    from formfactory.shelxl.abin import make_fab

    text = (DATA / "twin.ins").read_text()
    for name, cards in (("exti", "EXTI 0.1"), ("plain", "")):
        (tmp_path / name).mkdir()
        (tmp_path / name / "g.ins").write_text(text.replace("SWAT 0.5 0.3", cards))
        shutil.copy(DATA / "m08.hkl", tmp_path / name / "g.hkl")
        make_fab(tmp_path / name / "g.ins", Settings.resolve(model=str(tiny_model), device="cpu"))
    exti, plain = (np.loadtxt(tmp_path / name / "g.fab") for name in ("exti", "plain"))
    assert len(exti) > 0
    np.testing.assert_array_equal(exti, plain)


@pytest.mark.full
def test_a_protein_sized_call_announces_that_it_takes_minutes(fake_setup):
    tmp_path, env = fake_setup
    atoms = "".join(
        f"C{i + 100} 3 0.{i % 90 + 10:02d}0000 0.200000 0.300000 11.00000 0.02000\n"
        for i in range(400)
    )
    text = (tmp_path / "g.ins").read_text()
    (tmp_path / "g.ins").write_text(text.replace("HKLF 4", atoms + "HKLF 4"))
    result = _dropin(tmp_path, **env)
    first = result.stdout.splitlines()[0]
    assert first == (
        "formfactory-shelxl: 410 atoms: the aspherical term takes minutes on device "
        "cpu and a few GB of memory"
    )


@pytest.fixture
def stub_term(fake_setup, monkeypatch):
    """``fake_setup`` run in-process, with a constant ML term and no SHELXL run."""
    import formfactory.model.model as density
    import formfactory.shelxl.program as shelxl_run
    import formfactory.tables.fab as fab_table

    tmp_path, env = fake_setup
    for key, value in env.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        density, "load_density_model", lambda path, device: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(shelxl_run, "run_shelxl", lambda ins, **kwargs: None)
    term = 0.5 + 0.25j
    monkeypatch.setattr(
        fab_table,
        "aspherical_term",
        lambda structure, hkl, model, **kwargs: np.full(len(hkl), term),
    )
    return tmp_path, term


@pytest.mark.parametrize("abin", [True, False])
def test_a_user_mask_is_kept_and_the_ml_term_added_to_it(stub_term, abin):
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import fab_lookup, read_fab

    tmp_path, term = stub_term
    shutil.copy(DATA / "mask.fab", tmp_path / "g.mask.fab")
    if abin:
        (tmp_path / "g.ins").write_text(with_abin((tmp_path / "g.ins").read_text()))
    hkl = np.unique(read_hkl(tmp_path / "g.hkl").hkl, axis=0)
    mask = fab_lookup(read_shelx(tmp_path / "g.ins"), hkl, read_fab(DATA / "mask.fab"))
    for _ in range(2):
        main(["g"])
        assert (tmp_path / "g.mask.fab").read_bytes() == (DATA / "mask.fab").read_bytes()
        written = read_fab(tmp_path / "g.fab")
        assert np.array_equal(written[0], hkl)
        np.testing.assert_allclose(written[1], mask + term, atol=1e-5)


@pytest.mark.parametrize("mask", [False, True])
@pytest.mark.full
def test_a_fab_that_formfactory_did_not_write_is_refused(fake_setup, mask):
    tmp_path, env = fake_setup
    shutil.copy(DATA / "mask.fab", tmp_path / "g.fab")
    if mask:
        shutil.copy(DATA / "mask.fab", tmp_path / "g.mask.fab")
    advice = (
        "delete it"
        if mask
        else "if it is a solvent mask rename it to g.mask.fab, otherwise delete it"
    )
    _one_line_error(
        _dropin(tmp_path, **env),
        f"g.fab was not written by formfactory (it does not match g.fab.json); {advice}",
    )
    assert (tmp_path / "g.fab").read_bytes() == (DATA / "mask.fab").read_bytes()
    assert not (tmp_path / "g.fab.json").exists()


def test_a_fab_that_formfactory_wrote_is_not_a_mask_after_its_record_is_lost(stub_term):
    tmp_path, _ = stub_term
    main(["g"])
    (tmp_path / "g.fab.json").unlink()
    with pytest.raises(SystemExit):
        main(["g"])
    assert not (tmp_path / "g.mask.fab").exists()


@pytest.mark.full
def test_abin_with_free_variables_and_neutron_data_are_refused(fake_setup):
    tmp_path, env = fake_setup
    text = (tmp_path / "g.ins").read_text()
    (tmp_path / "g.ins").write_text(with_abin(text).replace("ABIN", "ABIN 5 6"))
    shutil.copy(DATA / "mask.fab", tmp_path / "g.fab")
    _one_line_error(
        _dropin(tmp_path, **env),
        "ABIN with free variables would scale the ML term too; write plain ABIN "
        "(a mask .fab is already on the absolute scale)",
    )
    (tmp_path / "g.ins").write_text(text.replace("UNIT", "NEUT\nUNIT", 1))
    _one_line_error(
        _dropin(tmp_path, **env),
        "NEUT: the ML term is for X-ray and electron data; refine neutron data with plain SHELXL",
    )


def test_a_failed_call_changes_no_file_and_its_retry_damps_once(stub_term, monkeypatch):
    import formfactory.shelxl.abin as fab
    import formfactory.tables.fab as fab_table
    from formfactory.structure.shelx import read_shelx

    tmp_path, _ = stub_term
    names = ("g.ins", "g.fab", "g.fab.json")
    structure = read_shelx(tmp_path / "g.ins")
    given = Settings.resolve(wavelength=structure.wavelength, damping=0.5)
    fab.make_fab(tmp_path / "g.ins", given)
    (tmp_path / "g.ins").write_text(
        (tmp_path / "g.ins").read_text().replace("0.296158", "0.396158")
    )
    (tmp_path / "clean").mkdir()
    for name in (*names, "g.hkl"):
        shutil.copy(tmp_path / name, tmp_path / "clean" / name)
    stub = fab_table.aspherical_term

    def fail(*args, **kwargs):
        raise MemoryError

    monkeypatch.setattr(fab_table, "aspherical_term", fail)
    before = {name: (tmp_path / name).read_bytes() for name in names}
    with pytest.raises(MemoryError):
        fab.make_fab(tmp_path / "g.ins", given)
    assert {name: (tmp_path / name).read_bytes() for name in names} == before
    monkeypatch.setattr(fab_table, "aspherical_term", stub)
    fab.make_fab(tmp_path / "g.ins", given)
    fab.make_fab(tmp_path / "clean" / "g.ins", given)
    assert (tmp_path / "g.ins").read_bytes() == (tmp_path / "clean" / "g.ins").read_bytes()
    (h4,) = (a for a in read_shelx(tmp_path / "g.ins").atoms if a.label == "H4")
    assert h4.frac[0] == pytest.approx(0.346158)


@pytest.mark.parametrize("card", ["HFIX 137 N3", "HFIX_ALA 137 N3"])
def test_hfix_without_hydrogens_is_a_spherical_run(stub_term, monkeypatch, capsys, card):
    import formfactory.tables.fab as fab_table
    from formfactory.tables.fab import read_fab

    tmp_path, _ = stub_term
    monkeypatch.setattr(
        fab_table, "aspherical_term", lambda *args, **kwargs: pytest.fail("ML term")
    )
    lines = (tmp_path / "g.ins").read_text().splitlines()
    kept = [line for line in lines if not re.match(r"(H\d|AFIX)", line)]
    (tmp_path / "g.ins").write_text("\n".join(kept).replace("FVAR", f"{card}\nFVAR") + "\n")
    main(["g"])
    assert not read_fab(tmp_path / "g.fab")[1].any()
    assert capsys.readouterr().out.startswith("formfactory-shelxl: HFIX: SHELXL adds the hydrogens")


def test_our_warnings_reach_standard_output_and_others_do_not(stub_term, monkeypatch, capsys):
    import logging
    import warnings

    import formfactory.tables.fab as fab_table

    tmp_path, term = stub_term

    def term_with_warnings(structure, hkl, model, **kwargs):
        warnings.warn("from a library", UserWarning, stacklevel=1)
        logging.getLogger("formfactory.model.model").warning(
            "cell: predicted density is off by +5.000 e"
        )
        return np.full(len(hkl), term)

    monkeypatch.setattr(fab_table, "aspherical_term", term_with_warnings)
    main(["g"])
    out = capsys.readouterr().out
    assert "formfactory-shelxl: warning: cell: predicted density is off by +5.000 e\n" in out
    assert "from a library" not in out


def test_warnings_reach_standard_output_before_a_failure(stub_term, monkeypatch, capsys):
    import logging

    import formfactory.tables.fab as fab_table

    def warn_and_fail(structure, hkl, model, **kwargs):
        logging.getLogger("formfactory.model.model").warning(
            "cell: predicted density is off by +5.000 e"
        )
        raise RuntimeError("the term failed")

    monkeypatch.setattr(fab_table, "aspherical_term", warn_and_fail)
    with pytest.raises(SystemExit):
        main(["g"])
    warning, error = capsys.readouterr().out.splitlines()[-2:]
    assert warning == "formfactory-shelxl: warning: cell: predicted density is off by +5.000 e"
    assert error == (
        "formfactory-shelxl: RuntimeError: the term failed (FORMFACTORY_DEBUG=1 for the traceback)"
    )


@pytest.fixture
def calls(stub_term, monkeypatch):
    """``stub_term`` that records the keyword arguments of every ML term it computes."""
    import formfactory.tables.fab as fab_table

    tmp_path, term = stub_term
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    made = []

    def term_and_record(structure, hkl, model, *, settings, dist=None):
        made.append(
            {"radiation": settings.radiation, "device": settings.device, **settings.prediction()}
        )
        return np.full(len(hkl), term)

    monkeypatch.setattr(fab_table, "aspherical_term", term_and_record)
    return tmp_path, made


def test_fab_writes_what_the_dropin_writes(calls):
    from formfactory._cli.cli import main as formfactory

    tmp_path, _ = calls
    (tmp_path / "fab").mkdir()
    for suffix in ("ins", "hkl"):
        shutil.copy(tmp_path / f"g.{suffix}", tmp_path / "fab" / f"g.{suffix}")
    main(["g"])
    os.chdir(tmp_path / "fab")
    formfactory(["fab", "g"])
    for suffix in ("fab", "ins", "fab.json"):
        assert (tmp_path / "fab" / f"g.{suffix}").read_bytes() == (
            tmp_path / f"g.{suffix}"
        ).read_bytes()
    assert "ABIN" in (tmp_path / "g.ins").read_text().split()


@pytest.mark.parametrize("command", ["fab", "dropin"])
def test_fab_and_the_dropin_take_the_instruction_file_for_its_stem(calls, command):
    from formfactory._cli.cli import main as formfactory

    tmp_path, _ = calls
    formfactory(["fab", "g.ins"]) if command == "fab" else main(["g.ins"])
    assert (tmp_path / "g.fab").is_file()
    assert "ABIN" in (tmp_path / "g.ins").read_text().split()


def test_fab_without_ins_beside_a_res_says_to_copy_it(calls, capsys):
    from formfactory._cli.cli import main as formfactory

    tmp_path, _ = calls
    (tmp_path / "g.ins").rename(tmp_path / "g.res")
    with pytest.raises(SystemExit) as stopped:
        formfactory(["fab", "g"])
    assert str(stopped.value) == (
        f"formfactory fab: g.ins not found in {tmp_path}; to go on from "
        "the refined model, copy g.res to g.ins"
    )


def test_no_abin_leaves_the_instructions_without_an_abin_card(calls):
    from formfactory._cli.cli import main as formfactory
    from formfactory.shelxl.instructions import without_abin

    tmp_path, _ = calls
    before = (tmp_path / "g.ins").read_text()
    (tmp_path / "g.ins").write_text(with_abin(before))
    formfactory(["fab", "g", "--no-abin"])
    assert (tmp_path / "g.ins").read_text() == without_abin(with_abin(before)) == before


def test_the_settings_of_the_file_reach_the_term_of_the_dropin_and_of_fab(calls, capsys):
    from formfactory._cli.cli import main as formfactory
    from formfactory.core.settings import structure_keys

    tmp_path, made = calls
    settings = tmp_path / "g.formfactory.yaml"
    settings.write_text("partition: ri\nunit: molecule\ncharge: -1\n")
    main(["g"])
    assert made[-1] == {
        "radiation": "xray",
        "device": "cpu",
        "partition": "ri",
        "unit": "molecule",
        "charge": -1,
        "multiplicity": 1,
    }
    assert (
        capsys.readouterr()
        .out.splitlines()[-1]
        .endswith("; partition=ri (yaml), unit=molecule (yaml), charge=-1 (yaml)")
    )
    settings.write_text("partition: hirshfeld\nunit: molecule\ncharge: -1\nmultiplicity: 3\n")
    formfactory(["fab", "g"])
    assert made[-1] == {
        "radiation": "xray",
        "device": "cpu",
        "partition": "hirshfeld",
        "unit": "molecule",
        "charge": -1,
        "multiplicity": 3,
    }
    record = json.loads((tmp_path / "g.fab.json").read_text())
    assert record["settings"] == {
        "radiation": "xray",
        "partition": "hirshfeld",
        "unit": "molecule",
        "charge": -1,
        "multiplicity": 3,
    }
    assert record["model"]["name"] == "model.pt"
    settings.write_text("water: keep\n")
    with pytest.raises(SystemExit):
        main(["g"])
    keys = ", ".join(f"{key}:" for key in structure_keys())
    assert f"g.formfactory.yaml: the settings are {keys}" in capsys.readouterr().out


def test_model_and_device_flags_reach_the_dropin_as_they_reach_fab(calls, monkeypatch):
    from formfactory._cli.cli import main as formfactory

    tmp_path, made = calls
    monkeypatch.setenv("FORMFACTORY_DEVICE", "auto")
    (tmp_path / "flag.pt").write_bytes(b"another model")
    for run in (lambda flags: main(["g", *flags]), lambda flags: formfactory(["fab", "g", *flags])):
        run(["--model", str(tmp_path / "flag.pt"), "--device", "cpu"])
        assert made[-1]["device"] == "cpu"
        assert json.loads((tmp_path / "g.fab.json").read_text())["model"]["name"] == "flag.pt"
        run([])
        assert made[-1]["device"] == "auto"
        assert json.loads((tmp_path / "g.fab.json").read_text())["model"]["name"] == "model.pt"


def test_deterministic_reaches_the_dropin_as_it_reaches_fab(calls, monkeypatch):
    import formfactory.shelxl.abin as abin
    from formfactory._cli.cli import main as formfactory

    made = []
    monkeypatch.setattr(abin, "make_deterministic", lambda: made.append(True))
    for run in (lambda flags: main(["g", *flags]), lambda flags: formfactory(["fab", "g", *flags])):
        run([])
        run(["--deterministic"])
    assert made == [True, True]


def test_the_dropin_refuses_shelxl_outside_configure(calls, capsys):
    with pytest.raises(SystemExit) as stop:
        main(["g", "--shelxl", "/opt/shelxl"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "formfactory-shelxl: error: --shelxl is a setting: store it with formfactory-shelxl "
        "--configure --shelxl PATH"
    )


def test_a_double_dash_option_the_dropin_does_not_know_is_refused_before_the_update(calls, capsys):
    tmp_path, made = calls
    with pytest.raises(SystemExit) as stop:
        main(["g", "--round", "3", "-t4"])
    assert stop.value.code == 2
    assert capsys.readouterr().err.splitlines()[-1] == (
        "formfactory-shelxl: error: unrecognized arguments: --round (SHELXL's own options start "
        "with a single -)"
    )
    assert not made and not (tmp_path / "g.fab").exists()


def test_fab_refuses_a_setting_of_the_file_that_is_not_accepted(calls):
    from formfactory._cli.cli import main as formfactory

    tmp_path, made = calls
    (tmp_path / "g.formfactory.yaml").write_text("partition: ri\ndamping: 0.5\ncharge: 1\n")
    formfactory(["fab", "g", "--device", "cpu"])
    assert made[-1]["partition"] == "ri" and made[-1]["charge"] == 1
    before = (tmp_path / "g.ins").read_bytes()
    (tmp_path / "g.formfactory.yaml").write_text("damping: 2\n")
    with pytest.raises(SystemExit) as stop:
        formfactory(["fab", "g"])
    assert str(stop.value) == "formfactory fab: g.formfactory.yaml: damping=2: must be in (0, 1]"
    assert (tmp_path / "g.ins").read_bytes() == before


def test_fab_leaves_the_instructions_alone_when_it_refuses(calls):
    from formfactory._cli.cli import main as formfactory

    tmp_path, _ = calls
    (tmp_path / "g.hkl").unlink()
    (tmp_path / "g.formfactory.yaml").write_text("partition: ri\n")
    before = (tmp_path / "g.ins").read_bytes()
    with pytest.raises(SystemExit, match="^formfactory fab: g.hkl not found"):
        formfactory(["fab", "g"])
    assert (tmp_path / "g.ins").read_bytes() == before


def test_electron_data_need_sfac_coefficients_and_keep_the_ones_given(calls, capsys):
    tmp_path, made = calls
    text = (tmp_path / "g.ins").read_text().replace("CELL    0.7107", "CELL    0.02508")
    (tmp_path / "g.ins").write_text(text)
    with pytest.raises(SystemExit):
        main(["g"])
    assert (
        "electron data need the scattering-factor coefficients of C, H, N, O on the SFAC cards"
    ) in capsys.readouterr().out
    assert not made and (tmp_path / "g.ins").read_text() == text
    text = electron_sfac(text)
    (tmp_path / "g.ins").write_text(text)
    main(["g"])
    assert made[-1]["radiation"] == "electron"
    assert text[text.index("SFAC") : text.index("UNIT")] in (tmp_path / "g.ins").read_text()


def test_a_model_object_is_named_by_its_checkpoint(calls, caplog):
    import hashlib
    import logging

    from formfactory.shelxl.abin import make_fab

    tmp_path, _ = calls
    caplog.set_level(logging.INFO)
    for name in ("a.pt", "b.pt"):
        (tmp_path / name).write_text(name)
        caplog.clear()
        make_fab(tmp_path / "g.ins", model=StoredDensity(tmp_path / name))
        assert f"(xray, {name}) in" in caplog.text
        assert json.loads((tmp_path / "g.fab.json").read_text())["model"] == {
            "name": name,
            "sha256": hashlib.sha256(name.encode()).hexdigest(),
        }


def test_damping_moves_the_atoms_part_of_the_way_from_the_last_term(calls):
    from formfactory.structure.shelx import read_shelx

    tmp_path, made = calls
    (tmp_path / "g.formfactory.yaml").write_text("damping: 0.5\n")
    main(["g"])
    before = read_shelx(tmp_path / "g.ins").atoms[0].frac.copy()
    moved = (tmp_path / "g.ins").read_text().replace("-0.168980", "-0.158980")
    (tmp_path / "g.ins").write_text(moved)
    main(["g"])
    after = read_shelx(tmp_path / "g.ins").atoms[0].frac
    np.testing.assert_allclose(after - before, [0.005, 0, 0], atol=1e-6)
    assert len(made) == 2


def test_a_damped_file_in_another_directory_keeps_the_cards_of_its_includes(calls, monkeypatch):
    import formfactory.shelxl.abin as fab
    import formfactory.tables.fab as fab_table

    tmp_path, _ = calls
    (tmp_path / "sub").mkdir()
    lines = (tmp_path / "g.ins").read_text().splitlines(keepends=True)
    disp = [line for line in lines if line.startswith("DISP")]
    (tmp_path / "sub" / "disp.inc").write_text("".join(disp))
    (tmp_path / "sub" / "g.ins").write_text(
        "".join(
            "+disp.inc\n" if line == disp[0] else line for line in lines if line not in disp[1:]
        )
    )
    shutil.copy(tmp_path / "g.hkl", tmp_path / "sub" / "g.hkl")
    cards = []
    monkeypatch.setattr(
        fab_table,
        "aspherical_term",
        lambda structure, hkl, model, **kwargs: (
            cards.append(len(structure.disp_cards)) or np.full(len(hkl), 0.5)
        ),
    )
    settings = Settings.resolve(wavelength=0.7107, damping=0.5)
    fab.make_fab(tmp_path / "sub" / "g.ins", settings)
    moved = (tmp_path / "sub" / "g.ins").read_text().replace("-0.168980", "-0.158980")
    (tmp_path / "sub" / "g.ins").write_text(moved)
    fab.make_fab(tmp_path / "sub" / "g.ins", settings)
    assert cards == [4, 4]


def test_the_abin_term_is_the_difference_of_the_two_structure_factors(tiny_model):
    from formfactory.formfactors.scattering.iam import iam_form_factors
    from formfactory.formfactors.scattering.ml import expansion_form_factors
    from formfactory.formfactors.structurefactor.kernel import StructureFactors
    from formfactory.model.model import load_density_model
    from formfactory.refine.parameters import Constraints, StructureParameters
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import aspherical_term

    structure = read_shelx(DATA / "m.ins")
    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl[:300], axis=0)
    model = load_density_model(str(tiny_model), "cpu")
    q_max = float(np.linalg.norm(structure.cell.q(hkl), axis=1).max())
    sf = StructureFactors(
        structure,
        hkl,
        StructureParameters(
            Constraints.of(structure, riding="translate"), device="cpu", precision="double"
        ),
    )
    f_ml = sf.complex_fc(expansion_form_factors(structure, model, q_max), table_dtype="float64")
    f_iam = sf.complex_fc(iam_form_factors(structure, anomalous=False), table_dtype="float64")
    np.testing.assert_allclose(
        aspherical_term(structure, hkl, model),
        f_ml - f_iam,
        rtol=0,
        atol=1e-10 * np.abs(f_ml).max(),
    )


def test_the_first_update_prints_no_convergence_line_and_the_second_one_does(
    stub_term,
    monkeypatch,
    capsys,
):
    import formfactory.tables.fab as fab_table

    tmp_path, term = stub_term
    scale = iter([1.0, 1.1])
    monkeypatch.setattr(
        fab_table,
        "aspherical_term",
        lambda structure, hkl, model, **kwargs: np.full(len(hkl), term * next(scale)),
    )
    main(["g"])
    assert "since the last update" not in capsys.readouterr().out
    assert "since_last" not in json.loads((tmp_path / "g.fab.json").read_text())
    moved = (tmp_path / "g.ins").read_text().replace("-0.168980", "-0.164980")
    (tmp_path / "g.ins").write_text(moved.replace("\n", f"\n{STAMP}\n", 1))
    main(["g"])
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: since the last update: largest shift 0.0203 Å (O1), aspherical term "
        "changed by 9.1 %; not converged: the term changed by more than 1 %"
    )
    since_last = json.loads((tmp_path / "g.fab.json").read_text())["since_last"]
    assert since_last["atom"] == "O1" and since_last["verdict"] == "changing"
    assert since_last["shift_A"] == pytest.approx(0.004 * 5.0870, abs=1e-9)
    assert since_last["term_change"] == pytest.approx(0.1 / 1.1, rel=1e-5)


def test_the_verdict_rests_on_what_happened_since_the_last_update(stub_term, monkeypatch, capsys):
    tmp_path, _ = stub_term
    ins = tmp_path / "g.ins"
    ins.write_text(
        ins.read_text().replace("\n", f"\n{STAMP}\n", 1)
        + "REM R1 =  0.0500 for    100 Fo > 4sig(Fo)  and  0.0600 for all    120 data\n"
    )
    main(["g"])
    main(["g"])
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: no comparison with the last update: SHELXL has not refined this .ins "
        "since"
    )
    assert json.loads((tmp_path / "g.fab.json").read_text())["since_last"]["verdict"] == (
        "not refined"
    )
    (tmp_path / "other.pt").write_bytes(b"another model")
    monkeypatch.setenv("FORMFACTORY_MODEL", str(tmp_path / "other.pt"))
    ins.write_text(ins.read_text().replace(STAMP, STAMP.replace(":01 ", ":02 ")))
    main(["g"])
    assert (
        capsys.readouterr()
        .out.splitlines()[-1]
        .endswith("; convergence not judged: the last term was computed with another density model")
    )
    ins.write_text(ins.read_text().replace(":02 ", ":03 "))
    main(["g"])
    assert capsys.readouterr().out.splitlines()[-1].endswith("R1 0.0500 to 0.0500; converged")
    assert json.loads((tmp_path / "g.fab.json").read_text())["since_last"]["verdict"] == (
        "converged"
    )


def test_the_term_change_of_an_update_with_a_mask_is_that_of_the_ml_term(
    stub_term,
    monkeypatch,
):
    import formfactory.tables.fab as fab_table

    tmp_path, term = stub_term
    shutil.copy(DATA / "mask.fab", tmp_path / "g.mask.fab")
    scale = iter([1.0, 1.1])
    monkeypatch.setattr(
        fab_table,
        "aspherical_term",
        lambda structure, hkl, model, **kwargs: np.full(len(hkl), term * next(scale)),
    )
    main(["g"])
    main(["g"])
    since_last = json.loads((tmp_path / "g.fab.json").read_text())["since_last"]
    assert since_last["term_change"] == pytest.approx(0.1 / 1.1, rel=1e-5)


def test_damping_does_not_enter_the_measured_shift(stub_term, capsys):
    tmp_path, _ = stub_term
    (tmp_path / "g.formfactory.yaml").write_text("damping: 0.5\n")
    main(["g"])
    moved = (tmp_path / "g.ins").read_text().replace("-0.168980", "-0.158980")
    (tmp_path / "g.ins").write_text(moved.replace("\n", f"\n{STAMP}\n", 1))
    main(["g"])
    assert "largest shift 0.0509 Å (O1)" in capsys.readouterr().out


def test_hfix_for_atoms_without_hydrogens_among_explicit_ones_is_a_spherical_run(
    stub_term, monkeypatch, capsys
):
    import formfactory.tables.fab as fab_table
    from formfactory.tables.fab import read_fab

    tmp_path, _ = stub_term
    monkeypatch.setattr(
        fab_table, "aspherical_term", lambda *args, **kwargs: pytest.fail("ML term")
    )
    ins = (tmp_path / "g.ins").read_text()
    (tmp_path / "g.ins").write_text(ins.replace("FVAR", "HFIX 137 N3\nHFIX 13 C10\nFVAR", 1))
    main(["g"])
    assert not read_fab(tmp_path / "g.fab")[1].any()
    assert capsys.readouterr().out.startswith(
        "formfactory-shelxl: HFIX: SHELXL adds the hydrogens of 1 atoms"
    )


def test_the_first_call_keeps_the_instructions_as_they_were(stub_term):
    tmp_path, _ = stub_term
    before = (tmp_path / "g.ins").read_bytes()
    main(["g"])
    first = (tmp_path / "g.ins").read_bytes()
    main(["g"])
    assert first != before
    assert (tmp_path / "g.ins.orig").read_bytes() == before


def test_a_refused_call_keeps_no_copy_of_the_instructions(stub_term):
    tmp_path, _ = stub_term
    (tmp_path / "g.hkl").unlink()
    with pytest.raises(SystemExit):
        main(["g"])
    assert not (tmp_path / "g.ins.orig").exists()


def test_options_before_the_name_go_to_shelxl_in_their_order(stub_term, monkeypatch, capsys):
    from pathlib import Path

    import formfactory.shelxl.program as shelxl_run

    tmp_path, _ = stub_term
    ran = []
    monkeypatch.setattr(
        shelxl_run, "run_shelxl", lambda ins, **kwargs: ran.append((ins, kwargs["args"]))
    )
    main(["-t4", "g", "-b3000"])
    assert ran == [(Path("g.ins"), ["-t4", "-b3000"])]
    assert (tmp_path / "g.fab").exists()
    capsys.readouterr()
    main(["-t4"])
    assert capsys.readouterr().out.startswith("usage: formfactory-shelxl")
    assert len(ran) == 1


def test_rounds_feed_each_res_to_the_next_update_until_the_term_and_r1_stop_changing(
    stub_term, fake_shelxl, monkeypatch, capsys
):
    import formfactory.shelxl.program as shelxl_run
    from formfactory.structure.shelx import read_shelx

    tmp_path, _ = stub_term
    replaced = []
    monkeypatch.setattr(shelxl_run, "run_shelxl", lambda ins, **kwargs: replaced.append(ins))
    monkeypatch.setenv("FORMFACTORY_SHELXL", fake_shelxl)
    monkeypatch.setenv("FAKE_SHELXL_SHIFTS", "0.01,0")
    start = read_shelx(tmp_path / "g.ins").atoms[0].frac[0]
    main(["g", "--rounds", "5"])
    out = capsys.readouterr().out.splitlines()
    lines = [line for line in out if line.startswith("formfactory-shelxl: ")]
    assert sum("aspherical term for" in line for line in lines) == 3
    assert lines[-3].endswith("; converged")
    assert lines[-2:] == [
        "formfactory-shelxl: round 3 of 5: SHELXL refines with this term",
        "formfactory-shelxl: converged in round 3 of 5: g.res is refined with the term in g.fab",
    ]
    # the run after the converged update is the last, so g.res is refined with the g.fab on disk
    assert (tmp_path / "g.fake_calls").read_text() == "3" and not replaced
    moved = read_shelx(tmp_path / "g.ins").atoms[0].frac[0]
    assert moved == read_shelx(tmp_path / "g.res").atoms[0].frac[0] != start
    main(["g", "--rounds", "5"])  # from the converged model: the second update gives the verdict
    assert (tmp_path / "g.fake_calls").read_text() == "5" and not replaced
    shutil.copyfile(tmp_path / "g.res", tmp_path / "g.ins")
    capsys.readouterr()
    main(["g", "--rounds", "5"])  # the first update is converged, on the model before the call
    assert capsys.readouterr().out.count("; converged") == 2
    assert (tmp_path / "g.fake_calls").read_text() == "7" and not replaced


def test_rounds_that_end_without_convergence_say_how_to_go_on(
    stub_term, fake_shelxl, monkeypatch, capsys
):
    import formfactory.shelxl.program as shelxl_run

    tmp_path, _ = stub_term
    monkeypatch.setattr(shelxl_run, "run_shelxl", lambda ins, **kwargs: None)
    monkeypatch.setenv("FORMFACTORY_SHELXL", fake_shelxl)
    monkeypatch.setenv("FAKE_SHELXL_SHIFTS", "0.01,0")
    main(["g", "--rounds", "2"])
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: not converged in 2 rounds; copy g.res to g.ins and run the same "
        "command to go on"
    )


def _reference_set_run(fake_setup, monkeypatch, capfd, term, title=b""):
    """Run ``g`` with ``L.S. 4 -1``, a tenth of the reflection orbits in the reference set, and
    ``title`` added to ``TITL``; returns the R1(Free) of ``g.lst`` and the line of the drop-in."""
    import formfactory.model.model as density
    import formfactory.tables.fab as fab_table
    from formfactory.structure.shelx import read_hkl, read_shelx, write_hkl

    tmp_path, env = fake_setup
    for key, value in {**env, "FORMFACTORY_SHELXL": SHELXL_BIN}.items():
        monkeypatch.setenv(key, value)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(
        density, "load_density_model", lambda path, device: SimpleNamespace(warnings=[])
    )
    monkeypatch.setattr(
        fab_table,
        "aspherical_term",
        lambda structure, hkl, model, **kwargs: np.full(len(hkl), term),
    )
    text = (tmp_path / "g.ins").read_bytes().replace(b"L.S. 0", b"L.S. 4 -1")
    (tmp_path / "g.ins").write_bytes(text.replace(b"\n", title + b"\n", 1))
    data = read_hkl(tmp_path / "g.hkl")
    orbit = read_shelx(tmp_path / "g.ins").operations.laue.orbit_key(data.hkl)
    batch = np.where(np.isin(orbit, np.unique(orbit)[::10]), -1, 1)
    write_hkl(tmp_path / "g.hkl", data.hkl, data.fo2, data.sigma, batch)
    main(["g"])
    out = capfd.readouterr().out
    listed = re.search(
        r"R1\(Free\) = +([\d.]+) for +(\d+) Fo", (tmp_path / "g.lst").read_text(errors="replace")
    )
    return listed, re.search(r"formfactory-shelxl: R1\(Free\) = ([\d.]+) for (\d+) Fo", out)


@shelxl_gated
@pytest.mark.parametrize("term", [0.0, 0.5 + 0.25j])
def test_a_reference_set_gets_its_r1_with_the_term_on_it(fake_setup, monkeypatch, capfd, term):
    """SHELXL leaves the term out of the reference reflections, so with a zero term the line
    repeats the ``R1(Free)`` of its listing and with another term it does not."""
    listed, ours = _reference_set_run(fake_setup, monkeypatch, capfd, term)
    assert ours[2] == listed[2]
    assert (ours[1] == listed[1]) == (term == 0)


@shelxl_gated
def test_the_reference_set_run_keeps_a_title_byte_that_is_not_utf8(fake_setup, monkeypatch, capfd):
    listed, ours = _reference_set_run(fake_setup, monkeypatch, capfd, 0.0, b" 25\xb0C")
    assert ours.groups() == listed.groups()


@pytest.mark.skipif(os.name == "nt", reason="the simulated SHELXL is a script")
def test_a_shelxl_failure_between_rounds_stops_with_its_status(stub_term, monkeypatch):
    tmp_path, _ = stub_term
    failing = tmp_path / "failing"
    failing.write_text(f"#!{sys.executable}\nimport sys\nsys.exit(3)\n")
    failing.chmod(0o755)
    monkeypatch.setenv("FORMFACTORY_SHELXL", str(failing))
    before = (tmp_path / "g.ins").read_text()
    with pytest.raises(SystemExit) as stopped:
        main(["g", "--rounds", "3"])
    assert stopped.value.code == 3
    assert (tmp_path / "g.ins").read_text() == with_abin(before)


@pytest.mark.skipif(os.name == "nt", reason="the simulated SHELXL is a script")
def test_a_shelxl_run_that_writes_no_res_between_rounds_is_one_line(stub_term, monkeypatch, capsys):
    tmp_path, _ = stub_term
    silent = tmp_path / "silent"
    silent.write_text(f"#!{sys.executable}\n")
    silent.chmod(0o755)
    monkeypatch.setenv("FORMFACTORY_SHELXL", str(silent))
    (tmp_path / "g.res").write_text("an earlier run")
    with pytest.raises(SystemExit) as stopped:
        main(["g", "--rounds", "3"])
    assert stopped.value.code == 1
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: SHELXL wrote no g.res to go on from"
    )


def _out_of_arrays(tmp_path, monkeypatch, fails_from, counted, fits=None):
    """Make SHELXL a program that writes ``g.res`` from ``g.ins`` and, from call ``fails_from``
    on and with a ``-b`` below ``fits`` (any, without it), stops as SHELXL does when its arrays
    are too small, with exit status 0; ``counted`` prints the parameter count before the message.
    ``g.ins`` is given the ``L.S.``, time stamp and R1 of a ``.res``; returns its text."""
    shelxl = tmp_path / "out_of_arrays"
    shelxl.write_text(
        f"#!{sys.executable}\n"
        "import sys\n"
        "from pathlib import Path\n"
        "calls = Path('calls')\n"
        "done = calls.read_text().splitlines() if calls.exists() else []\n"
        "calls.write_text(''.join(f'{c}\\n' for c in [*done, ' '.join(sys.argv[1:])]))\n"
        "Path('g.res').write_text(Path('g.ins').read_text().replace('12:00:01', '12:00:02'))\n"
        "b = max([int(a[2:]) for a in sys.argv[1:] if a.startswith('-b')], default=0)\n"
        f"if len(done) + 1 >= {fails_from} and b < {fits or 10**9}:\n"
        f"    if {counted}:\n"
        "        print(' 11081 l.s. parameters for cycle    1')\n"
        "    print(' ** ARRAYS TOO SMALL - INCREASE -b **')\n"
    )
    shelxl.chmod(0o755)
    monkeypatch.setenv("FORMFACTORY_SHELXL", str(shelxl))
    text = (tmp_path / "g.ins").read_text().replace("L.S. 0", "L.S. 10")
    text = text.replace("\n", f"\n{STAMP}\n", 1)
    text += "REM R1 =  0.0500 for    100 Fo > 4sig(Fo)  and  0.0600 for all    120 data\n"
    (tmp_path / "g.ins").write_text(text)
    return text


@pytest.mark.skipif(os.name == "nt", reason="the simulated SHELXL is a script")
@pytest.mark.parametrize(
    "fails_from, counted, calls, message",
    [
        (1, False, 1, ""),
        (2, True, 3, " at 11081 least-squares parameters, again with -b12190"),
    ],
)
def test_rounds_stop_at_a_shelxl_run_that_runs_out_of_arrays(
    stub_term, monkeypatch, capsys, fails_from, counted, calls, message
):
    """The run of an intermediate round (from 1) and of the last round (from 2, where the update
    is converged) stops the loop: its ``.res`` is not taken on and no convergence is reported."""
    tmp_path, _ = stub_term
    before = _out_of_arrays(tmp_path, monkeypatch, fails_from, counted)
    with pytest.raises(SystemExit) as stopped:
        main(["g", "--rounds", "3"])
    assert stopped.value.code == 1
    out = capsys.readouterr().out
    assert "converged in round" not in out
    assert out.splitlines()[-1] == (
        f"formfactory-shelxl: SHELXL ran out of arrays (ARRAYS TOO SMALL) in {tmp_path}" + message
    )
    assert len((tmp_path / "calls").read_text().splitlines()) == calls
    if fails_from == 1:
        assert (tmp_path / "g.ins").read_text() == with_abin(before)


@pytest.mark.skipif(os.name == "nt", reason="the simulated SHELXL is a script")
def test_rounds_repeat_a_shelxl_run_that_runs_out_of_arrays_with_a_larger_b(
    stub_term, monkeypatch, capsys
):
    tmp_path, _ = stub_term
    _out_of_arrays(tmp_path, monkeypatch, 1, True, fits=11100)
    main(["g", "--rounds", "3", "-t2"])
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: converged in round 2 of 3: g.res is refined with the term in g.fab"
    )
    assert (tmp_path / "calls").read_text().splitlines() == ["g -t2", "-t2 -b12190 g"] * 2


def test_ctrl_c_during_the_update_is_one_line_and_status_130(stub_term, monkeypatch, capsys):
    import formfactory.tables.fab as fab_table

    tmp_path, _ = stub_term
    before = (tmp_path / "g.ins").read_bytes()

    def interrupted(*args, **kwargs):
        raise KeyboardInterrupt

    monkeypatch.setattr(fab_table, "aspherical_term", interrupted)
    with pytest.raises(SystemExit) as stopped:
        main(["g", "--rounds", "3"])
    assert stopped.value.code == 130
    assert capsys.readouterr().out.splitlines()[-1] == (
        "formfactory-shelxl: interrupted; g.ins is complete, and the same command starts again "
        "from it"
    )
    assert (tmp_path / "g.ins").read_bytes() == before


@pytest.mark.full
def test_distributed_fab_equals_the_single_process_fab(tmp_path, tiny_model, monkeypatch):
    from helpers import run_distributed

    from formfactory._cli.cli import main as formfactory
    from formfactory.tables.fab import read_fab

    monkeypatch.setenv("FORMFACTORY_MODEL", str(tiny_model))
    monkeypatch.setenv("FORMFACTORY_DEVICE", "cpu")
    for mode in ("single", "sharded"):
        (tmp_path / mode).mkdir()
        shutil.copy(DATA / "m.ins", tmp_path / mode / "g.ins")
        shutil.copy(DATA / "m08.hkl", tmp_path / mode / "g.hkl")
    monkeypatch.chdir(tmp_path / "single")
    formfactory(["fab", "g"])
    monkeypatch.chdir(tmp_path / "sharded")
    run_distributed([["fab", "g", "--distributed"]])
    (hkl, single), (hkl_sharded, sharded) = (
        read_fab(tmp_path / mode / "g.fab") for mode in ("single", "sharded")
    )
    np.testing.assert_array_equal(hkl_sharded, hkl)
    assert np.abs(single).max() > 0
    np.testing.assert_allclose(sharded, single, rtol=0, atol=1e-6 * np.abs(single).max())
    single_ins, sharded_ins = (
        (tmp_path / mode / "g.ins").read_text() for mode in ("single", "sharded")
    )
    assert sharded_ins == single_ins


def test_an_hklf_matrix_that_is_not_numbers_is_an_input_error():
    from formfactory.core.errors import InputError
    from formfactory.shelxl.abin import check_instructions
    from formfactory.structure.shelx import parse_shelx

    text = (DATA / "m.ins").read_text().replace("HKLF 4", "HKLF 4 1 1 0 0 0 x 0 0 0 1")
    with pytest.raises(InputError, match="^the HKLF instruction has a field that is not a number$"):
        check_instructions(parse_shelx(text))


def test_a_relative_shelxl_setting_is_made_absolute(tmp_path, monkeypatch, fake_shelxl):
    from pathlib import Path

    from formfactory.shelxl.program import shelxl_binary

    monkeypatch.chdir(Path(fake_shelxl).parent)
    monkeypatch.setenv("FORMFACTORY_SHELXL", f"./{Path(fake_shelxl).name}")
    assert shelxl_binary() == fake_shelxl


def test_exti_with_swat_is_refused_before_the_term_is_computed(tmp_path, monkeypatch, capsys):
    import formfactory.shelxl.program as program
    import formfactory.tables.fab as fab_table
    from formfactory._cli.cli import main as cli

    monkeypatch.setattr(fab_table, "aspherical_term", lambda *args, **kwargs: pytest.fail("term"))
    monkeypatch.setattr(program, "run_shelxl", lambda *args, **kwargs: pytest.fail("SHELXL ran"))
    monkeypatch.setenv("FORMFACTORY_SHELXL", sys.executable)
    text = (DATA / "m.ins").read_text().replace("FVAR", "SWAT 0.5 0.3\nFVAR", 1)
    assert "EXTI" in text
    (tmp_path / "g.ins").write_text(text)
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    with pytest.raises(SystemExit) as stop:
        cli(["fab", str(tmp_path / "g"), "--device", "cpu"])
    assert str(stop.value) == "formfactory fab: EXTI and SWAT may not be used together"
    monkeypatch.chdir(tmp_path)
    capsys.readouterr()
    with pytest.raises(SystemExit):
        main(["g"])
    assert capsys.readouterr().out.splitlines() == [
        "formfactory-shelxl: EXTI and SWAT may not be used together"
    ]
    assert (tmp_path / "g.ins").read_text() == text
    assert sorted(p.name for p in tmp_path.iterdir()) == ["g.hkl", "g.ins"]
