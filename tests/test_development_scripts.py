"""Regression checks for the basis exporter and tutorial acceptance runner."""

import importlib.util
import json
import shutil
import subprocess
import sys
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import pytest
from helpers import DATA

from formfactory.model.basis import AuxBasis
from formfactory.model.charge import atom_coulomb_blocks

ROOT = Path(__file__).resolve().parents[1]


def _load(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_coulomb_check_reads_export_even_when_installed_basis_is_cached(tmp_path):
    with patch.dict(
        sys.modules, {"pyscf": Mock(), "pyscf.data": Mock(), "basis_set_exchange": Mock()}
    ):
        exporter = _load(ROOT / "tools/export_basis.py")
    (reference,) = atom_coulomb_blocks(AuxBasis.build(np.array([1])))
    exporter._atom = Mock()
    exporter._atom.return_value.intor.return_value = reference
    exporter.OUT_PATH = tmp_path / "basis.json"
    data = json.loads((ROOT / "src/formfactory/model/data/def2-universal-jfit.json").read_text())
    hydrogen = data["elements"]["H"]
    data["elements"] = {"H": hydrogen}
    exporter.OUT_PATH.write_text(json.dumps(data))
    exporter._check_coulomb_blocks()
    hydrogen["shells"][0]["coeffs"][0] *= 2
    exporter.OUT_PATH.write_text(json.dumps(data))
    with pytest.raises(AssertionError, match="H"):
        exporter._check_coulomb_blocks()


def test_missing_neutron_model_reports_the_olex2_log(tmp_path):
    loop = _load(ROOT / "docs/acceptance/olex2_loop.py")
    loop.olex2c = Mock(return_value="")
    with pytest.raises(RuntimeError, match=r"neutron\.ins.*neutron\.log"):
        loop.run(tmp_path, DATA / "m.ins", DATA / "m08.hkl", tmp_path / "run", False, True, 20, 1)


def test_shell_completions_match_the_parsers():
    exporter = _load(ROOT / "tools/export_completions.py")
    stored = {
        path.relative_to(ROOT / "completions"): path.read_text(encoding="utf-8")
        for path in (ROOT / "completions").rglob("*")
        if path.is_file()
    }
    assert stored == exporter.scripts(), "run tools/export_completions.py"


@pytest.mark.skipif(not shutil.which("bash") or sys.platform == "win32", reason="needs Bash")
def test_bash_completes_devices_and_files_but_not_numbers(tmp_path):
    (tmp_path / "crystal.ins").touch()
    commands = r"""
    source "$1/formfactory"
    source "$1/formfactory-shelxl"
    suggest() {
        COMP_WORDS=("$@")
        COMP_CWORD=$(($# - 1))
        "_shtab_${1//-/_}"
        echo "${COMPREPLY[*]}"
    }
    suggest formfactory configure --device c
    suggest formfactory-shelxl --device c
    suggest formfactory refine kinematical --cycles c
    suggest formfactory refine kinematical --tol c
    suggest formfactory refine kinematical c
    """
    output = subprocess.check_output(
        ["bash", "--norc", "-c", commands, "bash", ROOT / "completions/bash"],
        cwd=tmp_path,
        text=True,
    )
    assert output.splitlines() == ["cpu cuda", "cpu cuda", "", "", "crystal.ins"]


@pytest.mark.skipif(not shutil.which("zsh"), reason="needs zsh")
def test_zsh_offers_cif_only_after_prepare():
    # Capture the commands passed to zsh's completion widget without starting an editor.
    commands = r"""
    _arguments() { : }
    _describe() { print -r -- ${_commands%%:*} }
    source completions/zsh/_formfactory
    _shtab_formfactory_refine_commands
    _shtab_formfactory_refine_prepare_commands
    """
    output = subprocess.check_output(["zsh", "-f", "-c", commands], cwd=ROOT, text=True)
    refine, prepare = output.splitlines()
    assert "prepare" in refine.split() and "cif" not in refine.split()
    assert "cif" in prepare.split()
