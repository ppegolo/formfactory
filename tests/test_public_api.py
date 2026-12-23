"""The names of ``formfactory.__all__`` are the objects of their modules; torch loads on demand."""

import importlib
import re
import subprocess
import sys
from pathlib import Path

import pytest

import formfactory

PYTHON_PAGE = Path(__file__).parents[1] / "docs" / "src" / "reference" / "python.md"


def test_every_exported_name_is_the_object_of_its_module():
    for name in formfactory.__all__:
        if name == "__version__":
            continue
        module = formfactory._LAZY.get(name)
        assert getattr(formfactory, name) is getattr(
            importlib.import_module(module or formfactory.__dict__[name].__module__), name
        )


@pytest.mark.skipif(not PYTHON_PAGE.exists(), reason="the documentation is not next to the tests")
def test_the_exported_names_are_the_ones_the_python_api_page_lists():
    paragraph = re.search(
        r"public API is the set of names exported by `formfactory` itself: (.*?)\. The sections",
        PYTHON_PAGE.read_text(),
        re.DOTALL,
    )
    assert paragraph
    documented = set(re.findall(r"`(\w+)`", paragraph.group(1)))
    assert documented == set(formfactory.__all__) - {"__version__"}


def test_importing_the_package_does_not_import_torch_or_refine():
    code = (
        "import sys\n"
        "import formfactory\n"
        "print('torch' in sys.modules, 'formfactory.refine' in sys.modules)\n"
        "formfactory.write_tsc\n"
        "print('formfactory.refine' in sys.modules)\n"
    )
    out = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert out.stdout.split() == ["False", "False", "False"]


def test_aspherical_term_is_what_make_fab_writes(tmp_path):
    import shutil

    import numpy as np
    from helpers import DATA, StoredDensity

    ins = tmp_path / "g.ins"
    shutil.copy(DATA / "m.ins", ins)
    lines = (DATA / "m08.hkl").read_text().splitlines()[:100]
    ins.with_suffix(".hkl").write_text("\n".join(lines) + "\n")
    settings = formfactory.Settings.resolve(device="cpu")
    formfactory.make_fab(ins, settings, model=StoredDensity())
    written = np.loadtxt(ins.with_suffix(".fab"))
    term = formfactory.aspherical_term(
        formfactory.load(ins).structure, written[:, :3].astype(int), StoredDensity(), settings
    )
    assert np.abs(term).max() > 0.1
    np.testing.assert_allclose(term.real, written[:, 3], rtol=0, atol=5.1e-6)
    np.testing.assert_allclose(term.imag, written[:, 4], rtol=0, atol=5.1e-6)


def test_the_form_factor_functions_return_form_factors_of_q_in_atom_order():
    import numpy as np
    from helpers import DATA, StoredDensity

    structure = formfactory.load(DATA / "m.ins", DATA / "m08.hkl").structure
    q = structure.cell.q(np.array([[1, 0, 0], [2, -1, 3]]))
    settings = formfactory.Settings.resolve(device="cpu")
    for made in (
        formfactory.iam_form_factors(structure),
        formfactory.expansion_form_factors(structure, StoredDensity(), 6.0, settings=settings),
    ):
        assert isinstance(made, formfactory.FormFactors)
        f = made(q)
        assert f.shape == (2, len(structure.atoms)) and f.dtype == np.complex128
        np.testing.assert_allclose(made(q[1]), f[1:], rtol=1e-12)
        np.testing.assert_allclose(made(np.zeros(3))[0, :4].real, [8, 8, 7, 1], atol=0.35)
        for wrong in (np.zeros(4), np.zeros((2, 4)), np.zeros((2, 3, 1))):
            with pytest.raises(formfactory.InputError) as raised:
                made(wrong)
            assert str(raised.value) == (
                f"q: expected scattering vectors of shape (n, 3), got {wrong.shape}"
            )


def test_the_cell_and_the_density_model_are_exported_for_annotations():
    import typing

    from helpers import DATA

    assert type(formfactory.load(DATA / "m.ins", DATA / "m08.hkl").structure.cell) is (
        formfactory.Cell
    )
    assert typing.get_type_hints(formfactory.load_density_model)["return"] is (
        formfactory.DensityModel
    )


def test_an_argument_of_the_wrong_kind_is_an_input_error_naming_it(tmp_path):
    import numpy as np
    from helpers import DATA, StoredDensity

    structure = formfactory.load(DATA / "m.ins", DATA / "m08.hkl").structure
    hkl, model = np.array([[1, 0, 0], [0, 1, 0], [0, 0, 1]]), StoredDensity()
    settings = formfactory.Settings.resolve(device="cpu")
    model_text = "model: expected the object that load_density_model returns, got a str"
    settings_text = "settings: expected the Settings that Settings.resolve returns, got a dict"
    structure_text = (
        "structure: expected the Structure of an Experiment (load(...).structure), got a "
        + type(Path()).__name__
    )
    hkl_text = "hkl: expected integers of shape (n, 3), got (3,)"
    cases = [
        (lambda: formfactory.expansion_form_factors(structure, "pet-rho-omol-l", 2.0), model_text),
        (lambda: formfactory.aspherical_term(structure, hkl, "pet-rho-omol-l"), model_text),
        (
            lambda: formfactory.write_ml_tsc(tmp_path / "t.tsc", structure, hkl, "pet-rho-omol-l"),
            model_text,
        ),
        (lambda: formfactory.make_fab(DATA / "m.ins", model="pet-rho-omol-l"), model_text),
        (
            lambda: formfactory.expansion_form_factors(
                structure, model, 2.0, settings={"device": "cpu"}
            ),
            settings_text,
        ),
        (
            lambda: formfactory.aspherical_term(structure, hkl, model, {"device": "cpu"}),
            settings_text,
        ),
        (lambda: formfactory.iam_form_factors(DATA / "m.ins"), structure_text),
        (lambda: formfactory.StructureFactors(DATA / "m.ins", hkl), structure_text),
        (lambda: formfactory.StructureFactors(structure, hkl[0]), hkl_text),
        (lambda: formfactory.aspherical_term(structure, hkl[0], model, settings), hkl_text),
        (lambda: formfactory.write_fab(tmp_path / "t.fab", hkl[0], np.zeros(3)), hkl_text),
        (
            lambda: formfactory.write_hkl(tmp_path / "t.hkl", hkl + 0.5, np.ones(3), np.ones(3)),
            "hkl: expected integers of shape (n, 3), got float64 values that are not integers",
        ),
        (
            lambda: formfactory.write_fab(tmp_path / "t.fab", hkl, np.zeros(2)),
            "delta: expected 3 values, one per row of hkl, got 2",
        ),
        (
            lambda: formfactory.write_hkl(tmp_path / "t.hkl", hkl, np.ones(3), np.ones(4)),
            "sigma: expected 3 values, one per row of hkl, got 4",
        ),
        (
            lambda: formfactory.iam_form_factors(structure, radiation="gamma"),
            "radiation 'gamma' is not 'xray', 'electron' or 'auto'",
        ),
        (
            lambda: formfactory.StructureFactors(structure, hkl, device="cpu").complex_fc(),
            "no form factors are tabulated yet: pass them to complex_fc, or to set_form_factors "
            "first",
        ),
    ]
    for call, text in cases:
        with pytest.raises(formfactory.InputError) as raised:
            call()
        assert str(raised.value) == text


def test_settings_none_is_the_defaults_without_the_structures_settings_file(tmp_path):
    import json
    import shutil

    from helpers import DATA, StoredDensity

    ins = tmp_path / "g.ins"
    shutil.copy(DATA / "m.ins", ins)
    lines = (DATA / "m08.hkl").read_text().splitlines()[:20]
    ins.with_suffix(".hkl").write_text("\n".join(lines) + "\n")
    (tmp_path / "g.formfactory.yaml").write_text("charge: 1\n")
    formfactory.make_fab(ins, model=StoredDensity())
    recorded = json.loads(ins.with_suffix(".fab.json").read_text())["settings"]
    assert recorded["charge"] == formfactory.Settings.resolve().charge == 0


def test_write_ml_tsc_writes_the_table_and_returns_nothing(tmp_path):
    from helpers import DATA, StoredDensity

    experiment = formfactory.load(DATA / "m.ins", DATA / "m08.hkl")
    assert (
        formfactory.write_ml_tsc(
            tmp_path / "t.tsc",
            experiment.structure,
            experiment.require_data().hkl[:20],
            StoredDensity(),
            settings=formfactory.Settings.resolve(device="cpu"),
        )
        is None
    )
    assert (tmp_path / "t.tsc").read_text().startswith("TITLE: formfactory")


def test_the_reprs_are_one_line_with_the_counts_space_group_cell_and_radiation():
    from helpers import DATA

    experiment = formfactory.load(DATA / "m.ins", DATA / "m08.hkl")
    structure = "Structure(10 atoms, P 1 21/n 1, cell 5.087 11.77 5.46 90 112 90, X-ray 0.7107 Å)"
    assert repr(experiment.structure) == structure
    assert repr(experiment) == f"Experiment({structure}, 617 reflections)"
    assert repr(experiment.data) == "Reflections(617)"
    assert repr(formfactory.load(DATA / "electron.ins").structure).endswith(", electrons 0.0251 Å)")


def test_the_type_stub_declares_every_public_name_and_nothing_else():
    import ast

    stub = ast.parse((Path(formfactory.__file__).parent / "__init__.pyi").read_text())
    declared = {
        alias.asname
        for node in stub.body
        if isinstance(node, ast.ImportFrom)
        for alias in node.names
    }
    declared |= {node.target.id for node in stub.body if isinstance(node, ast.AnnAssign)}
    assert declared - {"__all__"} == set(formfactory.__all__) == set(dir(formfactory))
