"""SHELXL's ``SUMP c sigma m1 k1 m2 k2 ...``: a restraint on the free variables."""

import re

import pytest
from helpers import DATA, iam_engine

from formfactory.core.errors import UnsupportedModel
from formfactory.refine.engine.refinement.restraint_cards import shelx_sump
from formfactory.structure.shelx import read_hkl, read_shelx


def _engine(ins, **kwargs):
    return iam_engine(ins, read_hkl(DATA / "sump.hkl"), **kwargs)


def _refined(ins):
    eng = _engine(ins)
    eng.refine(macrocycles=8, iterations=200)
    return eng.parameters.free_variable_values()


@pytest.mark.full
def test_sump_pulls_the_free_variables_as_in_shelxl(tmp_path):
    """``sump.ins``: SHELXL-2025/1, 40 cycles on ``sump.hkl`` (data noisy around FVAR 0.70, 0.40, a
    sum of 1.10), ``SUMP 1.0 0.02 1 2 1 3``: FVAR 0.68817, 0.38939. Without the card (the same
    run): 0.70165, 0.39431."""
    st = read_shelx(DATA / "sump.ins")
    assert shelx_sump(st) == [(1.0, 0.02, [(1.0, 2), (1.0, 3)])]
    with_sump = _refined(DATA / "sump.ins")
    assert [with_sump[2], with_sump[3]] == pytest.approx([0.68817, 0.38939], abs=2e-3)
    (tmp_path / "plain.ins").write_text(
        "\n".join(
            line
            for line in (DATA / "sump.ins").read_text().splitlines()
            if not line.startswith("SUMP")
        )
        + "\n"
    )
    plain = _refined(tmp_path / "plain.ins")
    assert [plain[2], plain[3]] == pytest.approx([0.70165, 0.39431], abs=1e-3)
    assert sum(with_sump.values()) < sum(plain.values()) - 0.015


def test_sump_enters_the_occupancy_esds_as_in_shelxl():
    """``sump.ins``: SHELXL-2025/1 gives the esds of FVAR 2 and 3 as 0.01168 and 0.01002 at
    GooF 0.892; without the ``SUMP`` term in the normal matrix the esd of FVAR 2 is 4 % larger
    relative to the GooF."""
    eng = _engine(DATA / "sump.ins", precision="double")
    eng.refine(macrocycles=12, iterations=200)
    eng.loss.refresh_weights()
    eng.preconditioner.update()
    goof = eng.loss.fit().goof
    esd = eng.uncertainties.esd
    assert esd(lambda x, u, o: o[2]) / goof == pytest.approx(0.01168 / 0.892, rel=1e-2)
    assert esd(lambda x, u, o: o[3]) / goof == pytest.approx(0.01002 / 0.892, rel=1e-2)


def test_the_cif_writes_the_occupancies_with_the_esds_of_shelxl():
    """``sump.ins``: SHELXL-2025/1 writes ``_atom_site_occupancy`` 1 for C1 and N1, 0.688(12) for
    O1A and 0.389(10) for O1B, at GooF 0.892."""
    from formfactory.refine.engine.outputs.cif_writer import _atom_lines
    from formfactory.refine.engine.outputs.format import format_su

    eng = _engine(DATA / "sump.ins", precision="double")
    eng.refine(macrocycles=12, iterations=200)
    goof = eng.loss.fit().goof
    uncertainties = eng.uncertainties.site_uncertainties()
    su = uncertainties["occupancy"]
    assert su[:2].tolist() == [0.0, 0.0]
    assert su[2:] / goof == pytest.approx([0.01168 / 0.892, 0.01002 / 0.892], rel=1e-2)
    model = eng.snapshot()
    rows = {
        line.split()[0]: line.split()[7]
        for line in _atom_lines(model, uncertainties)
        if line.split()[:1] in (["C1"], ["N1"], ["O1A"], ["O1B"])
    }
    assert rows["C1"] == rows["N1"] == "1"
    assert rows["O1A"] == format_su(float(model.occupancy[2]), float(su[2]))
    assert rows["O1B"] == format_su(float(model.occupancy[3]), float(su[3]))
    assert re.fullmatch(r"0\.\d+\(\d+\)", rows["O1A"])


def test_a_sump_counts_as_one_restraint_as_in_shelxl():
    """``sump.ins``: SHELXL-2025/1 writes ``19 parameters refined using 1 restraints``."""
    assert _engine(DATA / "sump.ins").loss.n_restraints() == 1


def test_sump_on_the_overall_scale_is_refused(tmp_path):
    text = (DATA / "sump.ins").read_text().replace("SUMP 1.0 0.02 1 2 1 3", "SUMP 1.0 0.02 1 1 1 2")
    (tmp_path / "bad.ins").write_text(text)
    with pytest.raises(UnsupportedModel, match=r"^SUMP on the overall scale FVAR 1$"):
        shelx_sump(read_shelx(tmp_path / "bad.ins"))


def test_sump_on_a_free_variable_the_model_does_not_list_is_refused_at_construction(tmp_path):
    text = (DATA / "sump.ins").read_text().replace("SUMP 1.0 0.02 1 2 1 3", "SUMP 1.0 0.02 1 2 1 9")
    (tmp_path / "bad.ins").write_text(text)
    with pytest.raises(UnsupportedModel, match=r"^SUMP names FVAR 9, the model lists 3$"):
        _engine(tmp_path / "bad.ins")
