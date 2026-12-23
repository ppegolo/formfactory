"""SHELXL's ``DELU``: ``U_zz`` along every 1,2 and 1,3 vector restrained equal."""

import re

import pytest
import torch
from helpers import DATA, iam_engine, terms_of

from formfactory.core.errors import UnsupportedModel
from formfactory.refine.engine.refinement.problem import RefinementProblem
from formfactory.refine.parameters import u_matrix
from formfactory.structure.shelx import read_hkl, read_shelx


def test_delu_deviations_match_shelxl_in_an_orthogonal_cell():
    """``delu.ins``: glycine in an orthogonal cell with ``DELU`` and large U11 on O1 and U22 on
    N3, SHELXL-2025/1 ``L.S. 0``: eight restraints; the worst deviations it lists are 0.1084
    (O1 C10), 0.1004 (O1 O2) and 0.0385 (O1 C7)."""
    st = read_shelx(DATA / "delu.ins")
    eng = iam_engine(DATA / "delu.ins", read_hkl(DATA / "m08.hkl"), swat=True)
    (delu,) = terms_of(eng, "DELU")
    (i, j), sigma = delu.atoms.T, delu.sigma
    assert len(i) == 8
    assert sigma.tolist() == [0.01] * 8
    x, u = eng.parameters.positions().detach(), eng.parameters.u6().detach()
    z = x[j] - x[i]
    z = z / torch.linalg.norm(z, dim=1, keepdim=True)
    dz = torch.einsum("pab,pb->pa", u_matrix(u[i]) - u_matrix(u[j]), z)
    dev = {
        (st.atoms[a].label, st.atoms[b].label): abs(float((d * zz).sum()))
        for a, b, d, zz in zip(i.tolist(), j.tolist(), dz, z, strict=True)
    }
    assert dev[("O1", "C10")] == pytest.approx(0.1084, abs=2e-4)
    assert dev[("O1", "O2")] == pytest.approx(0.1004, abs=2e-4)
    assert dev[("O1", "C7")] == pytest.approx(0.0385, abs=2e-4)


def test_delu_on_every_heavy_element_is_global_and_defs_must_be_default(tmp_path):
    text = (DATA / "delu.ins").read_text()
    plain = RefinementProblem.of(read_shelx(DATA / "delu.ins"), swat=True)
    named = text.replace("DELU\n", "DELU $C_* $N_* $O_*\n")
    (tmp_path / "named.ins").write_text(named)
    assert RefinementProblem.of(read_shelx(tmp_path / "named.ins"), swat=True).adp == plain.adp
    (tmp_path / "partial.ins").write_text(text.replace("DELU\n", "DELU $C_*\n"))
    message = "the engine does not implement: DELU on named atoms (1x)"
    with pytest.raises(UnsupportedModel, match=f"^{re.escape(message)}$"):
        RefinementProblem.of(read_shelx(tmp_path / "partial.ins"), swat=True)
    (tmp_path / "defs.ins").write_text(text.replace("DEFS 0.02 0.1 0.01 0.04 1", "DEFS 0.05"))
    message = "the engine does not implement: DEFS other than the defaults (1x)"
    with pytest.raises(UnsupportedModel, match=f"^{re.escape(message)}$"):
        RefinementProblem.of(read_shelx(tmp_path / "defs.ins"), swat=True)


def test_rigu_and_delu_do_not_differentiate_the_interatomic_direction(tmp_path):
    """The direction (and the RIGU frame) is a constant within a cycle, as in SHELXL: the loss
    has no gradient in the positions and a gradient in ``U``."""
    text = (DATA / "delu.ins").read_text().replace("DELU\n", "DELU\nRIGU\n")
    (tmp_path / "rigu.ins").write_text(text)
    eng = iam_engine(tmp_path / "rigu.ins", read_hkl(DATA / "m08.hkl"), swat=True)
    model = eng.parameters.unpack()
    x, u = model.x.detach().requires_grad_(), model.u.detach().requires_grad_()
    terms = [t for t in eng.loss.terms if t.kind in ("RIGU", "DELU")]
    assert {t.kind for t in terms} == {"RIGU", "DELU"}
    for term in terms:
        gx, gu = torch.autograd.grad(
            term.loss(x, u, eng.parameters.lattice_shift), (x, u), allow_unused=True
        )
        assert gx is None
        assert float(gu.abs().max()) > 0.0
