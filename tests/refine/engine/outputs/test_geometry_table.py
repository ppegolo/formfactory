"""The geometry table of an engine run."""

import json

import numpy as np
import pytest
import torch

from formfactory.refine.engine.outputs.geometry import geometry_table


def test_hydrogen_bonds_as_shelxl_htab_lists_them(iam_run):
    out, _ = iam_run
    hb = json.loads((out / "geometry.json").read_text())["hbonds"]
    # SHELXL HTAB on the fixture: five N-H...O and three C-H...O contacts
    found = {(h["donor"], h["hydrogen"], h["acceptor"], h["symm"]) for h in hb}
    assert ("N3", "H5", "O1", "1_655") in found and ("N3", "H6", "O2", "1_554") in found
    assert len(hb) == 8
    assert "_geom_hbond_distance_DA" in (out / "refined.cif").read_text()


def _decode(code):
    if code == ".":
        return 0, np.zeros(3)
    op, shift = code.split("_")
    return int(op) - 1, np.array([int(c) - 5 for c in shift], dtype=float)


def test_uncertainties_of_bonds_and_angles_match_the_gradient_of_each_value(glycine_engine):
    engine = glycine_engine
    engine.refine(macrocycles=1, iterations=10)
    engine.loss.refresh_weights()
    engine.preconditioner.update()
    covariance = engine.uncertainties.parameter_covariance()
    model = engine.snapshot()
    table = geometry_table(model, engine.uncertainties.position_covariance(covariance))

    structure = model.structure
    cell = torch.tensor(structure.cell.matrix)
    rot = torch.tensor(structure.operations.rot, dtype=torch.float64)
    trans = torch.tensor(structure.operations.trans, dtype=torch.float64)
    index = {a.label: i for i, a in enumerate(structure.atoms)}
    p = engine.parameters.p.detach().requires_grad_()
    x = engine.parameters.unpack(p).x.to(torch.float64)

    def site(label, code):
        s, shift = _decode(code)
        frac = x[index[label]] @ torch.linalg.inv(cell)
        return (rot[s] @ frac + trans[s] + torch.as_tensor(shift)) @ cell

    def su_of(value):
        g = torch.autograd.grad(value, p, retain_graph=True)[0].to(covariance.dtype)
        return float(torch.sqrt(g @ covariance @ g))

    checked = 0
    for bond in table["bonds"]:
        if bond["su"] is None:
            continue
        d = torch.linalg.norm(site(bond["atom2"], bond["symm"]) - site(bond["atom1"], "."))
        assert bond["su"] == pytest.approx(su_of(d), rel=1e-4)
        assert bond["d"] == pytest.approx(float(d.detach()), rel=1e-6)
        checked += 1
    for angle in table["angles"]:
        if angle["su"] is None:
            continue
        centre = site(angle["atom2"], ".")
        u = site(angle["atom1"], angle["symm1"]) - centre
        v = site(angle["atom3"], angle["symm3"]) - centre
        a = torch.rad2deg(torch.arccos((u @ v) / (torch.linalg.norm(u) * torch.linalg.norm(v))))
        assert angle["su"] == pytest.approx(su_of(a), rel=1e-4)
        assert angle["angle"] == pytest.approx(float(a.detach()), rel=1e-6)
        checked += 1
    assert checked >= 5
    assert any(b["su"] is None for b in table["bonds"])
