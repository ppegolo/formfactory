"""The restraint terms: one residual function over index tensors gives the loss, the Gauss-Newton
curvature and the release of atoms."""

import torch
from helpers import DATA, iam_engine

from formfactory.refine.engine.refinement.restraints import (
    DistanceRestraint,
    EqualDistanceRestraint,
    PlanarityRestraint,
)
from formfactory.refine.engine.refinement.specs import RestraintSpec
from formfactory.refine.engine.refinement.terms import geometry_terms
from formfactory.structure.shelx import read_hkl

RESTRAINTS = [
    DistanceRestraint(0, 1, 1.4, 0.01),
    DistanceRestraint(1, 2, 1.5, 0.02),
    PlanarityRestraint([0, 1, 2, 3], 0.1),
    PlanarityRestraint([0, 1, 2, 3, 4], 0.1),
    PlanarityRestraint([4, 5, 6, 7], 0.2),
    EqualDistanceRestraint([(0, 1), (1, 2)], 0.02),
    EqualDistanceRestraint([(0, 1), (2, 3), (4, 5)], 0.03),
]


def test_geometry_terms_hold_every_distance_and_group_the_rest_by_size():
    terms = geometry_terms(RESTRAINTS, "cpu")
    assert [(t.kind, tuple(t.atoms.shape)) for t in terms] == [
        ("DFIX", (2, 2)),
        ("SADI", (1, 4)),
        ("SADI", (1, 6)),
        ("FLAT", (2, 4)),
        ("FLAT", (1, 5)),
    ]
    dfix = terms[0]
    assert dfix.target.tolist() == [1.4, 1.5] and dfix.sigma.tolist() == [0.01, 0.02]


def test_release_drops_a_plane_only_when_every_atom_is_released():
    terms = geometry_terms(
        [PlanarityRestraint([0, 1, 2, 3], 0.1), PlanarityRestraint([2, 3, 4, 5], 0.1)], "cpu"
    )
    free = torch.zeros(6, dtype=torch.bool)
    free[:4] = True
    kept, removed = terms[0].release(free)
    assert removed == 1 and [t.atoms.tolist() for t in kept] == [[[2, 3, 4, 5]]]


def test_release_leaves_the_sadi_pairs_outside_the_set_and_drops_a_lone_pair():
    (sadi,) = geometry_terms([EqualDistanceRestraint([(0, 1), (2, 3), (4, 5)], 0.03)], "cpu")
    free = torch.zeros(6, dtype=torch.bool)
    free[:2] = True
    kept, removed = sadi.release(free)
    assert removed == 1 and [t.atoms.tolist() for t in kept] == [[[2, 3, 4, 5]]]
    free[2:4] = True
    kept, removed = sadi.release(free)
    assert removed == 2 and kept == []


def test_the_curvature_is_the_diagonal_of_the_gauss_newton_matrix_of_every_kind(tmp_path):
    """``J^T J`` of the weighted residuals by autograd, ``J`` taken once for all the atoms."""
    text = (
        (DATA / "delu.ins")
        .read_text()
        .replace("DELU\n", "DELU\nRIGU 0.004 0.006\nISOR 0.1 0.2\nSIMU 0.04 0.08 3.0\n")
    )
    (tmp_path / "all.ins").write_text(text)
    geometry = RESTRAINTS[:2] + [
        PlanarityRestraint([0, 1, 2, 3, 4], 0.1),
        EqualDistanceRestraint([(0, 1), (1, 2), (2, 3)], 0.02),
    ]
    eng = iam_engine(
        tmp_path / "all.ins",
        read_hkl(DATA / "m08.hkl"),
        swat=True,
        restraints=RestraintSpec(geometry=geometry),
    )
    p = eng.parameters
    x, u, shift = p.positions().detach(), p.u6().detach(), p.lattice_shift
    n = p.n_atoms
    assert {t.kind for t in eng.loss.terms} == {
        "DFIX",
        "SADI",
        "FLAT",
        "RIGU",
        "DELU",
        "ISOR",
        "SIMU",
    }
    for term in eng.loss.terms:

        def weighted(x, u, term=term):
            r = term.residual(x[term.atoms], u[term.atoms], term.target, shift)
            return (r / term.sigma[:, None]).reshape(-1)

        jx, ju = torch.autograd.functional.jacobian(weighted, (x, u))
        owner = torch.arange(n)
        owner[4] = 3  # atom 4 rides on atom 3
        rx, ru = torch.zeros_like(x), torch.zeros_like(u)
        term.add_curvature(rx, ru, x, u, shift, owner)
        jx = jx.clone()
        jx[:, 3] += jx[:, 4]
        jx[:, 4] = 0
        torch.testing.assert_close(rx, (jx**2).sum(0), rtol=1e-10, atol=0)
        torch.testing.assert_close(ru, (ju**2).sum(0), rtol=1e-10, atol=0)
