"""Sum rules of the periodic Hirshfeld partition of the stored glycine density."""

import numpy as np
import pytest
from helpers import DATA

from formfactory.formfactors.partition.hirshfeld import hirshfeld_expansion
from formfactory.formfactors.partition.ri import RIExpansion
from formfactory.model.basis import AuxBasis
from formfactory.model.density import RIDensity
from formfactory.structure.cell import Cell
from formfactory.structure.geometry import cell_system
from formfactory.structure.shelx import read_shelx

HKL = np.array(
    [
        [0, 0, 0],
        [1, 1, 0],
        [0, 2, 0],
        [1, 0, 1],
        [1, 1, 1],
        [-1, 2, 1],
        [0, 4, 0],
        [2, 1, -1],
        [1, 3, -1],
    ]
)


def _glycine():
    """The cell of ``m.ins`` with every symmetry image, its density and its lattice vectors."""
    structure = read_shelx(DATA / "m.ins")
    cell = cell_system(structure, list(range(len(structure.atoms))))
    density = RIDensity(
        AuxBasis.build(cell.numbers), cell.positions, np.load(DATA / "rho_coeffs.npy")
    )
    return density, structure.cell.matrix


def _electrons(density):
    """``∫ ρ = Σ_P c_P ∫ χ_P``, where only the ``l = 0`` functions, ``∫ e^{-a r^2} = (π/a)^{3/2}``,
    contribute."""
    basis, total = density.basis, 0.0
    for atom in range(len(density.numbers)):
        element = basis.elements[basis.element_index[atom]]
        for ishell in np.flatnonzero(element.shell_l == 0):
            index = basis.atom_slices[atom] + element.shell_offset[ishell]
            integral = np.sum(
                element.shell_coeffs[ishell] * (np.pi / element.shell_exps[ishell]) ** 1.5
            )
            total += density.coeffs[index] * integral * basis.cart2sph(0)[0, 0]
    return total


@pytest.mark.full
def test_hirshfeld_form_factors_add_up_to_the_density_to_1e_3_e():
    """``Σ_A f_A(0) = ∫ρ`` and ``Σ_A f_A(G) e^{iG·R_A} = F(G)`` at reciprocal-lattice vectors
    ``G``, with ``F`` the analytic transform of the cell's basis functions."""
    density, lattice = _glycine()
    q = Cell(lattice).q(HKL)
    expansion = hirshfeld_expansion(density, 2.6, cell=lattice, lmax=8)
    phase = np.exp(1j * q @ density.positions.T)
    total = (expansion.form_factors(q) * phase).sum(axis=1)
    exact = (RIExpansion(density, None).form_factors(q) * phase).sum(axis=1)
    electrons = _electrons(density)
    assert abs(electrons - 160) < 0.02  # a neutral cell of four glycine molecules
    np.testing.assert_allclose(exact[0], electrons, atol=1e-10)
    assert abs(total[0] - electrons) < 5e-4
    assert np.min(np.abs(exact[1:])) > 4.0
    assert np.sqrt(np.mean(np.abs(total[1:] - exact[1:]) ** 2)) < 1e-3
    np.testing.assert_allclose(total[1:], exact[1:], rtol=0, atol=2e-3)
