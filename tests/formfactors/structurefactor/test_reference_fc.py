"""Complex ``F_c`` against references that share no code with the structure-factor sum: gemmi's
calculator for spherical atoms, and an explicit P1 sum for aspherical ones."""

import numpy as np
import pytest

from formfactory.formfactors.scattering.iam import iam_form_factors
from formfactory.formfactors.structurefactor.kernel import StructureFactors
from formfactory.structure.shelx import read_shelx

#: ``(gemmi name, CELL, LATT, SYMM cards)`` in the standard settings of International Tables
SPACE_GROUPS = {
    "P21/c": ("P 1 21/c 1", (7.1, 9.3, 11.2, 90, 107, 90), 1, ["-X, 1/2+Y, 1/2-Z"]),
    "C2/c": ("C 1 2/c 1", (12.2, 8.1, 10.4, 90, 112.5, 90), 7, ["-X, Y, 1/2-Z"]),
    "I23": (
        "I 2 3",
        (9.4, 9.4, 9.4, 90, 90, 90),
        -2,
        [
            "-X, -Y, Z",
            "-X, Y, -Z",
            "X, -Y, -Z",
            "Z, X, Y",
            "Z, -X, -Y",
            "-Z, -X, Y",
            "-Z, X, -Y",
            "Y, Z, X",
            "-Y, Z, -X",
            "Y, -Z, -X",
            "-Y, -Z, X",
        ],
    ),
    "P61": (
        "P 61",
        (8.3, 8.3, 14.6, 90, 90, 120),
        -1,
        ["-Y, X-Y, 1/3+Z", "-X+Y, -X, 2/3+Z", "-X, -Y, 1/2+Z", "Y, -X+Y, 5/6+Z", "X-Y, X, 1/6+Z"],
    ),
}
ELEMENTS = ["C", "N", "O", "S"]


def _atoms(seed):
    """Four atoms on general positions, with positive-definite ``U_ij`` (SHELX order)."""
    rng = np.random.default_rng(seed)
    frac = rng.uniform(0.05, 0.45, (4, 3))
    u = np.hstack([rng.uniform(0.015, 0.05, (4, 3)), rng.uniform(-0.006, 0.006, (4, 3))])
    return frac.round(6), u.round(6)  # as the .ins file holds them


def _write(path, name, frac, u=None):
    """A SHELX model of the ``ELEMENTS`` at ``frac`` in a space group, anisotropic with ``u``."""
    _, cell, latt, symm = SPACE_GROUPS[name]
    lines = [
        "TITL t",
        "CELL 0.71073 " + " ".join(f"{c:g}" for c in cell),
        "ZERR 1 0 0 0 0 0 0",
        f"LATT {latt}",
        *(f"SYMM {s}" for s in symm),
        "SFAC " + " ".join(ELEMENTS),
        "UNIT " + " ".join(["4"] * len(ELEMENTS)),
        "FVAR 1.0",
    ]
    for k, (el, x) in enumerate(zip(ELEMENTS, frac, strict=True)):
        adp = " ".join(f"{v:.6f}" for v in u[k]) if u is not None else "0.03"
        lines.append(f"{el}{k + 1} {k + 1} {x[0]:.6f} {x[1]:.6f} {x[2]:.6f} 11.0 {adp}")
    path.write_text("\n".join([*lines, "HKLF 4", "END"]) + "\n")
    return read_shelx(path)


def _hkl(limit=4):
    grid = np.arange(-limit, limit + 1)
    hkl = np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), -1).reshape(-1, 3)
    return hkl[np.abs(hkl).sum(axis=1) > 0]


@pytest.mark.parametrize("name", list(SPACE_GROUPS))
def test_complex_fc_of_anisotropic_atoms_matches_gemmi(tmp_path, name):
    import gemmi

    frac, u = _atoms(seed=len(name))
    structure = _write(tmp_path / "s.ins", name, frac, u)
    hkl = _hkl()
    fc = StructureFactors(structure, hkl).complex_fc(
        iam_form_factors(structure, anomalous=False), table_dtype="float64"
    )

    small = gemmi.SmallStructure()
    small.cell = gemmi.UnitCell(*SPACE_GROUPS[name][1])
    small.spacegroup_hm = SPACE_GROUPS[name][0]
    small.determine_and_set_spacegroup("1")
    for k, (el, x) in enumerate(zip(ELEMENTS, frac, strict=True)):
        site = gemmi.SmallStructure.Site()
        site.label, site.type_symbol, site.element = f"{el}{k + 1}", el, gemmi.Element(el)
        site.fract, site.occ = gemmi.Fractional(*x), 1.0
        u11, u22, u33, u23, u13, u12 = u[k]
        site.aniso = gemmi.SMat33d(u11, u22, u33, u12, u13, u23)
        small.add_site(site)
    small.setup_cell_images()
    calculator = gemmi.StructureFactorCalculatorX(small.cell)
    reference = np.array(
        [calculator.calculate_sf_from_small_structure(small, list(map(int, h))) for h in hkl]
    )
    assert np.abs(fc - reference).max() < 1e-6 * np.abs(reference).max()


#: Point scatterers of each atom: Cartesian offsets (Å) and weights (electrons)
OFFSETS = np.array([[0.0, 0.0, 0.0], [0.31, -0.12, 0.05], [-0.08, 0.27, 0.19]])
WEIGHTS = np.array([[4.0, 1.5, 0.5], [5.0, 1.0, 1.0], [6.0, 1.2, 0.8], [12.0, 2.5, 1.5]])


def _clusters(q):
    """``f_a(q) = sum_k w_ak e^{i q . d_k}``: every atom a cluster of point scatterers."""
    return np.exp(1j * np.asarray(q) @ OFFSETS.T) @ WEIGHTS.T


@pytest.mark.parametrize("name", ["P21/c", "P61"])
def test_complex_fc_of_aspherical_atoms_matches_their_p1_expansion(tmp_path, name):
    frac, _ = _atoms(seed=len(name))
    structure = _write(tmp_path / "s.ins", name, frac)
    hkl = _hkl()
    fc = StructureFactors(structure, hkl).complex_fc(_clusters, table_dtype="float64")

    cell = structure.cell.matrix
    q = structure.cell.q(hkl)
    dw = np.exp(-0.5 * 0.03 * np.einsum("ni,ni->n", q, q))
    offsets = OFFSETS @ np.linalg.inv(cell)  # fractional, the cell's vectors as rows
    reference = np.zeros(len(hkl), dtype=complex)
    for rot, trans in structure.operations:
        for x, w in zip(frac, WEIGHTS, strict=True):
            points = ((x + offsets) @ rot.T + trans) @ cell
            reference += np.exp(1j * q @ points.T) @ w * dw
    np.testing.assert_allclose(fc, reference, rtol=0, atol=1e-12 * np.abs(reference).max())
