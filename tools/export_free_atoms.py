"""Export the free-atom densities :mod:`formfactory.formfactors.partition.atoms` ships, from pyscf.

The free atom is a restricted, spherically averaged Hartree-Fock atom in ``def2-svp``
(``def2-svp``'s ECP for elements from rubidium on), its density evaluated along the z-axis.
Rather than tabulating that density on a radial grid, this script stores each shell's
contracted-Gaussian exponents and coefficients plus the atom's density matrix restricted to the
"m=0" AO of every shell (the only AOs nonzero on the z-axis): at runtime the radial density is the
same quadratic form, evaluated on the fly on any radii.

PySCF has no ``def2-svp`` for the lanthanides Ce-Lu; their ``def2-svp`` basis and def2 ECP
(ECP28MWB, 28 core electrons) come from the Basis Set Exchange and the atom is solved the same
way. As for the open-shell transition metals, ``atom_hf`` takes PySCF's ``NRSRHF_CONFIGURATION``
(the spin-restricted, spherically averaged Hartree-Fock ground configurations of Lehtola, Phys.
Rev. A 101, 012516 (2020)) and spreads each open shell's electrons evenly over its ``2l+1``
orbitals, which gives a spherical, spin-averaged atom (Fe: ``3d^8``, eight d electrons at 1.6 per
orbital; Gd: ``4f^9 6s^1``, nine f electrons at 9/7 per orbital).

For each ECP element the script also stores the core the ECP replaces, under ``{Z}_core_*`` in the
same compact form: the density of the lowest ``n_core`` electrons (the shells of
``gto.ecp.core_configuration``) of the same restricted, spherically averaged atom solved with all
electrons, the scalar-relativistic X2C Hamiltonian (``sfx2c1e``) and Dyall's uncontracted
valence double-zeta basis (``dyall-v2z``, built for relativistic Hamiltonians and covering
rubidium to radon). This core holds exactly ``n_core`` electrons.

Usage: ``python tools/export_free_atoms.py`` (needs pyscf and basis_set_exchange; writes
``src/formfactory/formfactors/partition/data/free_atoms.npz``).
"""

from __future__ import annotations

import warnings
from pathlib import Path

import basis_set_exchange as bse
import numpy as np
from pyscf import gto
from pyscf.scf import atom_hf

_BASIS = "def2-svp"
_CORE_BASIS = "dyall-v2z"
_FIRST_ECP_ELEMENT = 37
_LANTHANIDES = range(58, 72)  # Ce-Lu: def2-svp and its ECP from the Basis Set Exchange
_OUTPUT = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "formfactory"
    / "formfactors"
    / "partition"
    / "data"
    / "free_atoms.npz"
)


def _build(z: int, ecp: str | None) -> tuple[gto.Mole, np.ndarray]:
    symbol = gto.mole._std_symbol(z)
    basis = _BASIS
    if z in _LANTHANIDES:
        text = bse.get_basis(_BASIS, elements=[z], fmt="nwchem", header=False)
        basis = {symbol: gto.basis.parse(text[: text.index("\nECP")], symbol)}
        ecp = {symbol: gto.basis.parse_ecp(text[text.index("\nECP") :], symbol)}
    mol = gto.M(atom=f"{symbol} 0 0 0", basis=basis, ecp=ecp, spin=None, verbose=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        _, _, mo_coeff, mo_occ = atom_hf.get_atm_nrhf(mol)[symbol]
    dm = (mo_coeff * mo_occ) @ mo_coeff.T
    return mol, dm


def _core(z: int, n_core: int) -> tuple[gto.Mole, np.ndarray]:
    """The all-electron X2C atom and the density matrix of its lowest ``n_core`` electrons."""
    symbol = gto.mole._std_symbol(z)
    mol = gto.M(atom=f"{symbol} 0 0 0", basis=_CORE_BASIS, spin=None, verbose=0)
    mf = atom_hf.AtomSphAverageRHF(mol).sfx2c1e().run()
    if not mf.converged:
        raise RuntimeError("the all-electron atom did not converge")
    # eig orders the orbitals by l, then by energy, each repeated over its 2l+1 components
    ang = atom_hf._angular_momentum_for_each_ao(mol)
    occ = np.zeros(mol.nao)
    start = 0
    for ell, shells in enumerate(gto.ecp.core_configuration(n_core, atom_symbol=symbol)):
        occ[start : start + shells * (2 * ell + 1)] = 2.0
        start += int((ang == ell).sum())
    if occ.sum() != n_core or np.any(mf.mo_occ[occ > 0] != 2.0):
        raise AssertionError(f"Z={z}: the core orbitals are not the {n_core} lowest electrons")
    dm = (mf.mo_coeff * occ) @ mf.mo_coeff.T
    return mol, dm


def _shell_data(mol: gto.Mole, dm: np.ndarray) -> dict[str, np.ndarray]:
    """One element's compact shell data: angular momenta, exponents, coefficients, reduced dm."""
    r = np.array([1e-4, 1e-3, 1e-2, 0.05, 0.1, 0.3, 0.5, 0.9, 1.3, 1.9, 2.7, 3.9, 5.5, 7.7])
    points = np.zeros((len(r), 3))
    points[:, 2] = r
    ao = mol.eval_gto("GTOval", points)
    ao_loc = mol.ao_loc_nr()

    ell, nprim, exps, coeffs, m0_index, scale = [], [], [], [], [], []
    for shell in range(mol.nbas):
        if mol.bas_nctr(shell) != 1:
            raise NotImplementedError("general contractions are not supported")
        lo, hi = int(ao_loc[shell]), int(ao_loc[shell + 1])
        nonzero = [c for c in range(lo, hi) if np.abs(ao[:, c]).max() > 1e-12]
        if len(nonzero) != 1:
            raise AssertionError(f"shell {shell}: expected one m=0 AO, found {len(nonzero)}")
        m0 = nonzero[0]
        e = mol.bas_exp(shell)
        c = mol._libcint_ctr_coeff(shell)[:, 0]
        g = (c[None, :] * np.exp(-np.outer(r**2, e))).sum(axis=1) * r ** mol.bas_angular(shell)
        k = float((ao[:, m0] @ g) / (g @ g))
        if np.abs(ao[:, m0] - k * g).max() > 1e-8 * np.abs(ao[:, m0]).max():
            raise AssertionError(f"shell {shell}: AO is not proportional to the raw contraction")
        ell.append(mol.bas_angular(shell))
        nprim.append(len(e))
        exps.append(e)
        coeffs.append(c)
        m0_index.append(m0)
        scale.append(k)

    m0_index = np.asarray(m0_index)
    scale = np.asarray(scale)
    reduced_dm = dm[np.ix_(m0_index, m0_index)] * np.outer(scale, scale)
    return {
        "l": np.asarray(ell, dtype=np.int8),
        "nprim": np.asarray(nprim, dtype=np.int32),
        "exp": np.concatenate(exps),
        "coeff": np.concatenate(coeffs),
        "dm": reduced_dm,
    }


def _check(mol: gto.Mole, dm: np.ndarray, data: dict[str, np.ndarray]) -> None:
    """Verify the compact data reproduces ``einsum('pi,ij,pj->p', ao, dm, ao)`` on the z-axis."""
    r = np.concatenate([np.geomspace(1e-4, 0.05, 40, endpoint=False), np.linspace(0.05, 15.0, 97)])
    points = np.zeros((len(r), 3))
    points[:, 2] = r
    ao = mol.eval_gto("GTOval", points)
    reference = np.einsum("pi,ij,pj->p", ao, dm, ao)

    bounds = np.concatenate([[0], np.cumsum(data["nprim"])])
    g = np.empty((len(data["l"]), len(r)))
    for s, ell in enumerate(data["l"]):
        e = data["exp"][bounds[s] : bounds[s + 1]]
        c = data["coeff"][bounds[s] : bounds[s + 1]]
        g[s] = (c[None, :] * np.exp(-np.outer(r**2, e))).sum(axis=1) * r**ell
    predicted = np.einsum("ir,ij,jr->r", g, data["dm"], g)

    scale = np.abs(reference).max()
    if scale > 0 and np.abs(predicted - reference).max() > 1e-8 * scale:
        raise AssertionError(f"Z={mol.atom_charge(0)}: relative error above 1e-8")


def main() -> None:
    """Export every element's compact free-atom table to :data:`_OUTPUT`."""
    out: dict[str, np.ndarray] = {}
    skipped = []
    for z in range(1, 87):
        variants: list[tuple[str, str | None]] = (
            [("ecp", _BASIS), ("core", _BASIS)] if z >= _FIRST_ECP_ELEMENT else [("ae", None)]
        )
        for tag, ecp in variants:
            try:
                mol, dm = _build(z, ecp)
                if tag == "core":
                    mol, dm = _core(z, mol.atom_nelec_core(0))
                data = _shell_data(mol, dm)
                _check(mol, dm, data)
            except Exception as exc:  # noqa: BLE001 - pyscf's atom solver fails for some Z
                print(f"Z={z:3d} {tag}: SKIPPED ({exc})")
                skipped.append((z, tag))
                continue
            for key, value in data.items():
                out[f"{z}_{tag}_{key}"] = value
            print(f"Z={z:3d} {tag}: {len(data['l'])} shells")
    if skipped:
        print(f"skipped {len(skipped)} (Z, variant) pairs: {skipped}")

    _OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(_OUTPUT, **out)
    print(f"wrote {_OUTPUT} ({_OUTPUT.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
