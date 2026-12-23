"""Dev script: export the def2-universal-jfit basis to formfactory's own JSON format.

Reads the basis (and the def2 ECP core-electron counts for Z>=37) from PySCF and
writes everything :mod:`formfactory.model.basis` needs at runtime without importing
PySCF: per-element shells in PySCF's own order, normalised contraction
coefficients exactly as PySCF uses them (``Mole._libcint_ctr_coeff``), and the
cartesian-to-real-spherical-harmonic transformation matrices (``l``-only,
independent of element) PySCF applies via ``gto.mole.cart2sph``.

PySCF has no def2 ECP for the lanthanides Ce-Lu; theirs (ECP28MWB, 28 core
electrons, as in ORCA's def2-ECP behind OMol25) is read from the Basis Set
Exchange instead.

After writing the file, the script checks that the one-centre Coulomb blocks
:func:`formfactory.model.charge.atom_coulomb_blocks` builds from it match PySCF's
``int2c2e`` for every element.

Run with PySCF and basis_set_exchange installed: ``python tools/export_basis.py``.
"""

from __future__ import annotations

import json
from pathlib import Path

import basis_set_exchange as bse
import numpy as np
from pyscf import gto
from pyscf.data import elements

BASIS_NAME = "def2-universal-jfit"
ECP_NAME = "def2-svp"
OUT_PATH = (
    Path(__file__).resolve().parents[1]
    / "src"
    / "formfactory"
    / "model"
    / "data"
    / "def2-universal-jfit.json"
)
MAX_Z = 96


def _atom(symbol: str, spin: int) -> gto.Mole:
    """A single atom of ``symbol`` in the aux basis."""
    return gto.M(
        atom=f"{symbol} 0 0 0",
        basis={symbol: gto.basis.load(BASIS_NAME, symbol)},
        spin=spin,
        verbose=0,
    )


def _element_shells(symbol: str, spin: int) -> list[dict[str, list[float] | int]]:
    """Shells of ``symbol``'s aux basis, in PySCF's own order and normalisation."""
    mol = _atom(symbol, spin)
    shells = []
    for ib in range(mol.nbas):
        if mol.bas_nctr(ib) != 1:
            raise ValueError(f"{symbol}: shell {ib} is a general contraction")
        exps = mol.bas_exp(ib)
        coeffs = mol._libcint_ctr_coeff(ib)[:, 0]
        shells.append(
            {
                "l": int(mol.bas_angular(ib)),
                "exps": exps.tolist(),
                "coeffs": coeffs.tolist(),
            }
        )
    return shells


def _n_core(symbol: str, z: int, spin: int) -> int:
    """Core-electron count under the def2 ECP, 0 where neither PySCF nor the BSE has one."""
    ecp = gto.basis.load_ecp(ECP_NAME, symbol)
    if not ecp and 58 <= z <= 71:
        text = bse.get_basis(ECP_NAME, elements=[z], fmt="nwchem", header=False)
        ecp = gto.basis.parse_ecp(text[text.index("\nECP") :], symbol)
    if not ecp:
        return 0
    mol = gto.M(
        atom=f"{symbol} 0 0 0",
        basis={symbol: gto.basis.load(BASIS_NAME, symbol)},
        ecp={symbol: ecp},
        spin=spin,
        verbose=0,
    )
    return int(mol.atom_nelec_core(0))


def main() -> None:
    """Build and write the basis data file."""
    elements_out: dict[str, dict[str, object]] = {}
    max_l = 0
    for z in range(1, MAX_Z + 1):
        symbol = elements.ELEMENTS[z]
        try:
            gto.basis.load(BASIS_NAME, symbol)
        except (RuntimeError, KeyError):
            continue
        spin = z % 2
        shells = _element_shells(symbol, spin)
        max_l = max(max_l, max(int(s["l"]) for s in shells))
        elements_out[symbol] = {
            "z": z,
            "shells": shells,
            "n_core": _n_core(symbol, z, spin),
        }

    cart2sph = {str(ell): gto.mole.cart2sph(ell).tolist() for ell in range(max_l + 1)}

    data = {
        "basis": BASIS_NAME,
        "ecp": ECP_NAME,
        "cart2sph": cart2sph,
        "elements": elements_out,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with OUT_PATH.open("w") as f:
        json.dump(data, f, separators=(",", ":"))
    print(
        f"wrote {OUT_PATH} ({OUT_PATH.stat().st_size / 1e3:.0f} kB, "
        f"{len(elements_out)} elements, max l={max_l})"
    )
    _check_coulomb_blocks()


def _check_coulomb_blocks() -> None:
    """Compare the Coulomb block of every exported element with PySCF's ``int2c2e``."""
    from formfactory.model.basis import _basis_from_shells
    from formfactory.model.charge import _coulomb_block

    # The installed package may still contain the previous export.
    elements_out = json.loads(OUT_PATH.read_text())["elements"]
    for symbol, entry in elements_out.items():
        z = int(entry["z"])
        block = _coulomb_block(_basis_from_shells(entry["shells"]))
        want = _atom(symbol, z % 2).intor("int2c2e")
        np.testing.assert_allclose(
            block, want, rtol=1e-10, atol=1e-12 * np.abs(want).max(), err_msg=symbol
        )
    print(f"Coulomb blocks match PySCF for {len(elements_out)} elements")


if __name__ == "__main__":
    main()
