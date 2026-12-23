# PDB 3UI4

Human parvulin 14 at 0.8 Å, PDB entry 3UI4 (J. W. Mueller, N. M. Link, A. Matena, L. Hoppstock,
A. Ruppel, P. Bayer & W. Blankenfeldt, J. Am. Chem. Soc. 133, 20096 (2011),
DOI [10.1021/ja2086195](https://doi.org/10.1021/ja2086195); coordinates and structure factors from
<https://www.rcsb.org>, CC0), in SHELX format:

- `m.ins`: the deposited model with hydrogens from the CCP4 monomer library as riding atoms, `DFIX`,
  `DANG` and `RIGU` restraints, `DISP` cards at 0.8 Å, `L.S. 10 -1`, and the coordinates of the
  water oxygens held (`10 + value`).
- `m.hkl`: the merged intensities, with batch number −1 on the 4391 reflections of the deposited
  free-R test set.

Both files were written on 2026-11-19 from the coordinates and structure factors of the entry; no
script in `tools/` writes them.

`m.ins` departs from the deposited model in two places. The minor conformation of Lys 57 (occupancy
0.04) is removed and the major one has full occupancy, since the 2Fo−Fc map of SHELXL refinements of
the deposited model has no density at the minor NZ site (about 0σ with spherical and with ML form
factors). The four non-hydrogen atoms of the minor conformation of Pro −3 (occupancy 0.13) are
isotropic, with U_iso set to the deposited U_eq, because their density is weak and at this occupancy
the data are too few to determine anisotropic displacement tensors.

The hydrogens and the restraint targets come from the CCP4 Monomer Library (Vagin et al., Acta
Cryst. D 60, 2184 (2004); <https://github.com/MonomerLibrary/monomers>, distributed under the GNU
Lesser General Public License, version 3): the residue entries of the library
(`list/mon_lib_list.cif`, `ener_lib.cif` and one file per residue, read from its `master` branch at
commit `0af022bf6f7c401d59c7bf106e6709fc5f57c3d4`), applied to the deposited model by gemmi. The
hydrogens sit at the library's bond lengths to the nucleus and its angles and torsions; each `DFIX`
target is a bond length of the library, and each `DANG` target is the 1,3 distance of a library
angle between two library bonds, peptide links included. These numbers are a small extract of the
library and remain under its licence; the coordinates and intensities of the PDB entry are CC0.
