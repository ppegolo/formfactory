# L-alanine

L-alanine at 23 K, Mo K-alpha, P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, from entry 1566428 of the
Crystallography Open Database (<https://www.crystallography.net>, CC0): P. N. Ruth,
R. Herbst-Irmer & D. Stalke, *Hirshfeld atom refinement based on projector augmented wave densities
with periodic boundary conditions*, IUCrJ 9, 286 (2022),
DOI [10.1107/S2052252522001385](https://doi.org/10.1107/S2052252522001385).

- `ALA.hkl`: the reflection file embedded in the entry (`_shelx_hkl_file`), 2404 merged
  reflections, unchanged.
- `ALA.res`: the deposited model (`_shelx_res_file`, an independent-atom refinement with free
  isotropic hydrogens) with its hydrogens riding (`AFIX 137` on N1 and C2, `AFIX 13` on C1,
  U<sub>iso</sub> 1.5 and 1.2 times that of the parent), refined by SHELXL-2025/1 against `ALA.hkl`
  with `L.S. 10` and `LIST 6`, the `DISP` cards of SHELXL at this wavelength, and the weights SHELXL
  suggests, updated until they no longer change.

`tools/make_alanine_tutorial.py` writes both files from the CIF of the entry.

The X–H distances of the tutorials are compared with the neutron structure of L-alanine at 60 K,
COD entry 7050084: C. C. Wilson, D. Myles, M. Ghosh, L. N. Johnson & W. Wang, *Neutron diffraction
investigations of L- and D-alanine at different temperatures: the search for structural evidence
for parity violation*, New J. Chem. 29, 1318 (2005), DOI
[10.1039/b419295h](https://doi.org/10.1039/b419295h). The acceptance run
(`docs/acceptance/run_acceptance.py`) downloads it; it is not stored here.
