# Riding-hydrogen test models

SHELX models of small molecules that the tests of the riding-hydrogen handling read
(`tests/structure/test_riders.py`, `tests/tables/test_tsc_riders.py`,
`tests/refine/engine/refinement/test_rotors.py`, `tests/refine/engine/test_compare_shelxl.py`).

| Files | What they are |
|---|---|
| `ALA.ins`, `DLASP.ins`, `GLY.ins`, `MORPHINE.ins` | SHELXL instruction files with the atoms of one molecule and riding hydrogens |
| `ALA_afix33.ins` | `ALA.ins` with the `AFIX 137` groups changed to `AFIX 33` |
| `ALA_reversed.ins` | `ALA.ins` with the hydrogen lines of each group in reverse order |
| `DLASP_free.ins` | `DLASP.ins` with free hydrogens |
| `ALA_olex2.res`, `GLY_olex2.res` | the alanine and glycine models as Olex2 2026.09.02 saved them after one cycle |

The two `.res` files let the tests check that a model Olex2 has already rewritten is not flagged and
keeps its atom order. The tests read the Olex2 hydrogen relabelling as it was observed on Olex2
2026.09.02 (module `riders.py` of the package).

## Source

Each model is the deposited structure of one entry of the Crystallography Open Database
(<https://www.crystallography.net>, CC0), written as a SHELXL file with riding hydrogens by
`tools/make_rider_models.py`, which also writes the variants and the two Olex2 files:

| File | COD entry | Structure and publication |
|---|---|---|
| `ALA.ins` | 1566428 | L-alanine at 23 K: P. N. Ruth, R. Herbst-Irmer & D. Stalke, *Hirshfeld atom refinement based on projector augmented wave densities with periodic boundary conditions*, IUCrJ 9, 286 (2022), DOI [10.1107/S2052252522001385](https://doi.org/10.1107/S2052252522001385) |
| `GLY.ins` | 2310002 | alpha-glycine at 23 K: S. Mondal, S. J. Prathapa & S. van Smaalen, *Experimental dynamic electron densities of multipole models at different temperatures*, Acta Cryst. A 68, 568 (2012), DOI [10.1107/S0108767312029005](https://doi.org/10.1107/S0108767312029005) |
| `MORPHINE.ins` | 2100203 | morphine hydrate at 25 K: S. Scheins, M. Messerschmidt & P. Luger, *Submolecular partitioning of morphine hydrate based on its experimental charge density at 25 K*, Acta Cryst. B 61, 443 (2005), DOI [10.1107/S010876810501637X](https://doi.org/10.1107/S010876810501637X) |
| `DLASP.ins` | 4116704 | DL-aspartic acid at 20 K: R. Flaig, T. Koritsanszky, D. Zobel & P. Luger, *Topological analysis of the experimental electron densities of amino acids. 1. D,L-Aspartic acid at 20 K*, J. Am. Chem. Soc. 120, 2227 (1998), DOI [10.1021/ja972620e](https://doi.org/10.1021/ja972620e) |

The atom labels (without parentheses), positions and anisotropic displacement parameters are those of the
deposits; the `AFIX` codes follow from the number of hydrogens on each parent atom, and SHELXL
places the riding hydrogens from the deposited ones. The Olex2 files are the output of one
`olex2.refine` cycle of `ALA.ins` and `GLY.ins` against their calculated intensities with noise.
