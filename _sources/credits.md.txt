# Credits and data

## Dynamical electron diffraction

The dynamical (Bloch-wave) model in `formfactory.refine.dynamical` follows the method implemented in
Dyngo/Jana2020 by Lukáš Palatinus, Václav Petříček and co-workers: Palatinus, Petříček & Corrêa, *Acta Cryst.* A71, 235 (2015); Palatinus *et al.*, *Acta Cryst.* B71, 740 (2015); and Petříček, Palatinus, Plášil & Dušek, *Z. Kristallogr.* 238, 271 (2023). The beam selection and rocking-curve conventions come from Klar *et al.*, *Nat. Chem.* 15, 848 (2023).

The PyTorch implementation in formfactory, written for gradient-based refinement, was validated on five 3D electron-diffraction data sets. Four of the thirteen data sets in the deposition of Klar *et al.* were used here: α-glycine, quartz, albite and limaspermidine. See [Zenodo 7185657](https://doi.org/10.5281/zenodo.7185657). The fifth, L-tyrosine, comes from the deposition of Kumar, Suresh, Lanza, Wojciechowski, Trzybiński, Brázda, Palatinus & Dominiak, *Experimental charge density of organic nanocrystals revealed by 3D electron diffraction*, Zenodo 10.5281/zenodo.16752042. Both depositions hold Jana2020 refinement files and are released under CC-BY-4.0.

## Refinement, tables and grids

The extinction correction (`EXTI`) follows Larson [{ref}`28 <ref-larson1970>`]; the diffuse-solvent term (`SWAT`) follows the Babinet treatment of Moews & Kretsinger [{ref}`29 <ref-moews1975>`]; and the rigid-bond restraint (`RIGU`) is that of Thorn, Dittrich & Sheldrick [{ref}`30 <ref-thorn2012>`].

The `.tsc` table format and the binary `.tscb` layout are those of NoSpherA2 (Kleemiss *et al.* [{ref}`4 <ref-kleemiss2021>`]). `formfactory.tables.tsc` re-implements the `.tscb` layout of `tsc_block.h` in the NoSpherA2 repository, <https://github.com/FlorianKleemiss/NoSpherA2>, which is released under the BSD 2-Clause licence (Copyright 2023 Florian Kleemiß).

The radial integration grids are the Gauss–Chebyshev grids of Krack & Köster [{ref}`31 <ref-krack1998>`], and the angular grids are Lebedev rules [{ref}`32 <ref-lebedev1999>`]. The pruning of the angular grids is the `nwchem_prune` scheme of PySCF, which gives no publication for it; PySCF credits Treutler & Ahlrichs [{ref}`33 <ref-treutler1995>`] for its separate `treutler_prune` scheme. The input of the 3UI4 tutorial, hydrogen atoms and restraints included, was prepared with the CCP4 Monomer Library (<https://github.com/MonomerLibrary/monomers>, LGPL-3.0), applied to the deposited model with gemmi; the library is described by Vagin *et al.* [{ref}`34 <ref-vagin2004>`].

## Conventions of other programs

The SHELXL manual does not document every detail of SHELXL that `formfactory refine` follows. These details are the reference frame and the esds of `RIGU`, the scale of the restraint esds, the cutoff of `SWAT` at low resolution, the details of `SIMU`, the convention by which a Friedel pair counts once in the esds, and the wavelength windows in which SHELXL has its own `DISP` values. These were determined from the output of SHELXL 2025/1 on test structures and purpose-built models. The conventions of the Jana2020 files that formfactory reads were taken from public deposit files.

## Data

The package includes the L-alanine model and measured reflections from COD 1566428
(Ruth, Herbst-Irmer & Stalke, IUCrJ 9, 286, 2022). Use `formfactory.example_data("alanine")`
to locate them. See the [original COD entry](https://www.crystallography.net/cod/1566428.html).

The {doc}`protein tutorial <tutorials/pdb-3ui4>` uses [PDB entry 3UI4](https://www.rcsb.org/structure/3UI4)
(Mueller *et al.*, J. Am. Chem. Soc. 133, 20096, 2011). The glycine electron diffraction
data come from Klar *et al.* ([Zenodo 7185657](https://doi.org/10.5281/zenodo.7185657)).

See `docs/tutorials_data/README.md` for sources and licences, `tests/data` for test
structures and synthetic data, and `NOTICE` for parameter tables, code adapted from PySCF and the
libraries of the compiled extension.
