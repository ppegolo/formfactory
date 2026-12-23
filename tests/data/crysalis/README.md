# CrysAlisPro reader fixtures

| File | What it is | Test |
|---|---|---|
| `tyr.cif_od` | a data-reduction CIF in the CrysAlisPro layout (`data_xcalibur`): five 0.3° frames of a 3D electron-diffraction data set of L-tyrosine (P2<sub>1</sub>2<sub>1</sub>2<sub>1</sub>, 5.83 x 6.87 x 21.14 Å, wavelength 0.0251 Å) and five reflections with their rocking ranges and scale factors | `read_crysalis_od` in `tests/refine/dynamical/test_dynamical_data.py` checks the cell, the frame angles, the scale factors and the intensities |
| `tyr_dyn.cif_cap` | a dynamical-refinement CIF in the CrysAlisPro layout (`data_cap`): three virtual frames and nine reflection rows of the same data set, with the `_cell_oxdiff_*` cell | `read_crysalis_dyn` in the same test module checks the cell choice, the frame orientations and the reflection rows |

The tests also read these files through `read_ed_data` to check the choice of reader from the file
suffix.

## Source

The numbers come from the L-tyrosine data set of A. Kumar, A. Suresh, A. Lanza, J. Wojciechowski,
D. Trzybiński, P. Brázda, L. Palatinus & P. Dominiak, *Experimental charge density of organic
nanocrystals revealed by 3D electron diffraction*, Zenodo record 16752042, DOI
[10.5281/zenodo.16752042](https://doi.org/10.5281/zenodo.16752042), Creative Commons Attribution
4.0 International ([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)). The record holds
PETS2 and Jana2020 files, not CrysAlisPro output. `tools/make_crysalis_fixture.py` writes both
files from it: frames, zone axes, scales and intensities from the PETS2 files
`tyrosine_f13_6.cif_pets` and `tyrosine_f13_6_dyn.cif_pets`, the refined cell from
`CIF_files/dynamical_IAM.cif`, and the rocking ranges, excitation errors and crossing angles
computed from the PETS2 orientation matrix, as the docstring of the script says. The files are a
format conversion of part of the record and are distributed under its licence.
