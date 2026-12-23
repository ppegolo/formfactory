# A protein from the PDB: 3UI4

Does the aspherical scattering model improve the fit to held-out reflections for human
parvulin 14 (PDB 3UI4)? We refine a model of this 0.8 Å X-ray data set with spherical
and machine-learned (ML) form factors and compare $R_\mathrm{free}$ within each
program. The supplied model has 2120 atoms, including riding hydrogens and solvent.

Allow about 20 minutes for the four reference refinements, plus time for
three extra SHELXL runs if you match the cycle counts below. You'll need
{doc}`formfactory and the density model </installation>`, a 16 GB GPU for the engine's ML run,
and the two {ref}`3UI4 input files <tutorial-data>`. To also run the SHELXL comparison
in Step 3, install and configure SHELXL and put `shelxl` on your shell's path.

## Preparing the files

```console
$ cp -r formfactory/docs/tutorials_data/pdb-3ui4 3ui4
$ cd 3ui4
```

Use the supplied `m.ins` and `m.hkl` as they are for the engine runs. The reflection file
contains 87 556 merged intensities, with batch number −1 on the 4391 reflections
in the deposited test set. In `m.ins`, `L.S. 10 -1` tells SHELXL to exclude that batch.
Both programs use it to calculate $R_\mathrm{free}$ [{ref}`39 <ref-brunger1992>`].

:::{dropdown} How the model was prepared

The `README.md` alongside the input files gives the source and licences.
To convert another PDB model to SHELX format, see
[PDB2INS](https://github.com/av-luebben/pdb2ins) (Lübben and Sheldrick, *J. Appl. Cryst.* 52, 669, 2019).

The deposited structure lacked hydrogens. We used the CCP4 monomer library to add
957 riding hydrogens at internuclear distances ({doc}`/concepts`).
Each `AFIX 3` group follows the parent atom, with $U_\mathrm{iso}$ set to 1.2 times
the parent's equivalent displacement parameter.

```text
CA 4 -0.102811 0.436933 -0.296492 11.00000 0.30620 0.29510 =
    0.29910 0.16430 0.02910 -0.04560
AFIX 3
HA3 5 -0.089798 0.424286 -0.311967 11.00000 -1.20000
HA2 5 -0.114972 0.456288 -0.305001 11.00000 -1.20000
AFIX 0
```

We used the library targets for 809 `DFIX` and 1082 `DANG` restraints.
`RIGU` restrains relative displacements of bonded atoms. Each water oxygen has
one isotropic displacement parameter. Without explicit water hydrogens, these
oxygens scatter as spherical atoms.

The synchrotron wavelength was 0.8 Å. At this wavelength SHELXL would use the
anomalous scattering corrections for Mo radiation (0.71 Å). To supply the correct
values, we added `DISP` cards. For sulfur, $f'=0.1505$ and $f''=0.1570$ at 0.8 Å,
compared with 0.1246 and 0.1234 for Mo.

```text
DISP $S 0.1505 0.1570 0
```

In the supplied model, the water oxygens are already fixed at their deposited
positions. The coordinates carry a SHELX offset of 10 to mark them as fixed.
For example, the deposited coordinate $x=-0.374556$ appears as `9.625444`.

```text
RESI HOH 301
PART 0
O 2 9.625444 9.890602 10.082873 11.00000 0.06016
```

Both programs refine the water displacement parameters. All occupancies remain
fixed (`11.00000` means full occupancy), at their deposited values except for
Lys 57 (below).

Fixing the water coordinates prevents shifts between two partially occupied sites
during engine refinement, which has no water restraints. For a SHELXL-only refinement,
consider refining water positions and restraining or fixing poorly resolved sites
({doc}`/guides/engine/input`).

Two changes depart from the deposited model. The minor conformation of Lys 57
(occupancy 0.04) has no density in the $2F_o - F_c$ map at its terminal nitrogen,
so we removed it and set the major conformation to full occupancy. The minor
conformation of Pro −3 (occupancy 0.13) has weak density. We kept it, with isotropic
displacement parameters for its four heavy atoms, because the data cannot determine
anisotropic tensors at that occupancy. With the deposited model, both minor
conformations gave non-positive-definite displacement tensors in every refinement.
:::

## Step 1: a reference refinement with spherical atoms

Run the {doc}`kinematical engine </guides/engine>` with spherical form factors
(`--ff iam`) to establish a baseline.

```console
$ formfactory refine kinematical m.ins m.hkl runs/iam --ff iam --solvent swat
warning: formfactory refine kinematical is experimental: its commands and options may change; it is validated against SHELXL on the cases the documentation lists
free set (batch -1 of the .hkl): 4391 of 87556 reflections
2120 atoms, 87556 unique reflections, 2241 restraints
merge (engine): 87556 observations, R(int) n/a, R(sigma) 2.09 %
0 atoms on special positions; ADP restraints RIGU 0.004 0.004
start: R1 10.62 %, wR2 34.63 %
  disorder step: 2285 parameters, objective 2.454536e+05 -> 2.441921e+05 (x1.0)
  cycle 1: R1 10.39 %, wR2 30.11 %, GooF 1.515, SWAT g 1.0000 U 3.179 (7.1 s)
...
  cycle 5: R1 10.26 %, wR2 30.10 %, GooF 1.502, SWAT g 1.0000 U 3.121 (10.7 s)
warning: cycle 5: 1 atoms at the U ceiling (2 Å^2), where the displacement parameters are held
no maps: the cell volume, 82863 Å^3, is above 20000 (--maps on writes them)
warning: SWAT g held at its upper bound, 1
standard uncertainties (8538 parameters, full matrix): 42 s
no geometry table: 2120 atoms, more than 2000
SWAT g 1.0000 U 3.121 (esd none, 0.2810)
free set: R1 11.03 %, wR2 36.06 %
final, with the weights updated after the last cycle: R1 10.26 %, wR2 30.21 %, GooF 1.501
...
```

`--solvent swat` adds SHELXL's model of the diffuse solvent, which scales $F_c$ at low resolution by $1 - g\,e^{-8\pi^2 U \sin^2\theta/\lambda^2}$ with two refined parameters $g$ and $U$ ({doc}`/formulations/refinement`).

Each `cycle` covers up to 40 L-BFGS iterations. The extra `disorder step` lines
show Gauss–Newton updates for the 2285 parameters in alternate conformations.
Their strong correlations slow down L-BFGS.

Expect $R_1 = 10.26$ % and $R_\mathrm{free} = 11.03$ %. Check the limits reached
in this fit.

- In the last two macrocycles, one atom reaches the upper bound on $U$ (2 Å$^2$).
- The solvent parameter $g$ reaches its upper bound of 1, so it has no standard
  uncertainty (`esd none`).

The engine uses the full matrix for 8538 parameters and writes the uncertainties to
`runs/iam/refined.cif` ({doc}`/guides/engine/outputs`).

## Step 2: ML form factors in the engine

Run exactly two rounds with `--har-iterations 2 --convergence none`. The second round
uses form factors recalculated from the coordinates refined in the first.

```console
$ formfactory refine kinematical m.ins m.hkl runs/ml --ff ml --solvent swat --har-iterations 2 --convergence none
...
227 water O without hydrogens scatter as spherical atoms
0 atoms on special positions; ADP restraints RIGU 0.004 0.004
start, spherical atoms: R1 10.62 %, wR2 34.63 %
start: R1 10.44 %, wR2 33.94 %
...
  cycle 5: R1 9.94 %, wR2 29.20 %, GooF 1.453, SWAT g 1.0000 U 3.334 (7.2 s)
warning: cycle 5: 2 atoms at the U ceiling (2 Å^2), where the displacement parameters are held
HAR iteration 0: R1 9.94 %, wR2 29.34 %
...
HAR iteration 1: R1 9.96 %, wR2 29.35 %
...
free set: R1 10.78 %, wR2 35.49 %
final, with the weights updated after the last cycle: R1 9.96 %, wR2 29.35 %, GooF 1.456
...
```

Even before the atoms move, the ML form factors lower $R_1$ from 10.62 % to 10.44 %.
After five macrocycles it reaches 9.94 %. A second round changes little (9.96 %).

The 227 water oxygens lack hydrogens and scatter as spherical atoms in both runs.
Four atoms are at the upper bound on $U$ at the end of the ML fit.

On the observed subset of the held-out reflections, $R_\mathrm{free}$ falls from
11.03 % to **10.78 %**.

## Step 3: optional comparison in SHELXL

Switch to conjugate-gradient least squares (`CGLS`) for a faster refinement on
the CPU. Start with ten cycles and keep `-1` to exclude the test set.

```console
$ for run in shx_iam shx; do mkdir $run; sed 's/^L.S. 10 -1/CGLS 10 -1/' m.ins > $run/m.ins; cp m.hkl $run; done
$ cd shx_iam
$ shelxl m
...
 R1(Free) = 0.1114 for 4091 Fo > 4sig(Fo) and 0.1141 for all 4391 data
 R1 = 0.1037 for 77488 Fo > 4sig(Fo) and 0.1060 for all 83165 data
...
 ** Warning:    50  atoms may be split and     0  atoms NPD **
$ cd ..
```

SHELXL excludes all 4391 test reflections from refinement. Its observed-data
$R_\mathrm{free}$ uses the 4091 test reflections with $F_o > 4\sigma(F_o)$.
The observed-data $R_1$ uses 77 488 of the 83 165 working reflections.

SHELXL flags 50 sites whose elongated displacement ellipsoids suggest a split
position. No displacement tensor is non-positive definite (NPD).

For the ML refinement, `formfactory-shelxl` updates the aspherical correction
between rounds ({doc}`alanine-shelxl`). Each round runs ten CGLS cycles.

```console
$ cd shx
$ formfactory-shelxl m --rounds 10
formfactory-shelxl: 227 water O without hydrogens scatter as spherical atoms
...
 R1(Free) = 0.1161 for 4091 Fo > 4sig(Fo) and 0.1187 for all 4391 data
 R1 = 0.1003 for 77488 Fo > 4sig(Fo) and 0.1026 for all 83165 data
formfactory-shelxl: R1(Free) = 0.1085 for 4091 Fo > 4sig(Fo) with the aspherical term ...
formfactory-shelxl: converged in round 4 of 10: m.res is refined with the term in m.fab
$ cd ..
```

The ML refinement took four rounds, about five minutes on one GPU. By the
last update the correction had changed by 0.8 % and $R_1$ by 0.0001. Both
changes meet the convergence criteria. The largest shift in the preceding
round, 0.11 Å, was that of a riding hydrogen of Arg 63.

:::{warning}
Use **10.85 %** from `formfactory-shelxl` for the ML model. In the refinement run,
SHELXL calculates the `.lst` value (11.61 %) at the refined geometry with spherical
scattering on the free set. The wrapper exchanges the working and test batch labels
in a temporary copy and runs `L.S. 0 -1` on the final model. SHELXL then applies the
`.fab` correction to the original test reflections and prints their observed-data
$R_1$ as a working-set statistic. Zero cycles leave the model parameters fixed.
See {ref}`shelxl-reference-sets`.
:::

:::{dropdown} Inspecting the warning and the large shifts
SHELXL suggests a split position at 50 sites in the spherical run and at 63 in
the last ML round. The suggestions flag sites to inspect for disorder. A tensor is
non-positive definite (NPD) when at least one principal mean-square displacement
is zero or negative. Neither final model has one; in the ML run, rounds 2 and 3
each had one, which the next round removed.

The principal mean-square displacements of every atom are listed under
`Principal mean square atomic displacements` in `shx_iam/m.lst` and `shx/m.lst`.
:::

### Matching the number of cycles

So far we've run ten CGLS cycles with spherical atoms and forty with ML
form factors. To check how much of the improvement might come from the extra
cycles, continue the spherical refinement for three more rounds of ten.
Use a separate directory to keep the first listing for comparison.

```console
$ mkdir shx_iam_40
$ cp shx_iam/m.res shx_iam/m.hkl shx_iam_40/
$ cd shx_iam_40
$ for round in 2 3 4; do
>     cp m.res m.ins || break
>     shelxl m > "round-$round.log" || break
>     grep 'R1(Free)' "round-$round.log" || break
> done
$ cd ..
```

With the same weights throughout, $R_\mathrm{free}$ rose from 11.14 % to
11.29 %, and one tensor (`C_58^b`) became NPD. Extra
cycles alone didn't reproduce the improvement we saw with ML form factors.

Each round should print an `R1(Free)` line. If one is missing, check that
round's log before using the results. SHELXL can return a successful exit
status even when it stops while reading the instructions.

## Comparing $R_1$ and $R_\mathrm{free}$

| Command | Spherical $R_1$ / $R_\mathrm{free}$ (%) | ML $R_1$ / $R_\mathrm{free}$ (%) |
|---|---|---|
| `refine kinematical` | 10.26 / 11.03 | 9.96 / 10.78 |
| SHELXL with `CGLS`, four rounds of ten cycles | 10.39 / 11.29 | 10.03 / 10.85 |

The recorded ML runs have lower $R_1$ and $R_\mathrm{free}$ within each program.
For these data the engine's cutoff ($F_o^2 > 2\sigma(F_o^2)$) selects the same
observed reflections as SHELXL's cutoff. The engine includes diffuse solvent through
`--solvent swat` and uses a different optimizer. Compare the scattering models
within each row.

## Checking the model before deposition

Inspect the electron-density and difference maps to see whether they support
the minor conformation of Pro −3 and the fixed water sites.
Review occupancies, displacement ellipsoids, geometry and clashes after any
changes, then inspect the [wwPDB X-ray validation report](https://www.wwpdb.org/validation/2016/XrayValidationReportHelp).
