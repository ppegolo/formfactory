# Kinematical electron diffraction: glycine

The charged NH$_3^+$ and COO$^-$ groups in $\alpha$-glycine scatter electrons strongly
at low angles. How much do machine-learned (ML) form factors improve the fit there?

Use a kinematical model, which assumes each electron scatters once.
You'll need {doc}`formfactory and the density model </installation>`, the two
{ref}`glycine input files <tutorial-data>` (19 kB), and either SHELXL for Steps 1–2
or Olex2 for Step 3. For the SHELXL runs, configure formfactory and put `shelxl`
on your shell's path. Each refinement takes less than a minute.

## Preparing the files

```console
$ cp -r formfactory/docs/tutorials_data/glycine-ed glycine-ed
$ cd glycine-ed
```

`glycine.ins` has riding hydrogens, with `AFIX 23` for the CH₂ group and `AFIX 137`
for the NH₃ group. The first number on the `CELL` card is the wavelength.

```text
CELL 0.02508 5.0893 11.8124 5.4668 90.000 112.0058 90.000
```

The wavelength is below 0.1 Å, so formfactory selects electron form factors
({doc}`/guides/electron`). These describe the electrostatic potential of both nuclei
and electrons.

:::{dropdown} Data source

`glycine.hkl` holds 619 merged intensities to 0.588 Å resolution from Klar et al.
(*Nat. Chem.* 15, 848, 2023, Zenodo 7185657): those of `glycine_kin.m90` in the Jana2020 files of
the record, not those of its CIF. The `README.md` alongside the input
files gives the source and licence. The {doc}`glycine-dynamical` tutorial uses the
unmerged data from the same experiment.
:::

For SHELXL, keep the spherical and ML refinements in separate directories.
For Olex2, go to Step 3.

```console
$ for run in iam ml; do mkdir $run; cp glycine.ins glycine.hkl $run; done
```

## Step 1: a reference refinement with spherical atoms

```console
$ cd iam
$ shelxl glycine
...
 R1 = 0.1626 for 527 Fo > 4sig(Fo) and 0.1753 for all 619 data
$ cd ..
```

SHELXL uses its built-in X-ray scattering factors unless you supply coefficients.
The `SFAC` cards in `glycine.ins` supply Peng's electron scattering factors
(*Micron* 30, 625, 1999, Table 3), one card per element.

```text
SFAC C 0.1361 0.3731 0.5482 3.2814 1.2266 13.0456 0.5971 41.0202 0 0 0 0 =
  0.75 12.011
```

SHELXL issues a `DISP` warning at this wavelength. It is a prompt to check the
dispersion terms in an X-ray refinement. Here the `SFAC` cards already specify
the electron scattering factors and zero dispersion terms.

The goodness of fit is 3.044, so the residuals are larger than expected under
the chosen weights. In the starting model all displacement tensors are positive
definite. After 20 cycles, the smallest principal mean-square displacement of
C2 is −0.0003 Å². A negative mean-square displacement is
unphysical, so SHELXL flags the displacement tensor as non-positive definite (NPD).
The listing also suggests `EXTI` (extinction) or `SWAT` (diffuse solvent) after
the variance analysis. Those are generic prompts about intensity mismatches. The
kinematical model leaves out repeated electron scattering.

## Step 2: ML form factors in SHELXL

Use `formfactory-shelxl` to update the form factors between refinements.
`--rounds 10` sets the maximum number of rounds.

```console
$ cd ml
$ formfactory-shelxl glycine --rounds 10
...
 R1 = 0.1531 for 527 Fo > 4sig(Fo) and 0.1663 for all 619 data
formfactory-shelxl: converged in round 3 of 10: glycine.res is refined with the term in glycine.fab
$ cd ..
```

Look for `electron` in the `aspherical term` line. After round two, the correction
changes by 0.3 % and $R_1$ by 0.0001. Both changes meet the convergence criteria,
so SHELXL runs once more with the updated correction.

Compare the entries for C2 under `Principal mean square atomic displacements`
in `iam/glycine.lst` and `ml/glycine.lst`. A lower $R_1$ alone tells us
little about the displacement ellipsoid of an individual atom.

As a check, we also ran three rounds of 20 cycles with spherical atoms,
starting each round from the previous `.res` file. Even after 60 cycles,
$R_1$ was still 16.26 % and the smallest principal mean-square displacement of C2
was still −0.0003 Å².

## Step 3: the same refinement in Olex2

In SHELXL we kept the riding hydrogens at the X–H distances normally used for
X-ray data. In Olex2 we can repeat the comparison with the longer distances
measured by neutron diffraction. To separate the effect of bond length from
that of the form factors, use the same distances in each pair of refinements.

Use the {ref}`Olex2 console script <olex2-console-script>` from `glycine-ed/` with
`OLEX2_DIR` set as in the alanine tutorial. The script runs `olex2.refine` with
fixed weights and updates the ML table between rounds.

:::{warning}
Use dedicated output directories and keep the inputs outside them. The script
deletes each output directory before running.
:::

::::{tab-set}
:::{tab-item} X-ray distances

Keep the riding-hydrogen distances in the bundled `glycine.ins`. These are the
distances used in the SHELXL comparison.

```console
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" glycine.ins glycine.hkl olex2_xray_iam --cycles 60
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" glycine.ins glycine.hkl olex2_xray_ml --ml --cycles 20 --rounds 8
```
:::
:::{tab-item} Neutron distances

Neutron distances place the hydrogens at the nuclei. The ML model accounts for the
bonding density separately. With `--neutron-xh`, the script applies `UpdateAfix`
using Olex2's `etc/neutron.dist` to each starting model.

```console
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" glycine.ins glycine.hkl olex2_neutron_iam --neutron-xh --cycles 60
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" glycine.ins glycine.hkl olex2_neutron_ml --neutron-xh --ml --cycles 20 --rounds 8
```
:::
::::

:::{dropdown} Refining in the Olex2 GUI

Use fresh copies of the input files for the spherical and ML runs. For neutron
distances, run `UpdateAfix` with the path to Olex2's `etc/neutron.dist` in each
copy and save the updated models as `glycine.ins`. Select `olex2.refine` and keep
the weights fixed. For the reference, refine with spherical electron scattering
factors and NoSpherA2 disabled. For ML, generate the initial table in the ML
directory.

```console
$ formfactory tsc glycine.ins glycine.hkl glycine.tsc
formfactory tsc: columns exchanged as Olex2 pairs the riding hydrogens (AFIX 23 on C1: H1a H1b; AFIX 137 on N1: H1c H1d H1e)
wrote glycine.tsc (10 scatterers, 2.9 s)
```

Olex2 reorders riding hydrogens in CH₂ and NH₃ groups. The message confirms that
formfactory has exchanged the corresponding columns ({doc}`/guides/olex2`).

Open `glycine.ins` in Olex2, enable NoSpherA2, select `glycine.tsc` as the source
and refine. After each round, rebuild the table from `glycine.res`, reload it and
continue from the saved coordinates. Stop when the largest coordinate shift is
below 0.001 Å.
:::

## Comparing spherical and ML $R_1$

The table reports $R_1$ for the observed subset of the merged reflections,
$F_o > 4\sigma(F_o)$ (527 reflections in SHELXL).

| Program, riding H at | $R_1$ spherical (%) | $R_1$ ML (%) |
|---|---|---|
| SHELXL, X-ray distances | 16.26 | 15.31 |
| Olex2, X-ray distances | 16.33 | 15.29 |
| Olex2, neutron distances | 15.52 | 14.69 |

Report the X–H distances alongside $R_1$. In Olex2, switching to neutron distances
lowers $R_1$ by 0.6 to 0.8 percentage points, comparable to the 0.8 to 1.0 points
gained by using ML form factors. At the same distances, SHELXL and Olex2 agree
within 0.07 points.

The lower $R_1$ measures an improvement within the kinematical model. Judging the
physical plausibility of the fit also requires checking the displacement parameters
and goodness of fit. The {doc}`glycine-dynamical` tutorial accounts for repeated
scattering using the unmerged, orientation-dependent frames from the same
experiment. Its $R(\mathrm{obs})$ selects observations with $I > 3\sigma(I)$,
so it covers a different set of observations from the merged comparison here.

The shell comparison uses all 619 merged reflections from the two Olex2 runs at
neutron distances. The largest gain, about 3 percentage points, is at
$\sin\theta/\lambda < 0.3$ Å$^{-1}$, where scattering is most sensitive to bonding
and charge transfer.

```{figure} glycine-ed-shells.svg
:width: 100%
:alt: R1 per resolution shell of glycine electron diffraction, spherical and ML

$R_1$ of the Olex2 refinements at neutron X–H distances, per shell of $\sin\theta/\lambda$ (Å$^{-1}$), with 33 to 172 reflections per shell.
```

:::{dropdown} Reproducing the plot
:icon: code

Save {download}`plot_glycine_ed_shells.py <../../tutorials_figures/plot_glycine_ed_shells.py>`
in `glycine-ed/`. Copy the `LIST 6` file `glycine.fcf` that Olex2 writes after the spherical
refinement to `iam.fcf` in that directory. Copy the file from the last ML round to `ml.fcf`.
The script needs Gemmi, NumPy and Matplotlib. It writes `glycine-ed-shells.png`.

For the console runs, use `olex2_neutron_iam/glycine.fcf` and
`olex2_neutron_ml/glycine.fcf` as the two source files.

Run the script from `glycine-ed/`.

```console
$ python plot_glycine_ed_shells.py
```
:::
