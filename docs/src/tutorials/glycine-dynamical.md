# Dynamical electron diffraction: glycine

Electrons can scatter several times as they cross a crystal. The experimental
{doc}`Bloch-wave model </guides/dynamical>` accounts for this multiple scattering
in the $\alpha$-glycine data from {doc}`glycine-ed`.
Five-fold cross-validation compares spherical and machine-learned (ML) form factors on
reflections left out of each refinement ({doc}`/concepts`).

You'll need {doc}`formfactory and the density model </installation>` and the five files
in `glycine-dynamical` (1.6 MB, {ref}`tutorial-data`). The commands use the bundled
Jana and PETS2 files with the formfactory engine.

:::{warning}
Each command takes a few minutes and needs about 5 GiB of free GPU memory.
For a smaller GPU, see “If the GPU is too small” below.
:::

## Preparing the files

```console
$ cp -r formfactory/docs/tutorials_data/glycine-dynamical glycine-dynamical
$ cd glycine-dynamical
```

Keep the intensities from different frames separate. Even for the same reflection,
multiple scattering makes the intensity depend on orientation and crystal thickness.
The engine uses each frame's orientation and refines the thickness alongside the structure.

:::{dropdown} Data source and file formats

`m.ins` is a SHELX version of the deposited Jana model (Klar et al., Zenodo 7185657).
The PETS2 data are in `aGly7gd_filter_dyn_s2m5.cif_pets`. The Jana files
`glycine_dyn.m42`, `.m50` and `.m90` contain the zone axes, cell and intensities.

Each frame is a diffraction pattern recorded at one step of the crystal rotation.
The first PETS2 loop lists the zone axis $(u,v,w)$ and tilt angle $\alpha$ in
degrees for each of the 76 frames.

```text
_diffrn_zone_axis_id
_diffrn_zone_axis_u
...
   1  0.31459 -1.00000 -0.14316     0.900   -10.109     0.047   230.328     1.068
   2  0.30155 -1.00000 -0.12399     0.900    -9.430     0.016   230.341     1.047
...
```

In the second loop, the last column identifies the frame for each measured intensity.

```text
   3   2  -7       56.49       29.49     1
   4   2  -7     6500.96      142.35     1
```

:::

## Step 1: spherical atoms, with cross-validation

Thickness and frame scales can improve the fit even if the structure is no better.
Check the fit on reflections excluded from refinement.

`--folds 5` randomly splits symmetry-unique reflections into five groups. Each fit starts
from the same input and leaves out a different group. The reported held-out R pools
the predictions for all five groups ({doc}`/guides/dynamical`).

```console
$ formfactory refine dynamical m.ins aGly7gd_filter_dyn_s2m5.cif_pets runs/iam --ff iam --folds 5 \
    --jana-m42 glycine_dyn.m42 --jana-m50 glycine_dyn.m50 --jana-m90 glycine_dyn.m90 \
    --rsg-max 0.7 --dsg-min 0.0015 --thickness 401.9969 --thickness-model crystal \
    --thickness-profile flat --mosaic 0 --steps-per-degree 60 --no-checkpoint
warning: formfactory refine dynamical is experimental: its commands and options may change; it is validated against deposited dynamical refinements on the cases the documentation lists
warning: WGHT ignored: the dynamical refinement takes its reflections from the data files, weights them by Jana's 1/(sigma(F)^2 + (0.01 F)^2) and has no restraints
8398 of 9242 intensities taken from the .m90
10 atoms, 76 frames, 2016 of 9242 reflections used, 532 integration blocks
  cycle 1: R(obs) 6.67 %, change -0.218 % (10.1 s)
  cycle 2: R(obs) 6.67 %, change -0.004 % (7.0 s)
  cycle 3: R(obs) 6.67 %, change +0.004 % (6.4 s)
  cycle 1: R(obs) 6.52 %, change -0.287 % (7.5 s)
  cycle 2: R(obs) 6.48 %, change -0.041 % (6.4 s)
  cycle 3: R(obs) 6.48 %, change -0.003 % (6.7 s)
fold 0: R_work 6.48 R_free 9.25 (n 339)
...
fold 4: R_work 6.50 R_free 8.73 (n 327)
iam: R(obs) 6.67 R(all) 7.56, R_free 8.75, t = [419.4] A
```

To match the deposited refinement, we used the same reflection selection and rotation
integration settings, a flat crystal initially 402 Å thick and no beam spread.
`--no-checkpoint` saves time by retaining the forward calculation in memory.
We kept the defaults of three macrocycles of 15 iterations, a single table,
`--free-seed 0` and single precision.

The `WGHT` warning is expected. Dynamical refinement uses Jana2020 weights.
Of the 9242 PETS2 intensities, 8398 have matching Jana values in `.m90`, which
replace the PETS2 measurements. The fit uses 2016 reflections and 532 integration blocks.

The first three macrocycles refine positions, displacement parameters and thickness
on the full selection. Here $R(\mathrm{obs}) = 6.67$ % for $I > 3\sigma(I)$,
and the refined thickness is 419 Å.

Each cross-validation fit starts from the original model and runs for three macrocycles.
Compare `R_work` on the fitted reflections with `R_free` on the held-out reflections.
Across the five fits, `R_free` ranges from 7.36 % to 10.37 %, with a pooled value of 8.75 %.

The run directory contains the statistics (`result.json`), model (`refined.res`)
and held-out intensities (`holdout.npz`).

## Step 2: ML form factors

Since `R_free` varies considerably between folds, we'll keep the same random
seed (`--free-seed 0`, the default). That way we compare the two models on
the same reflections in each fold.
Change `--ff iam` to `--ff ml` and save the results in a separate directory.

```console
$ formfactory refine dynamical m.ins aGly7gd_filter_dyn_s2m5.cif_pets runs/ml --ff ml --folds 5 \
    --jana-m42 glycine_dyn.m42 --jana-m50 glycine_dyn.m50 --jana-m90 glycine_dyn.m90 \
    --rsg-max 0.7 --dsg-min 0.0015 --thickness 401.9969 --thickness-model crystal \
    --thickness-profile flat --mosaic 0 --steps-per-degree 60 --no-checkpoint
...
  cycle 1: R(obs) 5.94 %, change -0.813 % (10.0 s)
  cycle 2: R(obs) 5.83 %, change -0.109 % (7.5 s)
  cycle 3: R(obs) 5.82 %, change -0.007 % (7.2 s)
...
fold 0: R_work 5.76 R_free 8.14 (n 339)
...
ml: R(obs) 5.82 R(all) 6.70, R_free 7.31, t = [472.0] A
```

All five fits use the same ML table, calculated at the starting geometry in `m.ins`.
The refined thickness is 472 Å with ML and 419 Å with spherical atoms.

## If the GPU is too small

- Omit `--no-checkpoint` to recompute parts of the Bloch solution during the backward pass.
- Reduce `--gpu-memory` to solve smaller batches of Bloch matrices. The default is
  one eighth of the free GPU memory, in GB.
- Use `--device cpu` for both density prediction and the Bloch calculation. The default
  CPU batch size is 2 GB ({doc}`/guides/dynamical`).

As a last resort, `--exclude-frames` omits selected frames by zero-based index.
This changes the data, so the results below no longer apply.

## Comparing the held-out R

| Fit | Spherical (%) | ML (%) |
|---|---|---|
| $R(\mathrm{obs})$, full refinement | 6.67 | 5.82 |
| Held-out R, pooled over five folds | 8.75 | 7.31 |

The ML fit improves the held-out R in every fold, by 0.8 to 2.3 percentage points.
The variation between folds reaches 3.0 points, so report the pooled result.

```{figure} glycine-dynamical-folds.svg
:width: 80%
:alt: Held-out R of the five folds, spherical and ML

Held-out R of each fold; a line joins the two values of a fold.
```

:::{dropdown} Reproducing the plot
:icon: code

Save {download}`plot_glycine_dynamical_folds.py <../../tutorials_figures/plot_glycine_dynamical_folds.py>`
in `glycine-dynamical/` after both refinements. The script needs Matplotlib. It reads
`runs/iam/result.json` and `runs/ml/result.json`, prints the R factors and writes
`glycine-dynamical-folds.png`.

Run the script from `glycine-dynamical/`.

```console
$ python plot_glycine_dynamical_folds.py
```
:::
