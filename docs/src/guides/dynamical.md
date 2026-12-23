# Dynamical electron diffraction (experimental)

A diffracted electron can scatter again before leaving the crystal.
`formfactory refine dynamical` uses Bloch waves to account for multiple scattering
in 3D electron diffraction. For the single-scattering approximation, see {doc}`electron`.

:::{admonition} Experimental
The {doc}`engine` interface may change. See {doc}`/credits` for validation data
and {doc}`/tutorials/glycine-dynamical` for a worked refinement.
Solver tests cover two-beam Pendellösung, the thin-crystal limit and flux conservation
without absorption.
:::

## Running a dynamical refinement

To refine a model with machine-learned (ML) form factors against PETS2 data, with five folds of
cross-validation, run:

```console
$ formfactory refine dynamical m.ins data_dyn.cif_pets runs/dyn --ff ml --folds 5
```

The intensities are computed from a Bloch-wave solution in the orientation and thickness of each
frame. The potential is built from electron form factors (the dynamical formulation,
{doc}`/formulations/dynamical`, gives the equations).

`--ff` is required and takes one of three values:

- `iam` for spherical atoms;
- `ml` for a table of the density model, built in memory at the starting geometry. `--save-table`
  also writes it as `table.tsc`;
- `table` for an electron `.tsc` given by `--table`, which must cover every index to twice
  `--g-max`.

The thickness starts at 400 Å. For a crystal of another thickness, give `--thickness` in Å, one value
per crystal.

The options that set the thickness model, the beam and the reflection selection are listed in
{doc}`../reference/engine-cli`. Their defaults are those of the deposited refinement of L-tyrosine:

- the tilt law, `--tilt-c` 0.473;
- the ribbon profile, `--thickness-profile ribbon`, `--flatness` 0.3 and `--thickness-points` 8;
- the beam spread, `--mosaic` 0.008°.

For another crystal, set them from its own data.

## Reading the input data

The engine reads one data file per crystal, in one of these formats:

- `*_dyn.cif_pets` from PETS2;
- `.cif_cap` (dynamical) or `.cif_od` (reduction) from CrysAlisPro.

With the default `--format auto`, the format is taken from the suffix. For a file with another
suffix, give `--format pets`, `crysalis` or `crysalis-od`:

```console
$ formfactory refine dynamical m.ins crystal1.cif_cap runs/dyn --ff ml
```

Several files are refined together as crystals of one structure, and they must share one wavelength.
The coordinates are refined in the cell of the data: the `.m50` cell with `--jana-m50`, otherwise
that of the first file. `refined.res` gives this cell on its `CELL` card. A warning names both cells
in two cases:

- the cell of the data differs from the `CELL` of the model by more than three standard
  uncertainties of its `ZERR` card;
- two crystals have different cells.

If you have already refined the data in Jana2020, its files can be used with the PETS2 data:

- `--jana-m42` reads its refined zone axes and orientation corrections; its unused zones are left out
  of the least squares;
- `--jana-m50` reads its cell;
- `--jana-m90` reads its intensities, where they match a reflection;
- `--jana-blocks` gives the Refblock of each data file, for several crystals in one `.m42`.

```console
$ formfactory refine dynamical m.ins data_dyn.cif_pets runs/dyn --ff iam --jana-m42 m.m42 --jana-m50 m.m50 --jana-m90 m.m90
```

The settings of the Jana2020 refinement are read by hand from its files:

| Jana2020 | Where | Option |
|---|---|---|
| `gmax` | `.m42` | `--g-max` |
| `sgmax` | `.m42` | `--sg-matrix` |
| `sgmaxr` | `.m42` | `--sg-refine` |
| `csgmaxr` | `.m42` | `--rsg-max` |
| `dsgmin` | `.m42` | `--dsg-min` |
| `intsteps`, over the frame step of the PETS2 file | `.m42` | `--steps-per-degree` |
| `snlmx` of the `refine` block, times 2 | `.m50` | `--g-max-refine` |
| thickness of the zones | `.m42` | `--thickness`, with `--thickness-model crystal --thickness-profile flat` when all zones share one |

Jana2020 has no beam spread, so give `--mosaic 0` to compare with its refinement. In the
{doc}`glycine tutorial </tutorials/glycine-dynamical>`, 42 steps over frames of about 0.7° give
`--steps-per-degree 60`.

## Refined parameters

Dynamical refinement adjusts positions and displacement parameters. It supports
riding hydrogens (`AFIX`), disorder (`PART`, `FVAR`) and fixed codes. Occupancies and free
variables stay at their input values: a warning names each occupancy written without a fixed code
and each free variable, and `held` in `result.json` lists them.

The engine lists unsupported instructions and stops before refining. These include
restraints, `EXTI`, `SWAT`, `TWIN` and rigid groups. Reflection data come from separate
files, so the engine warns and ignores `WGHT`, `MERG`, `SHEL`, `OMIT`, `DEFS` and `CONN`.

The least squares is on $F$, with the weights of Jana2020,
$w = 1/(\sigma(F)^2 + (0.01\,F)^2)$. Intensities are converted to $F$ as stated by Klar *et al.*
[{ref}`27 <ref-klar2023>`]:

- a reflection with $I < 0.01\,\sigma(I)$, negative ones included, enters with $F_o = 0$ and
  $\sigma(F_o) = 5\sqrt{\sigma(I)}$;
- any other enters with $F_o = \sqrt{I}$ and $\sigma(F_o) = \sigma(I)/2F_o$.

A change close to zero over the last macrocycle does not prove convergence when the start is
far from the solution, as a kinematical model is. Continue from `refined.res` with more
`--cycles` or `--iterations` until $R(\mathrm{obs})$ stops falling.

With `--har-iterations N` and `--ff ml`, the table is rebuilt at the refined geometry and the model
refined again, `N` times in all. The engine runs all requested rounds without testing for convergence.

## Cross-validating the refinement

With `--folds K`, the engine randomly divides symmetry-unique reflections into $K$
groups (`--free-seed` sets the seed). After the last HAR round, it runs one independent
refinement per group, excluding that group from the fit. Use `--fold-cycles` to set
the number of macrocycles for each fit. The default is `--cycles`. Each fit sets the scale of a
frame from its work reflections in that frame with a positive observed amplitude and a non-zero
weight. A split that leaves a frame with held-out reflections but no such work reflection stops the
run before the first fit. Fewer folds, another seed or leaving the frame out with
`--exclude-frames` avoids it.

Each fit uses the original geometry, thickness, tilt, beam spread, solver and starting
table. The pooled $R_\mathrm{free}$ measures agreement on the excluded reflections
({doc}`/concepts`).

## What a run writes

Use `formfactory refine report` to inspect the results. Both R factors compare
observed and calculated amplitudes. $R(\mathrm{obs})$ includes only reflections
with $I > 3\sigma(I)$, while $R(\mathrm{all})$ includes the full selection.

| File | Contents |
|---|---|
| `result.json` | `R1` and `R1_all` for the two R factors, `folds` and `free` for cross-validation, `held` for the occupancies and free variables held at their input values, and the {doc}`shared fields <engine/outputs>`. Both `wR2` and `goof` are `null`, as are the R factors of a fold subset with no reflection above $3\sigma(I)$, whose `n_obs` is then 0. |
| `refined.res` | Refined model with the unit cell from the diffraction data |
| `holdout.npz` | with `--folds`: observed, sigma and calculated intensities of the held-out reflections |
| `table.tsc` | with `--save-table`: the `ml` table (`table_<k>.tsc` after a HAR round) |

## Cost and memory

The Bloch matrices are solved in batches of at most `--gpu-memory` GB, by default an eighth of the
free device memory (2 GB on a CPU).

By default, only the eigendecompositions of the matrices are kept for the backward pass, and the rest
of the forward pass is computed again. With `--no-checkpoint`, the whole forward pass is kept, which
is faster and takes more memory.

`--distributed` (experimental) shares the frames out over several GPUs by the cost of their matrices
({doc}`clusters` shows how to launch it). With `--folds` it shares out the refinements instead: the
first process refines against all reflections, and the folds go to the processes in turn. Each
refinement runs whole on one GPU, as in a run with one process.
