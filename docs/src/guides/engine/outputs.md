# Engine outputs

Pass the run directory to `formfactory refine report` or `formfactory refine map`. The last line of a kinematical refinement lists the available files.

```text
wrote runs/ml in 85 s: coefficients.npz, fo.cube, geometry.json, iteration_0.res, peaks.json, refined.cif, refined.fcf, refined.npz, refined.res, reflections.npz, residual.cube, result.json
```

## The run directory

| File | Contents |
|---|---|
| `result.json` | the R values and statistics of the run (table below), the statistics per resolution shell, the history of each cycle and round, the options and the provenance |
| `refined.res` | the refined model |
| `iteration_k.res` | the model from HAR round `k` when a further round follows |
| `refined.cif` | the CIF of the refined model, in a data block named after the input file, with full-matrix standard uncertainties for up to `--su-parameters` parameters (10 000 by default) and bond and angle tables for up to 2000 atoms; the $R_1$ and $wR_2$ of the free set are in `_refine_special_details` |
| `refined.fcf` | the reflection list, in a block of the same name |
| `refined.npz` | fractional coordinates, Cartesian $U$ and labels of the refined model |
| `geometry.json` | the bond, angle and hydrogen-bond tables with their standard uncertainties, for models of up to 2000 atoms |
| `reflections.npz` | $F_o^2$, $F_c^2$ and the weight of each reflection |
| `residual.cube`, `fo.cube`, `peaks.json`, `coefficients.npz` | the residual and $F_o$ maps, the Q peaks and holes of the residual map with their heights in e/Å³ and in units of the map's rms (`height_rms`), and the map coefficients |
| include files | the files named by the `+name` lines that `refined.res` keeps. The run uses an existing copy with the required bytes in place, or copies the include from beside the input. A conflict with an unrelated or edited file stops the run, including a file that would take precedence over a `.rests` include. An include with the name of a file of this table is refused |
| `.formfactory-run-*` | reserved names: the staging directory the run writes into until it has written `result.json`, the backup of the earlier run while the new files move in, and the lock file `.formfactory-run-lock` that keeps a second run out ({doc}`../engine`) |

By default, the engine writes maps for cells of up to 20 000 Å$^3$. Use `--maps on` to write
them for any cell or `--maps off` to skip them. Set the grid spacing with `--map-spacing`
(default 0.25 Å). For twinned data the maps use detwinned $F_o$, as in SHELXL: each $F_o^2$ is
divided among the twin components in proportion to their calculated contributions. The maps
leave out the $f''$ of `DISP` and correct $F_o$ for it, as SHELXL's `LIST 6` does. The standard uncertainties in the geometry tables use the coordinate
covariance only.

If `refined.cif` cannot be written, the run stops with an error.

A forced rerun replaces or removes files from the earlier run whose contents still match its
record. Files used in place and edited outputs are preserved. If the new run needs to write to
one of those paths, move the conflicting file or choose another run directory. For older results
without an output record, FormFactory recognizes conventional outputs from their filenames and
the available run metadata. It cannot verify edits to those files.

## `result.json`

Both refinement commands write these fields. A value of `null` means the quantity doesn't apply or is undefined, such as an R factor over no reflection; the file holds no `NaN`.

| Key | Contents |
|---|---|
| `ins` | the instruction file of the run |
| `ff` | `iam`, `ml` or `table` |
| `radiation` | `xray`, `electron` or `electron-dynamical` |
| `R1`, `R1_all` | $R_1$ on $F_o > 4\sigma(F_o)$ and on all reflections; for a dynamical run, $R(\mathrm{obs})$ with $I > 3\sigma(I)$ and $R(\mathrm{all})$ |
| `wR2`, `goof` | $wR_2$ on $F^2$ and the goodness of fit |
| `R1_free`, `wR2_free` | the same on the free set: the reflections with batch number −1 in the `.hkl`, those of `--free-file`, or a random fraction (`--free-fraction`) |
| `n_refl` | number of reflections in the refinement |
| `argv`, `options` | the command line and the options of the run, with its settings |
| `seconds` | time by stage, with `total` |
| `provenance` | the formfactory version and git commit, torch and the other packages, the GPU, the path and SHA-256 of the density model, the number of processes, the host and the working directory, which the relative paths of `argv` and `inputs` refer to |
| `inputs` | the SHA-256 of each input file, by the path given |
| `outputs` | the SHA-256 of each file written or copied into the run directory, by relative path, excluding `result.json` itself |
| `shift_su`, `shift_su_parameter` | the largest shift over standard uncertainty of the last cycle and the parameter that has it (engine) |
| `basf`, `basf_esd` | the refined twin fractions and their standard uncertainties (engine, with `TWIN`) |
| `swat` | the refined `SWAT` $g$ and $U$, their standard uncertainties (`null` for a parameter at its bound) and the parameters held at a bound |
| `swat_warning` | present when a run with `--swat-bounds off` ends with the `SWAT` parameters outside the range of a solvent layer ({doc}`../troubleshooting`) |

With `--json`, the command prints the summary of `result.json` to standard output and the progress lines to standard error.

## Reports and maps

To write a Markdown report of one or more runs, or a map with its list of peaks and holes, run:

```console
$ formfactory refine report runs/iam runs/ml > report.md
$ formfactory refine map runs/ml --kind difference
wrote runs/ml/difference.cube: grid 25x54x25, rms 0.056, min -0.337, max 0.221 e/A^3
       Q1   0.221 e/A^3    3.9 rms  0.39 A from H5
       Q2   0.208 e/A^3    3.7 rms  0.72 A from H12
...
    Hole1  -0.337 e/A^3   -6.0 rms  0.24 A from H8
...
```

`map` takes `--kind` of `difference`, `fo`, `fc` or `2fo-fc` (the default), `--spacing`, `--out` (the cube file, `RUN/KIND.cube` by default) and `--peaks`, the number of peaks and of holes to list (20 by default). It needs the `coefficients.npz` of a run that wrote maps.
