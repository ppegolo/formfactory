# Refinement engine

Use `formfactory refine` to include aspherical form factors in the least-squares calculation
of standard uncertainties. With `--exact`, the calculation also accounts for how the form
factors change as atoms move.

The engine runs on a CPU or GPU and accepts three scattering models.

- spherical atoms;
- machine-learned (ML) form factors from the density model;
- a NoSpherA2 table.

The kinematical engine can write full-matrix standard uncertainties and residual maps. See
{doc}`../formulations/refinement` for the equations or {doc}`dynamical refinement <dynamical>`
for electron data with multiple scattering.

:::{admonition} Experimental
The engine interface may change. For refinements you plan to deposit, use
{doc}`SHELXL or Olex2 with formfactory <../quickstart>`.
:::

(engine-refine)=
## Running a first refinement

If you already have a SHELX model and reflections, use them in the refinement commands below in
place of `prep/m.ins` and `prep/m.hkl`. See {doc}`engine/input` for the supported inputs.

To start from a CIF and its reflections, convert them to SHELX files. For this step, install SHELXL to obtain
dispersion values at its tabulated wavelengths. At other X-ray wavelengths, formfactory calculates
the values directly. See {ref}`install-shelxl` for setup.

```console
$ formfactory refine prepare cif structure.cif prep/
```

The command uses the CIF-format reflections in `structure.hkl` if present or the reflections
embedded in `structure.cif`. Override the reflection file with `--fobs`; a file that does not exist is an error. Embedded rows whose `_refln_include_status` (or `_refln_observed_status`) is `x`, `-`, `h` or `l` are left out, and `check.json` counts them under `excluded_reflections`.

In `prep/`, look for the model (`m.ins`), reflections (`m.hkl`) and report (`check.json`). Check the report for changes such as renamed atoms or raised $U_\mathrm{iso}$ values.

Start with spherical atoms. Free the hydrogen positions in both runs so that only
the scattering model changes.

```console
$ formfactory refine kinematical prep/m.ins prep/m.hkl runs/engine_iam --ff iam --free-h all
```

Repeat with ML form factors.

```console
$ formfactory refine kinematical prep/m.ins prep/m.hkl runs/engine_ml --ff ml --free-h all
```

`--free-h all` refines the hydrogen positions and keeps their $U_\mathrm{iso}$ tied to the parent
atoms. Look for the final R values and the list of {doc}`output files <engine/outputs>`. To compare
the runs, generate a Markdown report.

```console
$ formfactory refine report runs/engine_iam runs/engine_ml
```

The report compares the R factors, resolution shells, residual map peaks, geometry and
reflections with the largest discrepancies.

Override the configured device for a single run with `--device cpu` or `--device cuda`.
See {ref}`choose-device` for device selection.

## Choosing the form factors

The `--ff` option sets the scattering model:

- `ml` (the default) for ML Hirshfeld form factors from the density model (`--model`);
- `iam` for spherical free atoms;
- `table` for a NoSpherA2 `.tsc` or `.tscb` file given by `--table`, for example a databank table
  written by DiSCaMB or Olex2/NoSpherA2:

```console
$ formfactory refine kinematical prep/m.ins prep/m.hkl runs/tab --ff table --table model.tscb
```

A binary `.tscb` is memory-mapped, which keeps the memory low for a protein. The engine adds the
`DISP` values of the instructions to a table without `AD: TRUE`. An index missing from the table is
read from its Friedel mate. A table that lacks other indices stops the run, and the message gives the
range the table must cover.

(har-iterations)=
## Hirshfeld atom refinement rounds

With `--ff ml`, each round starts with a new set of form factors calculated at the
current geometry. The default limit is six rounds, or twelve with `--exact`.
Spherical atoms (`--ff iam`) and external tables (`--ff table`) require only one round.

Use `--convergence` to choose when to stop.

- `fc` (default) requires three conditions. Between rounds, $F_c$ must change by less
  than 1 % and $R_1$ by at most 0.0001. Each coordinate and displacement parameter
  must shift by less than 0.05 of its standard uncertainty.
- `shift` stops when the largest coordinate shift falls below `--tol` (default 0.001 Å).
- `none` runs all `--har-iterations N` rounds.

If you reach the round limit with `fc`, check which criteria failed. Here the largest
shift relative to its standard uncertainty was in the $z$ coordinate of N3.

```text
HAR not converged after 2 iterations: largest shift 0.0041 Å; F_c changed by 0.00074, R1 by 7e-06 (met, limits 0.01 and 0.0001); largest shift/s.u. 0.081 for N3 z (not met, limit 0.05)
```

In proteins, water molecules and hydrogen atoms sometimes move even after $R_1$ and
$R_\mathrm{free}$ level off. Check the shifts in `result.json` under `har_iterations`
({doc}`engine/outputs`) before deciding whether to run more rounds.
The {doc}`/tutorials/pdb-3ui4` example uses two rounds.

## Objective and defaults

The engine minimises the SHELXL-weighted residual on $F^2$ plus the restraints, scaled as in SHELXL,
and refreshes the weights between macrocycles. Standard uncertainties come from the inverse normal
matrix ({ref}`sec-engine-theory`). The defaults are below, and every option is listed in
{doc}`../reference/engine-cli`.

| Setting | Default | Option |
|---|---|---|
| Hydrogen positions | riding | `--free-h {none,ordered,all}` |
| Solvent | SHELXL's diffuse-solvent model if the instructions have a `SWAT` card, none otherwise | `--solvent {auto,none,swat}` |
| `SWAT` $g$ and $U$ | held in $0\le g\le 1$ and $1\le U\le 10$ Å², the range of a solvent layer ({doc}`../formulations/refinement`) | `--swat-bounds {on,off}` |
| Precision | single; the ML form factors in double | `--precision {double,mixed,single}` |
| Weights | SHELXL's | `WGHT` card |
| Principal displacement parameters | at most 2 Å², as in SHELXL | `--max-u` |
| Macrocycles, L-BFGS iterations per macrocycle | 5, 40 | `--cycles`, `--iterations` |
| HAR rounds | `--ff ml`: at most 6 (12 with `--exact`) until `--convergence` is met; otherwise 1 | `--har-iterations`, `--convergence`, `--tol` |
| Density charge | each predicted density scaled to the electron count of the formula, with a warning on large corrections ({doc}`../formulations/density`) | none |

The ML form-factor table stays on the GPU while it fits, then moves to host memory and then to a
scratch file (the {doc}`clusters` guide estimates its size). The accepted instructions, fixed codes,
riding atoms and rigid groups are listed in {doc}`engine/input`.

## Config files and reruns

`refine kinematical` can also read its options from a TOML file, `--config run.toml`. The keys are
the names of the flags, for example `cycles = 3`, `ff = "iam"`, `exact = true` or
`fragment = ["FE1:0:6"]`. Flags on the command line take precedence. The model, device and structure
settings come from the same sources as for the table commands ({doc}`../reference/settings`).

A run directory that already holds a `result.json` is not refined again:

- if the result was made with the same arguments, input files, density model, device and formfactory
  code, it is reused;
- otherwise the command stops and names the options that differ. To refine again and replace the
  run, add `--force`.

A refinement writes its files into a staging directory `.formfactory-run-*` inside the run
directory and moves them into the run directory once it has written `result.json`. Until then the
run directory stays as it was, and a run that stops with an error or Ctrl-C removes its staging
directory. With `--force`, the new files replace those of the earlier run: the earlier files first
move into a backup directory `.formfactory-run-backup-*`, then the new files move in, `result.json`
last, and the backup is removed. If a move fails, the new files are removed and the earlier run goes
back in place. No other file of the run directory changes.

One run at a time writes into a run directory. While a run is open it holds the file
`.formfactory-run-lock` locked, and a second run on the same directory stops at the start with
"another run is writing into". The operating system releases the lock when a run ends or is
killed. The next run clears what a killed run left behind: its staging directory, and its backup,
which goes back into the run directory if the killed run had not moved in its `result.json`.

Before it refines, a run checks every path it writes into the run directory. It stops, with or
without `--force`, if a file there is of no earlier run: a `refined.res` in a directory without
`result.json`, or a file with the name of an include copy and other content. It also stops if a
directory holds the name of a file it writes, or a file the name of a directory it writes. Move such files
or choose another run directory. An include with the name of a file the run writes, such as
`+refined.res`, is refused; rename the include file.

## Merging equivalent reflections

By default (`--merge engine`), the engine merges symmetry-equivalent observations with SHELXL's
weighted mean. The uncertainty of a merged intensity is the one propagated from the observations, or
the standard error of their mean if the equivalents scatter more than that.

With `--merge shelxl`, the engine takes SHELXL's own merged list instead, from a SHELXL run with no
cycles.

The log, `result.json` and `refined.cif` give $R_\mathrm{int}$ and $R_\mathrm{sigma}$ as SHELXL
prints them, and `n/a` for $R_\mathrm{int}$ of unique data.

## Reproducibility on GPUs

:::{important}
GPU runs are not bit-reproducible. In a protein with disorder the differences can put a shallow
hydrogen rotor (OH, CH₃) into another minimum.
:::

`--deterministic` (off by default, {doc}`../reference/settings`) makes repeated runs on the same GPU
and software identical, at some cost in run time with ML form factors. For several GPUs and batch
scripts, see {doc}`clusters`.

```{toctree}
:hidden:

engine/input
engine/outputs
```
