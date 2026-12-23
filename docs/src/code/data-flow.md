# Data flow

Table writers and both refinement engines share `form_factors` in `tables/factory.py`.

## From a structure to a table

```{mermaid}
flowchart TB
    f[".ins + .hkl, or an Olex2 CIF"] -->|"load"| e["Experiment<br/>Structure, Cell, Reflections"]
    c["checkpoint or name"] -->|"load_density_model"| m["DensityModel"]
    e --> p["form_factors: expansion_parts"]
    m --> p
    p -->|"parts_form_factors"| q["f(q): reflections x atoms"]
    q -->|"write_ml_tsc, write_tsc"| t[".tsc / .tscb"]
    q -->|"aspherical_term, write_fab"| b[".fab + ABIN card"]
```

`FormFactorBuild.ff` selects spherical atoms, an external table or a density prediction.
The defaults match `fab` and `tsc`. Each engine sets its own defaults in `form_factor_build(spec)`.

For ML form factors, follow the calculation through these functions.

| Function | Role | Equations |
|---|---|---|
| `expansion_parts` | Builds the disorder configurations, molecules or fragments passed to the model. | |
| `DensityModel.predict_systems` | `_project_charge` adjusts the auxiliary coefficients to give the correct electron count for each system. | {eq}`eq-rho`, {eq}`eq-charge` |
| `build_expansion` | The partition determines whether the result is a `HirshfeldExpansion` or an `RIExpansion`. | {eq}`eq-hirshfeld`, {eq}`eq-ri` |
| `parts_form_factors` | The function of `q` includes ECP cores and, for electrons, the Mott–Bethe conversion. | {eq}`eq-ff`, {eq}`eq-ecp`, {eq}`eq-mott-bethe` |

The public `expansion_form_factors` function uses the same calculation.

| Output | Function | How it is written | Equations |
|---|---|---|---|
| `.tsc`, `.tscb` | `write_ml_tsc` (`tables/tsc.py`) | expands the reflections to every symmetry image (`expand_hkl`) and evaluates `form_factors` on them; `write_tsc` writes it, streaming in blocks for `.tscb` | |
| `.fab` | `make_fab` (`shelxl/abin.py`) | computes the term with `aspherical_term` (`tables/fab.py`), writes it with `write_fab` and adds the `ABIN` card with `with_abin` | {eq}`eq-fc`, {eq}`eq-iam`, {eq}`eq-abin` |

For `.fab`, `StructureFactors.complex_fc` sums over atoms and symmetry images.
`aspherical_term` subtracts the spherical contribution. For X-rays, `with_computed_disp`
fills in missing `DISP` values at wavelengths outside SHELXL's tables.

## Running SHELXL

`formfactory-shelxl` calls `run_fab` and replaces its process with SHELXL. With `--rounds`,
SHELXL runs as a child so the wrapper can copy `.res` to `.ins` between rounds.
`make_fab` reads the previous `NAME.fab.json` to check convergence (`shelxl/convergence.py`).

## The engine

```{mermaid}
flowchart TB
    cmd["_cli.refine: _refine"] --> run["run_refinement"]
    run --> inp["load_inputs: check, DISP, RefinementProblem.of, merge"]
    inp --> har["har_loop (refine/minimise.py)"]
    har --> bf["form_factors"]
    bf --> en["Engine.refine"]
    en --> adv["advance: write_res, next geometry"]
    adv --> har
    har --> out["_write_outputs: refined.*, maps, result.json"]
```

`resolve_args` combines flags and settings into an `EngineSpec`. For kinematical refinement, it also applies options from `--config`.
For rejected inputs, check `refine/compatibility.py` for option conflicts and
`RefinementProblem.of` for unsupported model features.

The workflow keeps the original text (`Source`) for `DISP` edits and writing `.res`.
The numerical code works with the decoded `Structure`. See {ref}`sec-engine-theory`
for the objective.

## Dynamical refinement

```{mermaid}
flowchart TB
    cmd["_cli.refine: _dynamical"] --> run["run_dynamical"]
    run --> dat["read_ed_data: EDData"]
    dat --> mdl["DynamicalModel"]
    mdl --> ff["set_form_factors"]
    ff --> har["har_loop"]
    har --> cyc["_FoldRunner.refine_cycles"]
    cyc --> res["refined.res, result.json"]
```

`run_dynamical` uses the cell and wavelength from the diffraction data.
For ML scattering, it tabulates indices out to twice the beam cut-off and rebuilds
the table between rounds. `_FoldRunner` refines positions, displacement parameters
and thickness using the Bloch matrix in {eq}`eq-dyn-matrix`.

For a missing index, `IndexedTable` uses the complex conjugate of its Friedel mate
unless the table includes dispersion (`AD: TRUE`). The engine uses spherical atoms
only for a missing $F(000)$. Any other unresolved index raises `InputError`.
