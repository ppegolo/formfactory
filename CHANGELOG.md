# Changelog

## Unreleased

- A `DensityModel` loaded in double precision takes the cell and the positions in double
  precision; they were rounded to single precision before. `DensityModel.dtype` gives the
  precision of a model. Single-precision results are unchanged.

## 0.1.0

First public release.

- `formfactory-shelxl` stands in for the SHELXL executable, in ShelXle or in a terminal. It writes
  the aspherical term of the density model `pet-rho-omol-l` to `NAME.fab`, which SHELXL reads
  through `ABIN`, and then runs SHELXL. With `--rounds N` it repeats the two until the refinement
  converges.
- `formfactory fab` writes the aspherical term alone, and `formfactory tsc` writes a NoSpherA2
  table for Olex2. Both give X-ray and electron form factors.
- `formfactory configure` sets up a machine: it finds SHELXL, downloads the density model and
  writes the settings file. `formfactory fetch-model` downloads a model alone.
- The settings of a structure (`radiation`, `partition`, `unit`, `charge`, `multiplicity`,
  `fragment`, `damping`) are read from `NAME.formfactory.yaml` beside the structure file.
- The Python interface gives the same results as arrays: `load`, `load_density_model`,
  `expansion_form_factors`, `iam_form_factors`, `aspherical_term`, `StructureFactors` and the
  writers `make_fab`, `write_fab`, `write_tsc`, `write_ml_tsc`. `example_data("alanine")` gives
  the folder of an L-alanine data set shipped with the package, on which the Python examples run.
- Experimental, with commands and options that may change: `formfactory refine`, a least-squares
  engine for kinematical refinement and a Bloch-wave refinement for dynamical electron
  diffraction, with `prepare`, `report` and `map`.
