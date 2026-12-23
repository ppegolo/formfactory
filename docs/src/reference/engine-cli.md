# Engine command line

The experimental `formfactory refine` commands run the built-in engine. See the guides to {doc}`kinematical </guides/engine>` and {doc}`dynamical refinement </guides/dynamical>`.

| Command | Does |
|---|---|
| [`formfactory refine kinematical INS [HKL] OUT`](#formfactory-refine-kinematical) | refines a SHELX model in the engine, with spherical, ML or tabulated form factors |
| [`formfactory refine dynamical INS DATA OUT`](#formfactory-refine-dynamical) | refines against dynamical 3D electron-diffraction data |
| [`formfactory refine prepare cif CIF OUT`](#formfactory-refine-prepare-cif) | prepares a CIF and its reflections for the engine |
| [`formfactory refine report RUN...`](#formfactory-refine-report) | writes a Markdown report of one or more run directories |
| [`formfactory refine map RUN`](#formfactory-refine-map) | writes a map and its peak list from the coefficients of a run |

The same information is printed by `formfactory refine COMMAND --help`. A few points hold for both `refine kinematical` and `refine dynamical`:

- The model, device and structure settings come from the same sources as for the table commands; {doc}`settings` gives the order.
- With `--json`, the command prints the summary of `result.json` on standard output and the log lines on standard error.

`refine kinematical` also reads its options from a TOML file given with `--config`.

## formfactory refine kinematical

To refine a SHELX model in the engine, use:

```console
$ formfactory refine kinematical INS HKL OUT
```

By default, the form factors are ML Hirshfeld ones (`--ff ml`). They are rebuilt from the refined model in rounds, until the test chosen with `--convergence` is met.

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: refine_kinematical
:title:
:group_title_prefix:
:epilog:
```

## formfactory refine dynamical

To refine against 3D electron-diffraction data integrated by PETS2 or CrysAlisPro, use:

```console
$ formfactory refine dynamical INS DATA OUT
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: refine_dynamical
:title:
:group_title_prefix:
:epilog:
```

## formfactory refine prepare cif

To write `OUT/m.ins` and `OUT/m.hkl` from a CIF and its reflections, use the command below.
It calls SHELXL unless formfactory can compute the X-ray dispersion values directly. See
{ref}`engine-refine` for the alternatives if you already have SHELX inputs.

```console
$ formfactory refine prepare cif CIF OUT
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: refine_prepare_cif
:title:
:group_title_prefix:
:epilog:
```

## formfactory refine report

:::{admonition} Experimental
`formfactory refine report` is tested for consistency with the rest of the package only, and logs a warning when it is used.
:::

To write the report of a run directory, use:

```console
$ formfactory refine report RUN
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: refine_report
:title:
:group_title_prefix:
:epilog:
```

## formfactory refine map

To write a difference map and its peak list, use:

```console
$ formfactory refine map RUN --kind difference
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: refine_map
:title:
:group_title_prefix:
:epilog:
```
