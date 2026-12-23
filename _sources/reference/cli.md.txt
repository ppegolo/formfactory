# Command line

Use `formfactory COMMAND --help` for options or `formfactory-shelxl --help` for the SHELXL wrapper.

| Task | Command | Does |
|---|---|---|
| [ShelXle, SHELXL](#formfactory-shelxl) | `formfactory-shelxl NAME [SHELXL options]` | updates the aspherical term, then runs SHELXL with the same arguments |
| [ShelXle, SHELXL](#formfactory-fab) | `formfactory fab NAME` | writes `NAME.fab` and the `ABIN` card of `NAME.ins`: one update of the aspherical term |
| [Olex2](#formfactory-tsc) | `formfactory tsc STRUCTURE [HKL] OUT` | writes a NoSpherA2 table (`.tsc` or `.tscb`) |
| [Setup](#formfactory-configure) | `formfactory configure` | sets this machine's model, SHELXL and device ({doc}`settings`) |
| [Setup](#formfactory-fetch-model) | `formfactory fetch-model [NAME]` | downloads a density model |

The commands of the refinement engine, `formfactory refine ...`, have their own page, {doc}`engine-cli`.

## formfactory-shelxl

`formfactory-shelxl` takes the place of the SHELXL executable, so it can be called wherever `shelxl` is, for example by ShelXle. Each call does two things:

1. it writes `NAME.fab` and the `ABIN` card, as `formfactory fab NAME` does;
2. it runs SHELXL with the same arguments.

ShelXle calls it each time you press F2. To repeat the update and the SHELXL run from a terminal, use:

```console
$ formfactory-shelxl NAME --rounds 5
```

Two rules apply to the arguments:

- the structure settings come from `NAME.formfactory.yaml` only;
- every argument that starts with a single dash goes to SHELXL.

The {doc}`ShelXle guide </guides/shelxle>` shows how to set it up in ShelXle. It also describes `tools/shelxl_remote.py`, a stand-alone variant for a laptop that runs the update on another machine.

```{sphinx_argparse_cli}
:module: formfactory._cli.dropin
:func: _parser
:prog: formfactory-shelxl
:title:
:group_title_prefix:
:epilog:
```

## formfactory fab

For one update of the aspherical term for SHELXL, use:

```console
$ formfactory fab NAME
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: fab
:title:
:group_title_prefix:
:epilog:
```

## formfactory tsc

To write a NoSpherA2 table from a SHELX model with a separate reflection file, use the
command below. For an Olex2 CIF with embedded reflections, omit the `HKL` argument.

```console
$ formfactory tsc STRUCTURE HKL OUT
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: tsc
:title:
:group_title_prefix:
:epilog:
```

## formfactory configure

Run `formfactory configure` once to set up the machine and display the active settings. To use a local checkpoint, run

```console
$ formfactory configure --model FILE
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: configure
:title:
:group_title_prefix:
:epilog:
```

## formfactory fetch-model

To download the density model, use:

```console
$ formfactory fetch-model
```

```{sphinx_argparse_cli}
:module: _cli_parsers
:func: fetch_model
:title:
:group_title_prefix:
:epilog:
```
