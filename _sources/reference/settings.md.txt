# Settings

Use `formfactory configure` for machine settings and `NAME.formfactory.yaml`
for a particular structure. Sources are listed from highest to lowest priority.

| Setting | Sources |
|---|---|
| Machine (`model`, `shelxl`, `device`) | Command-line flag → environment variable → `config.toml` → default |
| Structure (radiation, partition, charge and related choices) | Engine flag → `NAME.formfactory.yaml` → default |

Only `refine kinematical` supports `--config`. Options in that TOML file take
precedence over YAML and machine settings. Explicit command-line flags override them.

To check a run, look for non-default values and their sources in the output of
`formfactory fab`. The settings that affect the correction are also in `NAME.fab.json`.

## Machine settings and the settings file

| Key | Default | Flag | Environment | Meaning |
|---|---|---|---|---|
| `model` | `pet-rho-omol-l` | `--model` | `FORMFACTORY_MODEL` | density model: a name or a checkpoint file (`.ckpt`, or an exported `.pt`) |
| `shelxl` | `shelxl` on the path | `--shelxl` (`configure`) | `FORMFACTORY_SHELXL` | the real SHELXL executable |
| `device` | `auto` | `--device` | `FORMFACTORY_DEVICE` | PyTorch device. `auto` uses CUDA if available and the CPU otherwise. Other options are `cpu`, `cuda`, `cuda:N` or `mps` |

The settings file is `formfactory/config.toml` in the user configuration directory:

- `~/.config` on Linux;
- `~/Library/Application Support` on macOS;
- `%APPDATA%` on Windows.

Set `FORMFACTORY_CONFIG` to use a different file ({doc}`environment`).
`formfactory-shelxl --configure` is equivalent to `formfactory configure`.
The {doc}`remote wrapper </guides/shelxle>` also stores its settings here.

Use one `key = value` per line with JSON syntax for the value. Unknown keys cause an error.

```toml
model = "pet-rho-omol-l"
device = "cuda:0"
```

For reproducible GPU runs, use `--deterministic` ({doc}`/guides/engine`).
This option is off by default. You can't set it in `config.toml`, the structure YAML
file or an environment variable.

## Structure settings and their file

Place `NAME.formfactory.yaml` beside `NAME.ins`, `NAME.res` or `NAME.cif`. For example, to use the RI partition for electron diffraction and damp the SHELXL updates, write

```yaml
partition: ri
radiation: electron
damping: 0.5
```

| Key | Values | Default | Meaning |
|---|---|---|---|
| `radiation` | `auto`, `xray`, `electron` | `auto` | `auto` is electrons for a `CELL` wavelength below 0.1 Å; `xray` or `electron` set the radiation of the spherical atoms, the tables and the dispersion as well as of the ML term, whatever the wavelength |
| `partition` | `hirshfeld`, `ri` | `hirshfeld` | atomic partition of the density |
| `unit` | `cell`, `molecule` | `cell` | predict the periodic cell, or each molecule in isolation |
| `charge` | integer | 0 | with `unit=molecule`: net charge of each molecule; ignored with `unit=cell`, where the cell is predicted neutral |
| `multiplicity` | integer, at least 1 | 1 | with `unit=molecule`: 2S + 1 of each molecule |
| `fragment` | a list of fragments, each with `atoms`, `charge` and `multiplicity` | none | with `unit=cell`: predict these atoms on their own as one molecule of that charge and 2S + 1, and take their form factors from it ({ref}`fragment-setting`) |
| `damping` | number in (0, 1] | 1 | move the atoms only this fraction of the way between two updates of the aspherical term; `formfactory fab` and `formfactory-shelxl` only |

All keys are optional. The extension `.yml` also works. A file with no matching structure
triggers a warning. Unknown keys and invalid values stop the command.

- `fab`, `tsc` and `formfactory-shelxl` read structure settings only from YAML.
- `tsc` and `refine kinematical` ignore `damping`. `refine dynamical` ignores both
  `damping` and `radiation`. Unsupported flags and `--config` entries raise errors.
- With `--ff iam` or `--ff table`, YAML values for `partition`, `unit`, `charge`,
  `multiplicity` and `fragment` have no effect. Explicit flags still undergo compatibility
  checks. For example, `--unit molecule --ff iam` fails.

(fragment-setting)=
### A fragment with its own charge and spin

:::{admonition} Experimental
We have tested `fragment` only for consistency with the rest of the package. Expect a warning when you use it.
:::

A single spin multiplicity for the cell can't describe a local spin on a metal centre.
Use `fragment` to predict the centre separately with its own charge and multiplicity.
Other atoms keep their cell form factors. This follows the capped-fragment approach
of fragHAR [{ref}`42 <ref-bergmann2020>`].

For example, include an iron atom and its neighbours within two bonds.

```yaml
fragment:
  - atoms: [FE_54~2]
    charge: -1
    multiplicity: 6
```

A fragment has three entries:

- `atoms` is a list of atoms, each given by its label (`FE`) or, when the label occurs in several residues, by label and residue number as SHELX names it (`FE_54`). A `~N` after an atom adds the atoms within N bonds of it (`FE_54~2`).
- `charge` is the net charge of the fragment with its hydrogen caps.
- `multiplicity` is 2S + 1, for example 6 for high-spin iron(III).

A fragment must be a single connected group of ordered atoms (`PART 0`). Two atoms
count as bonded if their separation is less than the sum of their covalent radii
plus 0.4 Å. The search follows bonds between non-hydrogen atoms and includes any
hydrogens attached to the selected atoms.

For each cut bond X–Y, formfactory places a hydrogen cap along the bond.
If X is inside the fragment and Y is outside, the cap distance from X is
$d_{XY}(r_X+r_H)/(r_X+r_Y)$, where $r$ denotes a covalent radius.

- a C–C bond of 1.53 Å gives a C–H cap at 1.08 Å;
- a Cys S–C bond of 1.81 Å gives an S–H cap at 1.36 Å.

Check the charge and multiplicity against the electron count **including the caps**.
Fragments cannot overlap. The `fragment` option is incompatible with `unit=molecule`
and `--exact`.

For multiple fragments, repeat `--fragment ATOMS:CHARGE:MULTIPLICITY`, for example
`--fragment A:0:1 --fragment B:0:6`. You can also use this compact notation in YAML.
The fragment definitions appear in `NAME.fab.json`, the `.tsc` title and `result.json`.

## Defaults

| Choice | Default | Changed with |
|---|---|---|
| Density model | Latest `pet-rho-omol-l`, downloaded on first use | Pin a version with `--model pet-rho-omol-l:1.0.0` or specify a checkpoint path ({ref}`install-model`) |
| SHELXL | Configured path or `shelxl` on the search path | `formfactory configure --shelxl PATH` |
| Charge and spin | Neutral cell with the lowest allowed spin | `unit=molecule` with `charge` and `multiplicity`, or `fragment` ({doc}`/guides/validity`) |
| Precision | Single for density and refinement, double for ML form factors | `--precision` for the engine |
| HAR rounds | One SHELXL run per call. Up to six ML rounds in the kinematical engine, twelve with `--exact` | `--rounds N` for SHELXL. For the engine, see {doc}`/guides/engine` |
| Resolution sphere | Complete for inputs with an Olex2 solvent mask | `formfactory tsc --complete` for other inputs ({doc}`/guides/olex2`) |

During setup, `formfactory configure` searches for `shelxl` or `shelxl64` on the
search path, beside `shelxle` and in standard installation directories.

## Using the settings in Python

To include `structure.formfactory.yaml` in a Python calculation, pass the structure
path to {py:meth}`formfactory.Settings.resolve`. Keyword arguments override file
settings, just like command-line flags.

```python
import formfactory

settings = formfactory.Settings.resolve("structure.ins", device="cpu")
formfactory.make_fab("structure.ins", settings=settings)
```

With `settings=None`, even `make_fab` uses `Settings.resolve()` without a path.
Only machine settings and defaults apply. With `radiation="auto"`, the wavelength
on the `CELL` card determines the radiation.
