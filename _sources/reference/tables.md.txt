# Table formats

SHELXL reads a correction for each reflection. Olex2 reads a form factor for each atom and reflection.

| | `.fab` | `.tsc` / `.tscb` |
|---|---|---|
| Read by | SHELXL (`ABIN`), so ShelXle | Olex2 with NoSpherA2 |
| Written by | `formfactory fab`, `formfactory-shelxl` | `formfactory tsc` |
| Content | one complex number per reflection: $\Delta = F_\mathrm{ML} - F_\mathrm{IAM}$ of the cell | one complex form factor per reflection and atom |
| Thermal motion | at the coordinates and $U$ of `NAME.ins` | none; Olex2 applies it |
| Dispersion | none; SHELXL applies `DISP`, which `formfactory fab` completes at a wavelength SHELXL has no values for ({doc}`../formulations/structure-factors`) | none (`AD: FALSE`); Olex2 applies it |
| Units | electrons per cell (X-rays), Å (electrons) | the same, per atom |

## The .fab file for SHELXL

For each reflection $\mathbf{h}$, `NAME.fab` holds the complex term

$$
\Delta(\mathbf{h}) = F_\mathrm{ML}(\mathbf{h}) - F_\mathrm{IAM}(\mathbf{h})
$$ (eq-fab)

The term is the structure factor of the ML model minus that of spherical atoms. Both are computed at the coordinates, occupancies and displacement parameters of `NAME.ins` and summed over the unit cell. SHELXL adds its own spherical-atom structure factor, so the total is $F_\mathrm{ML}$.

The file has no header and one line per reflection, `h k l A B` in free format, with $A = \mathrm{Re}\,\Delta$ and $B = \mathrm{Im}\,\Delta$ to five decimals (first lines of the glycine test fixture):

```text
0 0 2 -2.76710 -0.00000
0 0 4 0.23260 0.00000
0 0 6 0.08702 0.00000
0 1 1 0.37429 0.00000
```

Each index of `NAME.hkl` is listed once. For a twin (`TWIN` on `HKLF 4` data), the indices of every twin component are listed too. SHELXL finds the symmetry equivalents itself.

### How the term is built

$F_\mathrm{IAM}$ uses the file's own `SFAC` cards, so that it cancels the spherical-atom structure factor that SHELXL adds back. Its coefficients come from:

- the card, when the card gives them;
- otherwise, the International Tables four-Gaussian X-ray fit (IT92) that SHELXL uses for an element given only by name.

SHELXL's built-in tables are X-ray ones at any wavelength, so electron data need the coefficients on every card. See {ref}`electron-sfac` for the card format and coefficients.

Neither half includes anomalous dispersion, because SHELXL applies its `DISP` values to the spherical model it adds.

Elements from Rb on are predicted with an effective core potential, and their core electrons are added to the ML form factor as a spherical term.

With plain `ABIN`, SHELXL uses the absolute scale in electrons per unit cell for X-rays and Å for electrons (the Mott–Bethe convention used by Peng).

### The ABIN card and the solvent mask

`formfactory fab` adds `ABIN` after `UNIT` if necessary. Leave both arguments blank.
SHELXL scales the correction by $k \exp(-8\pi^2 U \sin^2\theta/\lambda^2)$, where
$k$ and $U$ are the free variables specified by the optional arguments.
Plain `ABIN` gives $k=1$ and $U=0$ ([SHELXL manual](https://shelx.uni-goettingen.de/shelxl_html.php)).
formfactory rejects arguments to avoid rescaling the ML correction.

SHELXL reads one `.fab` per job, so a solvent mask from Olex2 or PLATON has to be combined with the ML term:

1. Rename the `NAME.fab` of the mask to `NAME.mask.fab` before the first call.
2. Every call then writes the sum of the mask and $\Delta$ to `NAME.fab`. When the mask does not list an index, the value of a symmetry mate is taken.

When you copy a project, keep `NAME.fab.json` with `NAME.fab`. If the record is missing
or the SHA-256 differs, formfactory stops to avoid counting the correction twice.

While `HFIX` cards name atoms that have no hydrogen yet, the call writes the mask alone (or zeros), because SHELXL adds those hydrogens during the run.

## The NAME.fab.json record

After each update, check the JSON file beside `NAME.fab` for the model, settings and changes since the previous update.

| Field | Contents |
|---|---|
| `formfactory` | the formfactory version |
| `sha256` | SHA-256 of the matching `NAME.fab` |
| `model.name`, `model.sha256`, `model.exported_with` | checkpoint filename and SHA-256, plus package versions used to export a `.ckpt` |
| `settings` | `radiation` (`xray` or `electron`), `partition`, `unit`, `charge`, `multiplicity`, and `fragment` when it is set ({doc}`settings`) |
| `ins` | the instructions the term was computed for, as written to `NAME.ins`; `damping` starts from these coordinates |
| `warnings` | the warnings about the model's domain printed by the call ({doc}`../guides/validity`); empty if none |
| `spherical_waters` | the number of waters without hydrogens, which scatter as spherical atoms ({doc}`../guides/validity`) |
| `since_last` | from the second call on, the comparison with the previous call (below) |

The fields of `since_last` are:

- `shift_A` and `atom`: the largest shift since the previous call, in Å, and the atom that moved;
- `n_shared` and `n_left_out`: the number of atoms in both geometries and in only one;
- `term_change`: the relative change of the term, without the mask;
- `r1_before` and `r1_after`;
- `verdict`, the end of the printed line: `converged`, `changing`, or why convergence is not judged (`not refined`, `other run` with what differs in `other_run`, `no term`, `no R1`; {doc}`../guides/shelxle`).

```json
{
 "formfactory": "0.1.0",
 "sha256": "<SHA-256 of NAME.fab>",
 "model": {"name": "<checkpoint file>", "sha256": "<SHA-256 of the checkpoint>"},
 "settings": {"radiation": "xray", "partition": "hirshfeld", "unit": "cell", "charge": 0,
              "multiplicity": 1},
 "ins": "<the instructions>",
 "since_last": {"shift_A": 0.0005, "atom": "H4", "verdict": "converged", "...": "..."}
}
```

## The .tsc and .tscb tables for Olex2

`formfactory tsc` writes the complete ML form factor of each atom, without thermal motion and anomalous dispersion (`AD: FALSE`); Olex2 applies both. Units are those of the `.fab`, per atom.

The table holds every index equivalent to one in the reflection list by point-group symmetry or Friedel's law (`SYMM: expanded`). With `--complete`, it holds the whole resolution sphere instead.

A text `.tsc` has five header lines followed by one line per reflection, `h k l` and then the form factor of each atom as `re,im` in the order of `SCATTERERS` (the glycine test fixture, data lines cut after two atoms):

```text
TITLE: glycine
SYMM: expanded
AD: FALSE
SCATTERERS: O1 O2 N3 H4 H5 H6 C7 H8 H9 C10
DATA:
0 -3 -4 2.85614060e+00,2.51646360e-02 2.86833808e+00,-1.87246244e-03 ...
0 -3 -3 3.82719885e+00,2.10394101e-02 3.86352054e+00,3.10326069e-03 ...
```

`formfactory tsc` writes a longer `TITLE` with the input file stem, the formfactory version, the model checkpoint with its SHA-256, the radiation and the settings `partition`, `unit`, `charge` and `multiplicity`:

```text
TITLE: NAME, formfactory 0.1.0, <checkpoint file> sha256 <64 hex digits>, xray, partition=hirshfeld, unit=cell, charge=0, multiplicity=1
```

The title of an electron table ends with ` (electron scattering factors, Angstrom)`.

:::{dropdown} Binary layout of `.tscb`
:icon: gear

A binary `.tscb` has the same content in NoSpherA2's little-endian layout:

| Block | Type | Contents |
|---|---|---|
| header | `int32` length, then bytes | the `TITLE`, `SYMM` and `AD` lines |
| atoms | `int32` length, then bytes | the space-separated atom labels |
| count | `int32` | the number of reflections |
| per reflection | 3 × `int32`, then `complex128` per atom | the indices, then the form factors |
:::
