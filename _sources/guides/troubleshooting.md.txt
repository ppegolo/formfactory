# Troubleshooting

Search for the first few words after the command name. In ShelXle, a single
`formfactory-shelxl:` error with no SHELXL output means the wrapper stopped before refinement.

## Setup and model problems

| Message starts with | What to do |
|---|---|
| `SHELXL not found` or `SHELXL PATH does not exist` | Run `formfactory configure --shelxl PATH` with the executable's full path. Check for an overriding `FORMFACTORY_SHELXL` ({doc}`/reference/settings`). |
| `SHELXL PATH is not executable` | On Linux or macOS, run `chmod +x PATH` ({doc}`/installation`). |
| `density model … is not downloaded yet` | Check `HF_HUB_OFFLINE`. Run `formfactory fetch-model` with downloads enabled. |
| `density model … cannot download` | On a connected machine, run `formfactory fetch-model --to DIR`. Copy the file over and run `formfactory configure --model /path/to/file.ckpt`. |
| `out of memory on the GPU` | Retry with `--device cpu`. For ShelXle, run `formfactory configure --device cpu`. |
| `interrupted` | Repeat the command. The wrapper leaves `NAME.ins` complete and exits with status 130. `tsc` only writes a complete table. |

For an unexpected Python error, set `FORMFACTORY_DEBUG=1` and rerun the command
to get a traceback. For ShelXle, set it in the environment that launches the program.

## Input errors

### Files and instructions

| Message or keyword | What to check |
|---|---|
| `NAME.ins not found` | To continue from a refined model, copy `NAME.res` to `NAME.ins`. |
| `cannot read the instruction` | Check the quoted line. For example, each atom's scattering-factor number must match an `SFAC` entry. |
| `unrecognized arguments` | Check `formfactory-shelxl --help`. SHELXL options start with a single dash. |
| `HKLF 5` or `NEUT` | Use plain SHELXL. Twinning with `TWIN` on `HKLF 4` data is supported. |
| `electron data need the scattering-factor coefficients` | Supply a {ref}`long-form SFAC card <electron-sfac>` for each element. |
| `NAME.fab was not written by formfactory` | The file doesn't match `NAME.fab.json`. Rename a solvent mask to `NAME.mask.fab` ({ref}`solvent-masks`). Otherwise move the old `.fab` aside before regenerating it. |
| `ABIN with free variables` | Use plain `ABIN`. Free variables would scale the ML correction too. |
| `EXTI and SWAT may not be used together` | Keep only one of these cards. |

### Structure settings

For `NAME.ins`, keep a single `NAME.formfactory.yaml` or `NAME.formfactory.yml`.
If the command warns that a file was ignored, check its base name. For an unknown
key, check the spelling against {doc}`/reference/settings`.

| Message or keyword | What to change |
|---|---|
| `unit=molecule` with disorder or bonds to symmetry copies | Use `unit: cell` for `PART` groups, molecules on special positions and molecules built from symmetry copies ({doc}`validity`). |
| `N electrons cannot have multiplicity M` | Check the charge and multiplicity against the electron count. For a fragment, include the hydrogen caps. |
| `shares atoms with another fragment` | Assign each atom to just one fragment. |
| `fragment atoms must not be disordered` | Include only `PART 0` atoms. |
| `the fragment is not one bonded molecule` | Choose a connected group. See {ref}`fragment-setting` for the bonding rules. |

## Olex2 tables

**`Olex2 moves the hydrogens of AFIX 33 groups`**

Olex2 changes the positions. Generate the table from the model saved after one refinement
cycle or remove the `AFIX` constraints.

**`Olex2 may pair the hydrogens of riding groups with each other's table columns`**

For `AFIX 137` and `AFIX 23`, rebuild the refinement table without `--no-olex2-labels`.
Use that option for deposition ({doc}`olex2`).

**`There is a problem with the cctbx: No module named 'six'`**

Olex2 was started from a shell with a Python virtual environment activated, such as the one
formfactory is installed in. The Python built into Olex2 then uses the packages of that
environment in place of its own. Start Olex2 from a shell without the environment (run
`deactivate` first) or from the desktop menu. The console script of {doc}`../tutorials/alanine-olex2`
leaves virtual environments out of the path it gives `olex2c`.

## When SHELXL stops

- SHELXL stops on an instruction line longer than 80 characters. Shorten the line.
- On a protein, SHELXL can stop with `** ARRAYS TOO SMALL - INCREASE -b **`. With `--rounds`, `formfactory-shelxl` repeats that run once with a `-b` 10 % above the parameter count SHELXL prints, and stops with an error if it runs out again. Without `--rounds`, give a larger `-b` on the command line ({doc}`shelxl`).

### `** BAD AFIX`

SHELXL rebuilds the connectivity from the current coordinates at every run. As the atoms move between rounds, an atom can come within bonding distance (the sum of the two covalent radii plus 0.5 Å) of the parent of a riding-hydrogen (`AFIX`) group. The parent then has more bonded neighbours than the group allows; with `AFIX 23`, for example, it must have exactly two. SHELXL then stops with:

```text
** BAD AFIX 23 CONNECTIVITY OR PART NUMBERS: CB_294^b BONDS TO CG_294^b CA_294 NH1_294^b
```

The message names the group and the atoms SHELXL bonded. To go on:

1. Add a `FREE` card for each pair of atoms that SHELXL bonded wrongly (here `FREE CB_294^b NH1_294^b`), anywhere between `UNIT` and `HKLF`.
2. Run again.

A spurious bond usually comes with a distorted geometry, so check the atoms named before going on. `BIND` adds a bond, and `CONN` sets the bonding radius and the largest number of bonds of an atom. formfactory does not edit the model, so these cards are added by hand.

## When the refinement does not converge

- **`not converged`** — In ShelXle, load the results and press F2 again.
  In a terminal, allow more `--rounds` ({doc}`shelxle`).
- **`not converged in N rounds`** — Compare the recent $R_1$ values. Waters and
  hydrogens can keep moving after $R_1$ levels off. To continue, copy `NAME.res`
  to `NAME.ins` and repeat the command ({doc}`shelxl`).
- **Hydrogens alternate between two positions** — Try `damping: 0.5` in
  `NAME.formfactory.yaml` ({doc}`/reference/settings`).

## Warnings about the model's domain

These warnings flag potential problems with the input or the density prediction. See {doc}`validity` for tested structures and model limitations.

### Open-shell elements in a cell

```text
the cell holds Fe; it is predicted as one system of charge 0 and the lowest spin its electron count allows, which an open-shell or charged centre is not. For such centres set unit=molecule, or fragment= for each centre, with charge and multiplicity in NAME.formfactory.yaml
```

When the molecules of the asymmetric unit differ in formula (solvent, counter-ions, a protein with its waters), the last sentence reads instead:

```text
For such centres set fragment= with each centre's charge and multiplicity in NAME.formfactory.yaml
```

The elements named are those of the structure among Sc to Cu, Y to Ag, La to Au and Ac to Lr, except zinc, cadmium and mercury, whose usual ions are closed-shell. The warning does not appear with `unit=molecule`, nor for a metal atom inside a `fragment`.

- For open-shell or charged complexes, predict each centre in its own charge and spin state, as described in {ref}`open-shell-metals`.
- For a closed-shell complex, ignore the warning.

### Scattering factors of the other radiation

```text
the SFAC card of C looks like an electron scattering factor (f = … at s = 0.3 Å⁻¹, against … for an X-ray one) but the radiation is xray
```

The coefficients on an explicit `SFAC` card fit the other radiation better than the one in use, judged at $s = 0.3$ Å$^{-1}$. Either the coefficients or the radiation is wrong. Correct the `SFAC` card, or set `radiation` in `NAME.formfactory.yaml` ({doc}`electron`).

### Charged cell with electrons

```text
the charge of the cell is not zero (+1 per asymmetric unit); the electron form factors of a charged cell diverge as 1/s^2 at low angle
```

With electron radiation, the charges of the molecules (`unit=molecule`) or of the fragments add up to a net charge of the cell. The electron form factors, obtained from the X-ray ones by the Mott–Bethe formula, diverge at low angle for a charged cell. Check the `charge` and `fragment` settings.

### Electron count of the prediction

```text
system 0 (Fe8H20N4O8, charge +0): predicted density is off by +5.000 e (threshold 0.96 e), projected anyway; check the formula and the hydrogens, and with unit=molecule the charge and multiplicity.
```

formfactory corrects the electron count and continues. It warns if the correction
exceeds the larger of 0.5 e and 0.3 % of the expected count.

Check for missing hydrogens, an incorrect charge or, with `unit=molecule`, an incorrect
multiplicity. Correct the model or settings and rerun.

### Element outside the model

```text
the density model was not trained on Po; it covers H to Bi
```

No form factors are written, and no setting changes this. The page on where the model applies lists the elements ({doc}`validity`).
