# Combinations of options

Choose a refinement program and a source of form factors. IAM stands for the {doc}`independent atom model </concepts>`.

| Form factors | Refined by | Command | Use it for |
|---|---|---|---|
| ML | SHELXL or ShelXle | `formfactory-shelxl`, `formfactory fab` | refinements to deposit: SHELXL refines with the ML term added through `ABIN` ({doc}`/guides/shelxl`) |
| ML | Olex2 | `formfactory tsc` | refinements to deposit from Olex2, with a NoSpherA2 table ({doc}`/guides/olex2`) |
| spherical atoms (--ff iam) | the engine | `formfactory refine kinematical` | the spherical-atom reference on the same data and weights |
| ML form factors (--ff ml) | the engine | `formfactory refine kinematical` | Hirshfeld atom refinement, with the density predicted again after each round; with `--exact`, a refinement that also differentiates through the density model ({doc}`/guides/engine`) |
| an external table (--ff table) | the engine | `formfactory refine kinematical` | a refinement with the form factors of another program's `.tsc` or `.tscb` |
| any of the three | the engine | `formfactory refine dynamical` | 3D electron diffraction with multiple scattering; `--ff table` takes an electron `.tsc` ({doc}`/guides/dynamical`) |

The tables below list conflicts detected before the calculation starts.
Some checks require the actual data or form factors ({ref}`later-checks`).

## `formfactory refine kinematical`

| Combination | Message |
|---|---|
| the exact density response (--exact) with spherical atoms or an external table | --exact needs --ff ml |
| a fragment predicted on its own (--fragment) with --exact | --exact does not support --fragment |
| --fragment with --ff iam or --ff table | --fragment needs --ff ml |
| --fragment with molecules predicted in isolation (--unit molecule) | --fragment needs --unit cell |
| --ff table without --table | --ff table needs --table |
| --unit molecule with --ff iam or --ff table | --unit molecule needs --ff ml |
| several processes (--distributed) with --exact | --distributed does not support --exact |
| --distributed with --unit molecule | --distributed does not support --unit molecule |
| --distributed with a random free set (--free-fraction) | --distributed does not support --free-fraction |
| --distributed with a deposited free set (--free-file) | --distributed does not support --free-file |
| a .fab with formfactory's ML term (--fab, its .fab.json beside it) with --ff ml or --ff table | --fab names a .fab with formfactory's ML term (a .fab.json beside it), which ML or tabulated form factors would count twice; refine with --ff iam, or give the solvent mask alone |
| an ABIN card without a .fab | the input has an ABIN card: pass --fab FILE with its .fab, or remove the card |
| diffuse solvent (SWAT, or --solvent swat) with extinction (EXTI) | EXTI and SWAT may not be used together |
| a twin (TWIN) with `EXTI` | EXTI with TWIN is not implemented |
| --unit molecule with disorder (PART) | unit=molecule does not handle disorder (PART); use unit=cell |
| --exact with `TWIN` | the exact density response with TWIN |

A `.fab` counts as one with formfactory's ML term only when two conditions hold:

- the `NAME.fab.json` that `formfactory fab` wrote lies beside it;
- that record names the file's SHA-256.

Any other `.fab` is taken as a solvent mask. With ML or tabulated form factors, a warning is printed.

The other features of a run go with all of the above:

- electron radiation;
- several Hirshfeld atom refinement (HAR) rounds (--har-iterations);
- dense steps on the disorder subspace (--disorder-steps on a model with PART);
- restraints of well-ordered atoms released (--release-ordered);
- free hydrogens of ordered atoms (--free-h ordered), or all free hydrogens (--free-h all);
- SHELXL's merge (--merge shelxl);
- an external .fab added to F_c (--fab, or a solvent mask with the input);
- an ABIN card with its `.fab`;
- rigid groups (AFIX m6, m9).

## `formfactory refine dynamical`

| Combination | Message |
|---|---|
| no --ff | --ff is required: iam (spherical atoms), ml (ML Hirshfeld, --model) or table (an electron .tsc, --table) |
| --ff table without --table | --ff table needs --table |
| --jana-m90 without --jana-m42 | --jana-m90 needs --jana-m42 |
| --jana-blocks without --jana-m42 | --jana-blocks needs --jana-m42 |
| `--ff ml` with --fragment and --unit molecule | fragment needs unit=cell |
| `--ff ml` with --unit molecule and disorder (PART) | unit=molecule does not handle disorder (PART); use unit=cell |

Several HAR rounds, K-fold cross-validation (--folds) and --distributed go with all of these.

Dynamical refinement rejects `TWIN`, `BASF`, `SWAT`, `EXTI`, `ABIN` or rigid groups. A model with any of them stops with one message that lists them.

## `formfactory fab`, `formfactory-shelxl` and `formfactory tsc`

| Combination | Message |
|---|---|
| `fragment` with `unit: molecule` | fragment needs unit=cell |
| `unit: molecule` with disorder (PART) | unit=molecule does not handle disorder (PART); use unit=cell |
| `SWAT` with `EXTI` (`formfactory fab` and `formfactory-shelxl`) | EXTI and SWAT may not be used together |

`formfactory fab` and `formfactory-shelxl` also stop on:

- `HKLF 5` data;
- `NEUT`;
- a missing `UNIT`;
- an `ABIN` card with free variables;
- a `NAME.fab` that formfactory did not write;
- electron data whose `SFAC` cards lack electron scattering factors.

The {doc}`troubleshooting guide </guides/troubleshooting>` gives the fix for each. All three commands stop on `HKLF` with a transformation matrix.

(later-checks)=
## Checks made later in the run

These problems can only be seen once the run has read the data or started to build the model, so the run stops at that point with a message.

When the data are read:

- an X-ray model without `DISP` for an element SHELXL gives no value for;
- more folds than symmetry-unique reflections;
- in dynamical refinement, a data file without a `--jana-blocks` name, several crystals without `--jana-blocks`, or an `.m90` that matches no reflection.

When the refinement is set up:

- a card the engine does not implement;
- `TWIN` with other than two components or without `BASF`;
- a reflection missing from a `.fab`;
- the free set of the `.hkl` (batch −1) with `--distributed`;
- a `CELL` wavelength too long for the resolution of the data;
- in dynamical refinement, `--g-max-refine` above `--g-max`, or a selection of reflections that leaves none with $I > 3\sigma(I)$;
- in dynamical refinement with `--folds`, a fold that holds out reflections of a frame scale whose work reflections include none with a positive observed amplitude and a non-zero weight.

When the form factors are built:

- an index missing from both the table and its Friedel mate (with `AD: TRUE`, the index itself must be present). Only a missing $F(000)$ can be calculated from spherical atoms.
- `MERG 3` with a table that holds its own dispersion (`AD: TRUE`), whose $f''$ the Friedel mean cannot separate from the rest of the form factors;
- a fragment atom that is missing, not unique, disordered or not bonded to the others;
- fragments that share an atom;
- a molecule bonded to a symmetry copy of the asymmetric unit;
- a charge and multiplicity that do not fit the electron count;
- `unit: molecule` on more than one process;
- an element outside the {doc}`density model’s training set </guides/validity>`.
