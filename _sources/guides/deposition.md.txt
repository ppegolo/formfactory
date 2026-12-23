# Deposition

Include the scattering model with the CIF so others can reproduce your refinement.

## What to deposit

For SHELXL, submit both files from the final run.

- **`NAME.cif`** — The [SHELXL manual](https://shelx.uni-goettingen.de/shelxl_html.php)
  describes how `ACTA` embeds the model, reflections and `.fab` correction.
- **`NAME.fab.json`** — Attach this as supplementary material. It records the software,
  model and settings. The `sha256` field identifies the matching `.fab` ({doc}`../reference/tables`).

:::{warning}
Do not add `NOHKL` to `ACTA`: it switches the embedding off.
:::

For an Olex2 refinement, deposit the `.tsc` or `.tscb` table with the CIF. Write the table again with
`--no-olex2-labels` first, so other programs can match the columns to their atoms by label. See {doc}`olex2`
for the command. The `TITLE` line of the table gives the formfactory version,
the model checkpoint and its SHA-256, the radiation and the settings ({doc}`../reference/tables`).

## What to write in the CIF

In the experimental section and in `_refine_special_details`, state the formfactory version and the
density model. For the model, give:

- the checkpoint filename and model version, for example `pet-rho-omol-nospin-l-v1.0.0.ckpt`
  from `--model pet-rho-omol-l:1.0.0`;
- its SHA-256. `formfactory fetch-model` prints it, and it is also recorded as `model.sha256` in
  `NAME.fab.json` and in the `TITLE` line of the `.tsc`.

`NAME.fab.json` also records the versions of metatrain, torch and metatomic-torch that exported the
checkpoint (`model.exported_with`).

SHELXL fills the CIF as for a spherical refinement. `_atom_type_scat_source` names the
*International Tables* even when long-form `SFAC` cards give other coefficients, and for electron
data `_diffrn_radiation_type` is left as `?`. Correct both: give the radiation, and the source of
the spherical coefficients with the density model added to them.

Then describe how the form factors entered the refinement:

- For SHELXL, add that the aspherical term $F_\mathrm{ML} - F_\mathrm{IAM}$ entered the refinement
  through `ABIN`, with the radiation, partition and unit settings of `NAME.fab.json`. If the `.fab`
  also holds a solvent mask, name the program that computed it ({ref}`solvent-masks` explains how a
  mask is combined with the term).
- For Olex2, add that the form factors came from NoSpherA2 with the deposited table.

## Standard uncertainties

The CIF reports standard uncertainties (estimated standard deviations, or esds) from the
program’s least-squares model.

- SHELXL builds the normal matrix from the derivatives of the spherical model, so the esds
  of a refinement with a `.fab` are approximate, although the refined model ends close to
  the aspherical solution (the {doc}`shelxl` guide shows how close). The engine includes the derivatives of the
  aspherical model when computing esds with `--exact` ({doc}`engine`).
- In Olex2, NoSpherA2 refines with the aspherical form factors in Olex2's own least squares. The esds
  come from the aspherical model, with the form factors held at the geometry the table was computed
  for.

## checkCIF alerts

checkCIF interprets `ABIN` as a solvent contribution. In the validation response,
explain what the file contains and whether you also used a solvent mask.

| Alert | Status | Answer |
|---|---|---|
| PLAT609 | expected | the `.fab` read by `ABIN` holds the aspherical term $F_\mathrm{ML} - F_\mathrm{IAM}$, not a solvent contribution from PLATON SQUEEZE or the Olex2 mask (or both, when a mask was added) |
| PLAT824 | does not apply | it reports a non-zero U on the `ABIN` card, and formfactory writes `ABIN` without arguments |

## Precedent in the PDB

Aspherical protein refinements are already in the PDB. Rubredoxin from *Pyrococcus abyssi* at 0.43 Å
resolution was deposited twice against the same data:

- refined with the transferable aspherical atom model (TAAM) in BUSTER, as
  [30OH](https://www.rcsb.org/structure/30OH);
- refined with the independent atom model, as [30OR](https://www.rcsb.org/structure/30OR).
