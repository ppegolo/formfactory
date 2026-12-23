# Olex2

Olex2 reads machine-learned (ML) form factors from a `.tsc` file through NoSpherA2.

## Writing the table

Generate the table from your SHELX model and reflections.

```console
$ formfactory tsc structure.ins structure.hkl structure.tsc
```

If your Olex2 CIF contains both, use it directly.

```console
$ formfactory tsc structure.cif structure.tsc
```

You can also use a refined `.res` as input. For binary output, use the extension `.tscb`.

In Olex2, select the table as the NoSpherA2 source and refine. If the atoms
move appreciably, the form factors you calculated at the starting geometry
may already be out of date. Save the refined model and use it to rebuild the
table before the next round.

```console
$ formfactory tsc structure.res structure.hkl structure.tsc
```

Repeat until the coordinates stop changing.

## Riding hydrogens

Olex2 reorders riding hydrogens in CH₂, CH₃ and NH₃ groups during the first refinement
but matches table columns by label. Two hydrogens can therefore get each other's form
factors. In our tests this changed $F_c^2$ by up to 12 % (Olex2 2026.09.02 and the
1.5-alpha build of 17 November 2026).

For `AFIX 137` and `AFIX 23`, `formfactory tsc` swaps the affected columns to match
the Olex2 order. The message identifies the groups.

```text
formfactory tsc: columns exchanged as Olex2 pairs the riding hydrogens (AFIX 137 on N1: H1 H2 H3; AFIX 137 on C2: H5 H6 H7)
```

Models saved by Olex2 already have the correct order. For other models, the table
title lists the exchanged labels. The built-in engine uses that list to restore the
original assignments, so you can reuse the same table.

```console
$ formfactory refine kinematical structure.ins structure.hkl runs/table --ff table --table structure.tsc
```

For the hydrogens of `AFIX 33` groups, relabelling cannot help, because Olex2 moves them, and the command warns. For such groups, either free the hydrogens as described below, or:

1. load the file in Olex2;
2. run one spherical refinement cycle and save the file;
3. write the table from the saved file.

:::{warning}
Use the default column order for Olex2 refinement. For {doc}`deposition`, regenerate
the table from the refined coordinates with `--no-olex2-labels` so each column matches
its atom label in other programs. Submit this table with the CIF.
:::

```console
$ formfactory tsc structure.res structure.hkl deposit.tsc --no-olex2-labels
```

## Refining hydrogens freely

Remove the hydrogen `AFIX` constraints before generating the table. The following
example assumes every `AFIX` card controls a riding hydrogen. If your model also
contains rigid groups, preserve their cards.

```console
$ grep -vi '^AFIX' structure.res > structure_free.ins
$ formfactory tsc structure_free.ins structure.hkl structure.tsc
```

The {doc}`/tutorials/alanine-olex2` tutorial does this for L-alanine and compares the X–H bond lengths with neutron values.

## Options

The options used most often are:

- `--complete`, to fill the whole resolution sphere for any input;
- `--device cpu`, to predict the density on the CPU;
- `--distributed` (experimental), to split the atoms over several GPUs under `torchrun`, as described in {doc}`clusters`. For a protein, the table takes minutes on a GPU and more on a CPU.

`NAME.formfactory.yaml` beside the structure file sets the radiation, partition and molecular unit, as for SHELXL ({doc}`../reference/settings`). The command-line reference lists all options ({doc}`../reference/cli`).

## What the table contains

The table includes point-group equivalents and Friedel mates of the measured
reflections. With `TWIN`, it also includes the indices of each twin component.

The `TITLE` line records how the table was made: the structure, the formfactory version, the model checkpoint with its SHA-256, the radiation and the partition and unit settings:

```text
TITLE: structure, formfactory 0.1.0, <checkpoint file> sha256 <64 hex digits>, xray, partition=hirshfeld, unit=cell, charge=0, multiplicity=1
```

For an Olex2 solvent mask, the table must cover the entire resolution sphere,
including unmeasured reflections. `formfactory tsc` reports when it expands the table
for either of these inputs.

- An Olex2 CIF with mask voids (`_smtbx_masks_void_nr`) or an embedded mask (`_shelx_fab_file`).
- An `.ins` file with a matching `structure.fab` or `structure.mask.fab` in the same directory.
