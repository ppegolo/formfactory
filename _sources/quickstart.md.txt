# Quickstart

Refine L-alanine with machine-learned (ML) form factors in a few minutes.
First, {doc}`install formfactory <installation>`, run `formfactory configure` and make sure
you have SHELXL (with or without ShelXle) or Olex2.

## Get the example files

The package includes the starting model (`ALA.res`) and measured intensities (`ALA.hkl`).
In an empty working directory, run this Python snippet.

```python
import shutil
import formfactory

data = formfactory.example_data("alanine")
shutil.copy(data / "ALA.res", "ALA.ins")
shutil.copy(data / "ALA.hkl", "ALA.hkl")
```

## Refine L-alanine

::::{tab-set}
:sync-group: program

:::{tab-item} SHELXL
:sync: shelxl

Run this in the directory containing `ALA.ins` and `ALA.hkl`.

```console
$ formfactory-shelxl ALA --rounds 10
...
formfactory-shelxl: converged in round 3 of 10: ALA.res is refined with the term in ALA.fab
```

`formfactory-shelxl` updates the aspherical correction before each SHELXL run. It stops at
convergence or after ten rounds. Here the refined model is in `ALA.res` after three rounds.
SHELXL warns that the input appears merged. With the bundled reflections, the
refinement can proceed and the generated CIF has gaps in its data-collection statistics.
See {doc}`guides/shelxl` to compare with spherical atoms or generate the correction separately.
:::

:::{tab-item} ShelXle
:sync: shelxle

Copy the `formfactory-shelxl` path printed by `formfactory configure`.
In ShelXle, open the SHELX menu and choose "Specify SHELXL runtime options".
Paste the path into "Full path to executable". Leave "Commandline options" unchanged.

Open `ALA.ins` and press F2. Look for a `formfactory-shelxl: aspherical term`
message for 13 atoms and 2404 reflections before the SHELXL output.

Click "Load refinement results" and press F2 again. Repeat until you see `converged`.
See {doc}`guides/shelxle` for the full setup.
:::

:::{tab-item} Olex2
:sync: olex2

`formfactory tsc` writes the form factors of each atom at each reflection as a NoSpherA2 table:

```console
$ formfactory tsc ALA.ins ALA.hkl ALA.tsc
formfactory tsc: columns exchanged as Olex2 pairs the riding hydrogens (AFIX 137 on N1: H1 H2 H3; AFIX 137 on C2: H5 H6 H7)
wrote ALA.tsc (13 scatterers, 4.7 s)
```

The message about riding hydrogens is expected for alanine ({doc}`guides/olex2`).
Open `ALA.ins` in Olex2, select `ALA.tsc` as the NoSpherA2 source and refine.

Once Olex2 saves `ALA.res`, regenerate the table from the **refined** coordinates.

```console
$ formfactory tsc ALA.res ALA.hkl ALA.tsc
```

Refine again with the updated table. Repeat until the coordinates stop changing.
:::
::::

## Why repeat the refinement?

As the atoms move, the predicted density changes. Each round updates the form factors
at the new coordinates ({doc}`concepts`). SHELXL and ShelXle use a correction in `ALA.fab`,
while Olex2 reads individual atomic form factors from `ALA.tsc`.

In the alanine run, the correction changes by only 0.5 % after the second
round and $R_1$ stays at 2.50 %. Both changes meet the convergence criteria,
so SHELXL runs once more with the updated correction. The final $R_1$ is 2.51 %.

To see how the refined hydrogen positions compare with neutron measurements,
follow the alanine tutorial for
{doc}`SHELXL and ShelXle <tutorials/alanine-shelxl>` or {doc}`Olex2 <tutorials/alanine-olex2>`.

:::{warning}
SHELXL treats the aspherical term as fixed when it calculates standard uncertainties, so they
are approximate. See {doc}`guides/deposition` before depositing a structure.
:::
