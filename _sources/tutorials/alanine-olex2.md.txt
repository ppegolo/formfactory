# L-alanine in Olex2

Olex2 reads atomic form factors from a NoSpherA2 table. We'll refine the hydrogen
positions in L-alanine with spherical atoms and machine-learned (ML) form factors,
then compare the X–H distances with SHELXL and neutron results.

You'll need Olex2, {doc}`formfactory and the density model </installation>`, and
the two {ref}`alanine input files <tutorial-data>`. On the reference GPU, building
the five ML tables takes an estimated two minutes.

## Preparing the files

Copy the input files. If you already have the `alanine` directory from the SHELXL tutorial,
skip the copy command and work in that directory.

```console
$ cp -r formfactory/docs/tutorials_data/alanine alanine
$ cd alanine
```

Remove the `AFIX` constraints to free the hydrogen positions. Start both Olex2 runs
from the same coordinates.

```console
$ grep -vi '^AFIX' ALA.res > ALA_free.ins
$ for d in olex2_iam olex2_ml; do
>     mkdir $d
>     cp ALA_free.ins ALA.hkl $d
> done
```

The hydrogen records in `ALA_free.ins` retain their displacement constraints.

```text
H1    2    0.693872    0.067212    0.199275    11.00000   -1.50000
H2    2    0.765652    0.183289    0.207174    11.00000   -1.50000
H3    2    0.592388    0.147625    0.037874    11.00000   -1.50000
```

The last column encodes the isotropic displacement parameter $U_{\mathrm{iso}}$.
The value `-1.50000` sets it to $1.5\,U_{\mathrm{eq}}$ of the parent atom, where
$U_{\mathrm{eq}}$ is the equivalent isotropic displacement parameter. H4 uses a
factor of 1.2. Removing `AFIX` frees the hydrogen coordinates while retaining these
displacement constraints.

(olex2-console-script)=
## Running the refinements from the console

To reproduce the results without the GUI, use the
{download}`complete Olex2 console script <../../acceptance/olex2_loop.py>` from the
`formfactory` checkout. It drives `olex2c` and `formfactory tsc`, using the same fixed
weights and a maximum of 60 cycles for the spherical refinement and 20 cycles per
ML round. Set `OLEX2_DIR` to the absolute path of the Linux Olex2 installation
containing `olex2c`. Run these commands from `alanine/` with NumPy and Gemmi installed.

:::{warning}
Use dedicated output directories and keep the inputs outside them. The script
deletes each output directory before running.
:::

```console
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" ALA_free.ins ALA.hkl olex2_console_iam --cycles 60
$ python ../formfactory/docs/acceptance/olex2_loop.py "$OLEX2_DIR" ALA_free.ins ALA.hkl olex2_console_ml --ml --cycles 20 --rounds 8
```

Each directory contains `result.json` with the round history, the final `ALA_free.res`,
and the structure-factor listing `ALA_free.fcf`. With `--ml`, the script rebuilds the table
until the largest coordinate shift is below 0.001 Å or it reaches eight rounds.
For the GUI workflow, follow Steps 1–3.

## Step 1: a reference refinement with spherical atoms

In Olex2, open `olex2_iam/ALA_free.ins` with `ALA.hkl` as the reflection file.
Select `olex2.refine` as the refinement program, keep the weights fixed and refine
with spherical atoms until the refinement converges. Expect $R_1 = 2.62$ %.

## Step 2: writing the table of ML form factors

Generate the NoSpherA2 table at the starting coordinates.

```console
$ cd olex2_ml
$ formfactory tsc ALA_free.ins ALA.hkl ALA.tsc
wrote ALA.tsc (13 scatterers, 24.8 s)
```

:::{dropdown} What the table contains

The 13 scatterers are the atoms in the asymmetric unit.

```text
TITLE: ALA_free, formfactory 0.1.0, pet-rho-omol-nospin-l-v1.0.0.ckpt sha256 ..., xray, partition=hirshfeld, unit=cell, charge=0, multiplicity=1
SYMM: expanded
AD: FALSE
SCATTERERS: O1 O2 N1 H1 H2 H3 C1 H4 C2 H5 H6 H7 C3
DATA:
-12 -9 0 1.32496103e+00,7.20760251e-04 1.31488869e+00,-1.74986553e-03 ...
```

The `TITLE` identifies the input, software and density model. Each `DATA` row gives
$h,k,l$ followed by one complex value per atom in `SCATTERERS` order. Symmetry and
Friedel expansion give 16 966 rows ({doc}`/reference/tables`).
:::

## Step 3: refining with the table, in rounds

In Olex2, open `olex2_ml/ALA_free.ins` with the `ALA.hkl` in the same folder.
Keep the weights fixed, choose `ALA.tsc` as the NoSpherA2 source and refine
({doc}`/guides/olex2`).
Expect $R_1$ to fall from 2.62 % with spherical atoms to 2.15 %.

Some hydrogens moved by 0.15 Å, so the starting table is already out of date.
Rebuild it from `ALA_free.res` and refine again.

```console
$ formfactory tsc ALA_free.res ALA.hkl ALA.tsc
wrote ALA.tsc (13 scatterers, 22.4 s)
```

Reload the table and continue from the saved coordinates. Stop when the largest
shift between rounds is below 0.001 Å. Here $R_1$ reaches 1.95 % in round two
and settles at 1.97 % in round five. If we stopped at the lowest $R_1$, we'd
be using a table calculated for coordinates that were still changing.

For deposition, follow {doc}`/guides/deposition`.

## Comparing Olex2 with SHELXL

Use the neutron structure at 60 K (COD 7050084) to check the seven X–H bond lengths.
Pair the distances as in {doc}`alanine-shelxl` before calculating the root-mean-square
(rms) difference.

| Program | $R_1$ spherical (%) | $R_1$ ML (%) | X–H rms, spherical (mÅ) | X–H rms, ML (mÅ) |
|---|---|---|---|---|
| SHELXL | 2.62 | 1.96 | 129 | 9 |
| Olex2 | 2.62 | 1.97 | 129 | 17 |

The ML refinements agree to 0.01 percentage points in $R_1$. Both bring the X–H distances
closer to the neutron values, though SHELXL gives a smaller rms difference (9 mÅ versus
17 mÅ). SHELXL applies a fixed correction per reflection through `ABIN` ({doc}`/guides/shelxl`).
Olex2 reads a form factor for each atom and reflection.

```{figure} alanine-programs.svg
:width: 100%
:alt: R1 and X–H rms difference from neutron for SHELXL and Olex2, spherical and ML

$R_1$ (left) and root-mean-square difference of the X–H bond lengths from the neutron values (right) for the free-hydrogen refinements.
```

:::{dropdown} Reproducing the plot
:icon: code

Complete the free-hydrogen refinements in {doc}`alanine-shelxl`, including the weight update.
Save {download}`plot_alanine_programs.py <../../tutorials_figures/plot_alanine_programs.py>` in
`alanine/` with all four run directories. The script needs NumPy and Matplotlib. It reads
`ALA.cif` and `ALA.res` from `iam_free/` and `ml_free/`, and `ALA_free.cif` and
`ALA_free.res` from `olex2_iam/` and `olex2_ml/`. It writes `alanine-programs.png`.

Run the script from `alanine/`.

```console
$ python plot_alanine_programs.py
```

For the console runs, add `--console` to read `result.json` and `ALA_free.res` from
`olex2_console_iam/` and `olex2_console_ml/`.
:::
