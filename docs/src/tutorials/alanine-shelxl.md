# L-alanine in SHELXL and ShelXle

How close can X-ray refinement get to the hydrogen positions measured by neutron diffraction?
We'll compare spherical atoms and machine-learned (ML) form factors, first with riding
hydrogens and then with freely refined positions.

You'll need {doc}`formfactory, the density model and SHELXL </installation>`, with
`shelxl` on your shell's path, and the two {ref}`alanine input files <tutorial-data>`.
ShelXle is optional. Each refinement takes about 20 s on one GPU or a few CPU cores.

## Preparing the files

```console
$ cp -r formfactory/docs/tutorials_data/alanine alanine
$ cd alanine
```

`ALA.hkl` contains merged intensities. The starting model (`ALA.res`) has already
converged with spherical atoms. Its hydrogens **ride** on their parent atoms. SHELXL moves
them with the parent at a fixed distance.

Look for `AFIX 137` in the methyl and ammonium groups. Each group can rotate about
its bond to the rest of the molecule, with one refined torsion angle and fixed
X–H distances. `AFIX 13` sets the geometry of the single C–H bond on C1.
The ammonium group looks like this.

```text
AFIX 137
H1    2    0.693872    0.067212    0.199275    11.00000   -1.50000
H2    2    0.765652    0.183289    0.207174    11.00000   -1.50000
H3    2    0.592388    0.147625    0.037874    11.00000   -1.50000
AFIX   0
```

:::{dropdown} Data and starting model

The L-alanine data were collected at 23 K with Mo K$\alpha$ radiation in space group
$P2_12_12_1$ (COD 1566428). The `README.md` alongside the input files gives the source,
licence and steps used to prepare the riding model.
:::

At this temperature SHELXL sets N–H to 0.91 Å, methyl C–H to 0.98 Å and
the C1–H4 bond to 1.00 Å. These conventional X-ray distances are shorter
than the distances between the nuclei because the electron density of a
bonded hydrogen is displaced towards its parent atom.

SHELXL writes `ALA.res` alongside `ALA.ins`. Use separate directories to avoid overwriting earlier results.

```console
$ for run in iam ml iam_free ml_free; do mkdir $run; cp ALA.res $run/ALA.ins; cp ALA.hkl $run; done
```

## Step 1: a reference refinement with spherical atoms

Start with a standard SHELXL refinement using the independent atom model (IAM).
We'll use its $R_1$ as the baseline.

```console
$ cd iam
$ shelxl ALA
...
 R1 = 0.0263 for 2372 Fo > 4sig(Fo) and 0.0267 for all 2404 data
$ cd ..
```

The model was already converged, so the parameters hardly move, and $R_1$ is 2.63 %.
SHELXL warns that the input appears merged and that the CIF will be incomplete.
The bundled reflections still suffice for the refinement. The generated CIF has
missing data-collection statistics, including the agreement among equivalent
observations ($R_\mathrm{int}$), which requires the unmerged intensities.

## Step 2: the same refinement with ML form factors

Run `formfactory-shelxl` from the same starting model. With `--rounds 10`, formfactory
recalculates the aspherical correction before each SHELXL run and stops at convergence
or after ten rounds.

```console
$ cd ml
$ formfactory-shelxl ALA --rounds 10
...
 R1 = 0.0251 for 2372 Fo > 4sig(Fo) and 0.0255 for all 2404 data
formfactory-shelxl: converged in round 3 of 10: ALA.res is refined with the term in ALA.fab
$ cd ..
```

Watch the `since the last update` lines. The correction changes by 3.8 % after the first
run, then by just 0.5 % after the second. That's below the 1 % threshold and $R_1$ is
stable, so SHELXL runs once more with the latest `ALA.fab` and stops.

With the same number of parameters and the same riding constraints, $R_1$ drops from
2.63 % with spherical atoms to 2.51 % with ML form factors. SHELXL writes `ALA.res`,
`ALA.lst`, `ALA.fcf` and `ALA.cif`. formfactory saves the starting model as `ALA.ins.orig`.

## Step 3: releasing the hydrogens

So far we've kept the X–H distances fixed. To see how much the diffraction data
can tell us about these distances, we'll repeat both refinements with the seven
hydrogens free to move.

In this model every `AFIX` card constrains hydrogens, so we can remove them all.
The negative values in the last column still tie the hydrogen displacement
parameters to those of the parent atoms. Start with spherical atoms.

On macOS, use `sed -i ''` in place of `sed -i` in Steps 3–5.

```console
$ cd iam_free
$ sed -i '/^AFIX/d' ALA.ins
$ shelxl ALA
...
 R1 = 0.0262 for 2372 Fo > 4sig(Fo) and 0.0266 for all 2404 data
$ cd ..
```

The parameter count rises from 57 to 76. The free hydrogens contribute 21
coordinate parameters in place of the two group torsions. Even with 19 more
parameters, $R_1$ barely changes (2.63 % to 2.62 %).
With spherical atoms, the refined hydrogen positions tend towards the electron
density maxima along the bonds. We therefore expect the X–H distances to be
shorter than those measured by neutron diffraction.

## Step 4: free hydrogens with ML form factors

Remove the riding constraints and refine with ML form factors.

```console
$ cd ml_free
$ sed -i '/^AFIX/d' ALA.ins
$ formfactory-shelxl ALA --rounds 10
...
formfactory-shelxl: converged in round 4 of 10: ALA.res is refined with the term in ALA.fab
$ cd ..
```

In the first round a hydrogen moves by 0.14 Å, compared with 0.07 Å in the spherical
refinement. The ML form factors account for bonding density, allowing the hydrogens
to move towards their nuclear positions. The correction changes by 26 % after the
first round. The refinement converges in four rounds at $R_1 = 1.96$ %.

## Step 5: updating the weights

The original `WGHT` values came from the spherical refinement. With the smaller
ML residuals, the goodness of fit falls to 0.80. Replace the `WGHT` card in `ALA.ins`
with the last one SHELXL writes in `ALA.res` and refine again.

```console
$ cd ml_free
$ sed -i "s/^WGHT.*/$(grep '^WGHT' ALA.res | tail -1)/" ALA.ins
$ formfactory-shelxl ALA --rounds 10
...
 wR2 = 0.0419, GooF = S = 1.026, Restrained GooF = 1.026 for all data
 R1 = 0.0196 for 2372 Fo > 4sig(Fo) and 0.0200 for all 2404 data
$ cd ..
```

formfactory checks convergence once SHELXL has refined the model with the new weights.
The goodness of fit rises from 0.80 to 1.03, and $R_1$ is 1.96 %. Running the same
weight update and refinement in `ml` gives a goodness of fit of 1.07 and an $R_1$ of
2.50 % for the riding model.

In {doc}`ShelXle </guides/shelxle>`, set the SHELXL executable to the path printed by
`formfactory configure`. Open `ALA.res`, press F2 and load the results after each run.
Repeat until you see `converged`.

## Comparing $R_1$ and hydrogen positions

Use the ML results after the weight update. With the original weights, the spherical
fits already have goodness-of-fit values near one (1.08 for riding hydrogens and 1.07
for free hydrogens). We repeated the spherical refinements for as many rounds as
the ML runs before the weight update. After three rounds with riding hydrogens
and four with free hydrogens, both spherical $R_1$ values were unchanged to
the precision shown below.

| Hydrogens | $R_1$ spherical (%) | $R_1$ ML (%) |
|---|---|---|
| riding | 2.63 | 2.50 |
| free | 2.62 | 1.96 |

Since neutrons scatter from nuclei, we can use the neutron structure at 60 K
(COD 7050084) to check the refined X–H distances. The rms difference in X–H
distances drops from **129 mÅ with spherical atoms to 9 mÅ with ML**. Every ML distance
is within 0.03 Å of its neutron value.

Hydrogen labels can differ between structures. For each methyl or ammonium group,
sort the distances from shortest to longest before pairing them.

```{figure} alanine-xh.svg
:width: 100%
:alt: X–H bond lengths of the seven hydrogens of L-alanine, spherical and ML, against neutron values

X–H bond lengths of the seven hydrogens from the free-hydrogen refinements, with the neutron values (60 K, COD 7050084).
```

:::{dropdown} Reproducing the plot
:icon: code

After the weight update, save {download}`plot_alanine_xh.py <../../tutorials_figures/plot_alanine_xh.py>`
in `alanine/`. The script needs formfactory, NumPy and Matplotlib. It reads `ALA.res` and
`ALA.hkl` in both `iam_free/` and `ml_free/` and writes `alanine-xh.png`.

Run the script from `alanine/`.

```console
$ python plot_alanine_xh.py
```
:::


## Deformation density

To see where the two scattering models differ, we subtract the density of the
spherical free atoms from the predicted crystal density. In the resulting
deformation map, look for extra density along the bonds and near the
carboxylate oxygens, where the lone pairs lie.

```{raw} html
<figure class="ff-map-figure">
<div class="ff-map" data-src="../_static/maps/ala-deformation.json">
<p class="ff-map-controls">Drag to rotate. Scroll or pinch to zoom.</p>
<div class="ff-map-views"></div>
<div class="ff-map-fallback">
<img src="../_static/maps/ala-deformation.png" alt="Deformation density around L-alanine, with extra density along bonds and near the carboxylate oxygens.">
<p>To rotate the map, serve the built site over HTTP and allow JavaScript from cdn.jsdelivr.net.</p>
</div>
</div>
<figcaption>Predicted deformation density of L-alanine, contoured at <span class="ff-map-key" style="background:#3987e5"></span>+0.10 and <span class="ff-map-key" style="background:#eb6834"></span>−0.10 e/Å³. The map shows only regions whose nearest atom belongs to the displayed molecule and lies within 1.3 Å. It also excludes points within 0.35 Å of the nearest atom if it is hydrogen, or within 0.50 Å otherwise.</figcaption>
</figure>
```

## Residual density

The same regions stand out in the $F_o - F_c$ map after refinement with spherical
atoms. Here the peaks tell us where the model underestimates the observed density.
At the same contour level, most of these peaks disappear with ML form factors.

Both maps use `ALA.fcf` from the free-hydrogen runs, calculated phases and a 0.1 Å grid.

```{raw} html
<figure class="ff-map-figure">
<div class="ff-map" data-src="../_static/maps/ala-residual.json">
<p class="ff-map-controls">Drag either map to rotate both. Scroll or pinch to zoom.</p>
<div class="ff-map-views"></div>
<div class="ff-map-fallback">
<img src="../_static/maps/ala-residual.png" alt="Side-by-side residual density maps with spherical atoms on the left and ML form factors on the right. The ML map has fewer peaks near bonds and carboxylate oxygens.">
<p>To rotate the maps, serve the built site over HTTP and allow JavaScript from cdn.jsdelivr.net.</p>
</div>
</div>
<figcaption>F<sub>o</sub> − F<sub>c</sub> density of the spherical-atom (left) and the ML (right) refinement with free hydrogens, both contoured at <span class="ff-map-key" style="background:#3987e5"></span>+0.12 and <span class="ff-map-key" style="background:#eb6834"></span>−0.12 e/Å³. Each map shows only regions whose nearest atom belongs to the displayed molecule and lies within 1.3 Å.</figcaption>
</figure>
```

:::{warning}
The SHELXL standard uncertainties are approximate ({doc}`/guides/deposition`).
:::
