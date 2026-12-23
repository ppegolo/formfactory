# Structure factors and tables

SHELXL [{ref}`7 <ref-sheldrick2015>`, {ref}`8 <ref-huebschle2011shelxle>`] reads
a correction per reflection. Olex2 [{ref}`9 <ref-dolomanov2009>`, {ref}`4 <ref-kleemiss2021>`]
reads atomic form factors. The L-alanine examples show how to
{doc}`write both tables </examples/plot_tables>` and
{doc}`plot the deformation density </examples/plot_deformation_density>`.

## The calculated structure factor

The calculated structure factor sums the atoms of the asymmetric unit over the space-group operations
$(\mathbf R_s,\mathbf t_s)$:

$$
F_c(\mathbf h) = \sum_{s}\sum_{j} o_j\; f_j(\mathbf q_s)\; e^{-\frac12\,\mathbf q_s^{\mathsf T}\mathbf U_j\,\mathbf q_s}\;
e^{\,i\left(\mathbf q_s\cdot\mathbf r_j + 2\pi\,\mathbf h\cdot\mathbf t_s\right)},
\qquad \mathbf q_s = 2\pi\,(\mathbf h\mathbf R_s)\cdot\mathbf B
$$ (eq-fc)

where $o_j$ is the occupancy, $\mathbf r_j$ the Cartesian position and $\mathbf U_j$ the displacement tensor of atom
$j$. The exponential of $\mathbf U_j$ is the usual $\exp(-2\pi^2\sum h_ih_k a_i^*a_k^*U_{ik})$. For spherical atoms,
$f_j(\mathbf q_s)=f_j(|\mathbf q|)$ is the same for every $s$. For aspherical atoms, the form factor is evaluated at the
rotated vector $\mathbf q_s$, which is the same as rotating the atom's density by the operation.

The independent-atom form factors are the SHELX four-Gaussian sums, with $s$ from {eq}`eq-q`:

$$
f^{\text{IAM}}(s) = c + \sum_{i=1}^{4} a_i\,e^{-b_i s^2}
$$ (eq-iam)

with $a_i$, $b_i$, $c$ from the `SFAC` card of the file, or from the International Tables when the card
names only the element. Dispersion enters as $f\to f+f'+if''$, with $f'$ and $f''$ from `DISP` (Cromer and Liberman values at a wavelength where SHELXL has none of its own, which formfactory writes into the file). It is
not part of the tables written for Olex2 or SHELXL.

:::{dropdown} Friedel pairs with anomalous scattering
:icon: info
For data merged with Friedel opposites (`MERG 3`) and a non-zero $f''$, the engine compares with the mean
over the pair, $|F_c-iD''|^2+|D''|^2$, where $D''=\sum_s\sum_j o_j f_j''\,T_j\,e^{i\phi_{sj}}$ is the sum of {eq}`eq-fc` with
$f_j$ replaced by $f''_j$. The $f''_j$ are those of `DISP`, so `MERG 3` does not accept a table that
holds its own dispersion (`AD: TRUE`).

The maps take $F_c-iD''$, the structure factor of $f+f'$, which obeys Friedel's law, and $F_o^2$
multiplied by $|F_c-iD''|^2$ over the $F_c^2$ it was compared with, $|F_c|^2$ of its own hand or
the mean over the pair. SHELXL's `LIST 6` corrects $F_o^2$ for the dispersion in the same way.
:::

## The `.fab` term for SHELXL

SHELXL cannot take per-atom form factors, but its `ABIN` instruction adds a fixed complex number
$A+iB$ per reflection to its own $F_c$. Spherical atoms with an aspherical deformation term added
in SHELXL are also the model of the bond-oriented deformation density databank [{ref}`15 <ref-luebben2019asp>`]. To use it, formfactory writes the difference between the ML and the
spherical structure factor at the geometry and displacement parameters of the `.ins`:

$$
\Delta F(\mathbf h) = \sum_s\sum_j o_j\,\big[f^{\text{ML}}_j(\mathbf q_s)-f^{\text{IAM}}_j(\mathbf q_s)\big]\,
T_j(\mathbf q_s)\,e^{\,i(\mathbf q_s\cdot\mathbf r_j+2\pi\,\mathbf h\cdot\mathbf t_s)}
$$ (eq-abin)

where $T_j$ is the displacement factor of {eq}`eq-fc` and $f^{\text{IAM}}$ is {eq}`eq-iam` with the coefficients of the file's own
`SFAC` cards and without dispersion, which SHELXL applies itself. The form factors enter as a difference, so
the two nearly equal sums are never subtracted. SHELXL then computes

$$
F_c^{\text{SHELXL}}(\mathbf h) = F^{\text{IAM}}_c(\mathbf h;\,\mathbf r,\mathbf U) + \Delta F(\mathbf h;\,\mathbf r_0,\mathbf U_0)
$$ (eq-abin-fc)

with $\mathbf r_0$, $\mathbf U_0$ the parameters $\Delta F$ was computed at. SHELXL keeps $\Delta F$ fixed while it
moves the atoms, so a refinement alternates between SHELXL runs and new files until the geometry stops
moving, where $F_c^{\text{SHELXL}}$ equals the ML structure factor. The `.fab` file lists
`h k l A B` with $A+iB=\Delta F$.

## The `.tsc` table for Olex2

A NoSpherA2 `.tsc` holds the complex $f_j(\mathbf q_s)$ of every atom label, one row per reflection, for
every symmetry image of the measured indices and of the twin components (`SYMM: expanded`). It holds the form factors of {eq}`eq-multipole` including the
ECP cores, with no displacement parameters and no dispersion (`AD: FALSE`): Olex2 applies $T_j$ and the
phases of {eq}`eq-fc` and adds dispersion itself.

Formats of both files are in {doc}`/reference/tables`.

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $F_c$ of {eq}`eq-fc` | `formfactory.formfactors.structurefactor.kernel.StructureFactors`, `structure_factors` | none |
| symmetry images $\mathbf q_s$ | `formfactory.formfactors.structurefactor.images.SymmetryImages` | `LATT`, `SYMM` cards |
| $f^{\text{IAM}}$ | {py:func}`formfactory.iam_form_factors`, `Structure.sfac_coefficients`, `it92_form_factor` | `SFAC`, `DISP` cards |
| $D''$ | `fpp` argument of `structure_factors` | `MERG`, `DISP` cards |
| $\Delta F$ | `formfactory.tables.fab.aspherical_term`, {py:func}`formfactory.make_fab`, {py:func}`formfactory.write_fab` | `formfactory fab`, `formfactory-shelxl`, `damping` |
| `.tsc` | {py:func}`formfactory.write_ml_tsc`, `formfactory.tables.factory.form_factors`, `expand_hkl` | `formfactory tsc`, `--complete` |
