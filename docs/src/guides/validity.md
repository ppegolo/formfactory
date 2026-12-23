# Where the model applies

Most structures work with the default cell prediction. Check the {ref}`spin state of open-shell metals <open-shell-metals>`
and the charge of isolated species before refining.

- If all molecules share a formula, charge and spin state, you can set `unit: molecule`,
  `charge` and `multiplicity` in `NAME.formfactory.yaml`. Check the symmetry and disorder
  restrictions below first.
- For a single centre in a larger structure, use a {ref}`fragment <fragment-setting>`.

## What the model is trained on

The density model was trained on the densities of about 4 million isolated molecules of the OMol25
data set [{ref}`16 <ref-omol25>`]. The reference densities were computed at the
$\omega$B97M-V/def2-TZVPD level and fitted on the `def2-universal-jfit` basis; the accompanying paper
describes the training. The training set consists of isolated molecules with charges from −10 to +10 and spin
multiplicities from 1 to 11.

How the crystal is presented to the model depends on the `unit` setting.

- `unit=cell` (default) treats the whole cell as a neutral periodic system with the
  lowest multiplicity allowed by the electron count. This includes polarisation by
  neighbouring molecules.
- `unit=molecule` treats each molecule in isolation with the same `charge` and
  `multiplicity` ({doc}`/reference/settings`). Both values must be consistent with
  each molecule's electron count. Use `unit=cell` for disorder, molecules on special
  positions or molecules built from symmetry-equivalent parts.

:::{warning}
With `unit=cell` the multiplicity comes from the parity of the electron count: 1 for an even count
and 2 for an odd one. The spin state of a metal is not read from the structure. An open-shell metal
centre (Fe, Gd) is therefore treated as closed-shell unless the multiplicity is given with
`unit=molecule` or a `fragment`, as described under {ref}`open-shell-metals`.
:::

formfactory adjusts the predicted density to match the formula's electron count.
A {ref}`large correction <validity-warnings>` warrants checking the charge and looking
for missing hydrogens.

## Supported elements

The model accepts the 83 elements from H to Bi, for X-ray and electron form factors. These are the
elements of the OMol25 training set (the basis sets would reach Rn). Polonium and heavier elements,
including the actinides, stop the run with an error naming them ({ref}`validity-warnings`).

| Period | Elements |
|---|---|
| 1 | H, He |
| 2 | Li, Be, B, C, N, O, F, Ne |
| 3 | Na, Mg, Al, Si, P, S, Cl, Ar |
| 4 | K, Ca, Sc, Ti, V, Cr, Mn, Fe, Co, Ni, Cu, Zn, Ga, Ge, As, Se, Br, Kr |
| 5 | Rb, Sr, Y, Zr, Nb, Mo, Tc, Ru, Rh, Pd, Ag, Cd, In, Sn, Sb, Te, I, Xe |
| 6 | Cs, Ba, La, Ce, Pr, Nd, Pm, Sm, Eu, Gd, Tb, Dy, Ho, Er, Tm, Yb, Lu, Hf, Ta, W, Re, Os, Ir, Pt, Au, Hg, Tl, Pb, Bi |

Elements before Rb are all-electron. From Rb on, the training calculations use an effective core
potential, so the predicted density holds only the valence electrons. formfactory adds the core back
as a spherical form factor, and the term then counts every electron.

:::{dropdown} How the core form factor is built
- For X-rays, the core is the tabulated all-electron atom minus the valence-only free atom.
- For electrons, the core is built from the core orbitals of an all-electron scalar-relativistic
  atom, which hold exactly the core electrons. This matters because the Mott–Bethe formula divides
  any missing charge by $s^2$.
:::

## What has been tested

The tests below are those of the accompanying paper. They were run with the density model and the
same settings for every structure. The table gives the outcome of each; the paper gives the numbers.

| Data | Result with the ML form factors |
|---|---|
| X-ray, charge-density structures of small molecules at low temperature | $R_1$ lower than with the IAM, with riding or free hydrogens, and lower than with MATTS for most structures. Freely refined X–H distances closer to neutron values than with the IAM or MATTS |
| X-ray, structures of the Crystallography Open Database (low temperature, closed-shell) | $R_1$ lower than with the IAM for nearly all of them; the change is smaller for structures with metals or other inorganic parts, where heavy atoms dominate the scattering |
| X-ray, proteins with data to 0.8 Å or better | $R_1$ and $R_\mathrm{free}$ lower than with the IAM for most entries, by a small amount. In crambin, the IAM shortening of X–H bonds disappears |
| Electrons, kinematical, 3D ED data sets | $R_1$ lower than with the IAM in all, close to MATTS |
| Electrons, dynamical, five 3D ED data sets (L-tyrosine, α-glycine, limaspermidine, quartz, albite) | $R_\mathrm{free}$ lowest with ML in four of the five |
| Minerals (quartz, albite) | $R_\mathrm{free}$ lower than with the IAM (for quartz within the scatter between folds); on clusters cut from them, ML charges close to DFT |

### Where the improvements are limited

- In protein microED with the kinematical model (proteinase K, 7SKX; crambin, 9PIS), $R_\mathrm{free}$
  is not lower than with the IAM.
- Hydrogen positions in electron diffraction do not improve consistently. X–H bonds are shorter with
  every aspherical table: closer to neutron values in L-tyrosine, and too short in α-glycine.
- The largest improvements in electron diffraction were for zwitterions. For neutral
  limaspermidine, the difference between ML and IAM was within the variation between folds.
- In the COD set, ML gave a higher $R_1$ for some structures, mostly those the IAM fits poorly.
  Structures with metals are over-represented among them.

Protein $R_1$ improves only a little, so the paper also uses hydrogen positions and the rigid-bond
test to judge the protein refinements.

Of the four molecules compared with DFT in the paper, only L-alanine has geometries close to the
crystal in the training data. All four agree with DFT at the model's reference level. Quartz and
albite have few analogues in molecular data.

(open-shell-metals)=
## Open-shell metals

A cell prediction uses one spin multiplicity, so it cannot assign different
local spins to several metal centres. There are two ways around this.

For molecules of one formula, predict each molecule in its own spin state: set `unit: molecule`,
`charge` and `multiplicity` in `NAME.formfactory.yaml` ({doc}`/reference/settings`). Charge and
multiplicity apply to every molecule. Use a fragment for mixtures of different species, including solvates, salts and
metalloproteins with waters.

In those cases, or for one centre among several, set a `fragment` (see {ref}`fragment-setting` for
the syntax). The metal and its surrounding atoms are then predicted alone as one molecule, with the
charge and multiplicity you give and with hydrogen caps on the cut bonds. The rest of the cell keeps
the cell prediction. For example, for the cysteine-bound iron of an oxidised rubredoxin, the fragment
of `FE_54~2` with charge −1 and multiplicity 6 is [Fe(SCH₃)₄]⁻ with high-spin iron(III).

Both settings were tested with the density model and refined with the engine:

- For Fe(acac)₃ (X-ray), $R_1$ falls from 2.10 % with `unit=cell` to 1.95 % with `unit=molecule` at
  multiplicity 6. A fragment of the whole molecule gives the same form factors, while a fragment of
  the iron and its six oxygen atoms recovers only part of the gain.
- For rubredoxin 1YK4 (0.69 Å), the variants differ by less than the scatter between restarts of one
  refinement, so the spin state cannot be told from these data.

## Charged species

Salts and zwitterions are covered. The cell is neutral as a whole, and the ED data sets include
zwitterionic amino acids. With `unit=molecule`, one `charge` and one `multiplicity` apply to every
molecule.

Some structures have a charge that could sit on one of several sites more than 6 Å apart, such as
redox-active or charge-ambiguous centres. Nothing in the input states which site carries it, and the
form factors are then less certain.

## Waters without hydrogens

Deposited protein structures often include only the oxygen of each water molecule.
formfactory identifies water oxygens by the absence of a neighbour within the sum
of the covalent radii plus 0.4 Å. This excludes oxide and aqua oxygens bonded to metals.

How these oxygens are treated depends on `unit`:

- With `unit=cell`, the default, such an oxygen is left out of the prediction, where it would draw
  electrons from its neighbours. It scatters as the spherical oxygen of the IAM table, so its
  aspherical term is zero. This is how the hydrogen-less waters of crambin were treated in the paper.
- With `unit=molecule`, it is predicted alone as a neutral oxygen atom (the density formulation,
  {doc}`../formulations/density`, gives the details).

To predict them as waters, add the hydrogens in a model-building tool. The number of such waters is
logged at info level and recorded as `spherical_waters` in `NAME.fab.json`.

## Disorder

A disordered structure cannot be predicted as one cell, because the alternative positions overlap.
formfactory therefore splits it into configurations:

1. Two `PART`s conflict when any of their atoms are closer than the sum of their covalent radii plus
   0.4 Å.
2. A configuration is a largest set of `PART`s without a conflict, together with `PART 0`. The
   configurations are built in increasing `PART` order and cover every `PART`.
3. The cell of each configuration is predicted.
4. Every atom takes its form factor from the first configuration that contains it.

A negative `PART` marks a group disordered about a symmetry element, such as a toluene on an
inversion centre or a proton split across a symmetric O–H···O bond. In the cell of a configuration,
such a group keeps its own position, and a symmetry image that overlaps it is left out as its
alternate position. Images that do not overlap the group stay in the cell, so a negative `PART` that
only suppresses bonds changes nothing. The structure factor still sums every image with the form
factor of the group.

(validity-warnings)=
## Warnings about the model's domain

Five one-line messages concern the model's domain. They are printed after `formfactory fab:`,
`formfactory-shelxl:` or `formfactory tsc:`, and the first four are kept with the result.

| Message begins | Appears when | Kept in |
|---|---|---|
| `the cell holds …` | `unit=cell` and a transition metal, lanthanide or actinide is present | `NAME.fab.json` under `"warnings"` (`formfactory fab`, `formfactory-shelxl`); printed only by `formfactory tsc` |
| `the SFAC card of … looks like an …` | an explicit `SFAC` card gives the scattering factor of the other radiation (X-ray against electron), judged at $s = 0.3$ Å$^{-1}$ | the same places |
| `the charge of the cell is not zero …` | electron radiation and a net charge of the molecules (`unit=molecule`) or fragments, whose Mott–Bethe form factors diverge as $1/s^2$ at low angle | the same places |
| `system …: predicted density is off by …` | the electron count of the prediction is far from that of the formula | the same places |
| `the density model was not trained on …` | an element lies outside H to Bi | nowhere: the run stops |

See {doc}`troubleshooting` for suggested fixes and {doc}`deposition` for reporting a refinement.
