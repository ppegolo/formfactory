# Refinement

The {doc}`refinement engine </guides/engine>` minimises the objective below and derives
standard uncertainties from its normal matrix. The two approaches differ in how they
treat the dependence of form factors on geometry. For a worked example, see
{doc}`the L-alanine refinement </examples/plot_refinement>`.

(sec-engine-theory)=
## The least-squares objective

The refinement minimises the SHELXL-weighted sum on $F^2$, plus the restraints:

$$
S = \sum_{\mathbf h} w_{\mathbf h}\,\big(F_o^2 - k\,|F_c^{*}|^2\big)^2
 \;+\; K\left[\sum_r \Big(\frac{\varrho_r-t_r}{\sigma_r}\Big)^2 + \sum_i \delta_i^2\right]
$$ (eq-S)

where $F_o^2$ are the measured intensities, $k$ the overall scale (refined or fitted at the start), $F_c^*$ the
calculated structure factor with extinction, and $\varrho_r$ the value of restraint $r$ with target $t_r$ and
standard uncertainty $\sigma_r$. The last sum is the `SUMP` restraint on the free variables, with each deviation $\delta_i$ in
units of its esd. The factor

$$
K=\frac{1}{n}\sum_{\mathbf h} w_{\mathbf h}\,\big(F_o^2 - k\,|F_c^{*}|^2\big)^2=\mathrm{GooF}^2\,\frac{n-p}{n}
$$ (eq-restraint-scale)

makes the restraint esds absolute, as in SHELXL ($n$ and $p$ as in {eq}`eq-indices`). It is the mean
weighted squared residual of the reflections alone: the number of restraints and the restrained
$S$ do not enter, and every geometry and ADP restraint kind has the same $K$. SHELXL's restraint weights
match this $K$ in refinements that vary $n$ (`SHEL`) and $p$ (fixed and free parameters)
independently.

The weights are the SHELX ones, from the `WGHT a b` card (default $0.1$, $0$):

$$
w_{\mathbf h} = \frac{1}{\sigma^2(F_o^2) + (aP)^2 + b\,k\,e\,P},
\qquad P = \frac{\max(F_o^2,0) + 2\,k|F_c^*|^2}{3}
$$ (eq-weights)

Here $e=|F_c^*|^2/|F_c|^2$ is the extinction factor ({eq}`eq-exti`), equal to 1 without
`EXTI`. The equation expresses SHELXL's weights $1/(\sigma^2+(aP)^2+bP)$ in data units.
On the absolute scale SHELXL divides $F_o^2$ and $\sigma$ by $k e$.

The first macrocycle uses weights calculated from the starting $F_c$. Later cycles use
$0.3\,w_\text{new}+0.7\,w_\text{old}$. This damping prevents the data term from growing
at each refit when the goodness of fit is far from 1. The restraint factor $K$
({eq}`eq-restraint-scale`) uses the current weights.

For the final agreement indices and standard uncertainties, the engine refits the
weights without damping. The agreement indices are

$$
R_1=\frac{\sum\big||F_o|-|F_c|\big|}{\sum|F_o|}\ \ (F_o^2>2\sigma),\qquad
wR_2=\sqrt{\frac{\sum w(F_o^2-F_c^2)^2}{\sum wF_o^4}}
$$

$$
\mathrm{GooF}=\sqrt{\frac{\sum w(F_o^2-F_c^2)^2}{n-p}}
$$ (eq-indices)

with $n$ reflections in the working set and $p$ refined parameters. Reflections held out for
cross-validation have zero weight in {eq}`eq-S` and give $R_{1,\text{free}}$.

## Rigid groups

An `AFIX` rigid group (`n` = 6, or 9 for one of variable size) places its atoms $i$ about its first
atom,

$$
\mathbf x_i = \mathbf x_1 + (1+s)\,\mathbf R(\boldsymbol\omega)\,\mathbf r_i,
\qquad
\mathbf R(\boldsymbol\omega) = \mathbf I + \frac{2}{1+|\mathbf q|^2}\left(\mathbf Q + \mathbf Q^2\right),
\quad \mathbf q = \boldsymbol\omega/2
$$ (eq-rigid)

where $\mathbf x_1$ is a position parameter like any other, $\mathbf r_i$ the offset of atom $i$ at the start of the
macrocycle, $\mathbf Q$ the cross-product matrix of $\mathbf q$, $\boldsymbol\omega$ (rad) the rotation and $s$ the
size change ($n$ = 9 only). $\mathbf R$ is the Cayley map, a rotation for every $\boldsymbol\omega$ and
$\mathbf I + [\boldsymbol\omega]_\times$ to first order. At the start of every macrocycle $\mathbf r_i$ takes the
rotation and size and $\boldsymbol\omega$ and $s$ return to zero, which is how SHELXL reports its group parameters
in every cycle. There the Jacobian columns are
$\partial F/\partial\boldsymbol\omega = \sum_i \mathbf r_i \times \partial F/\partial\mathbf x_i$ and
$\partial F/\partial s = \sum_i \mathbf r_i\cdot\partial F/\partial\mathbf x_i$, summed over the group atoms and
the hydrogens riding on them. A hexagon or pentagon group ($m$ = 6 or 5) starts from the regular polygon of side
$d$ that minimises $\sum_i|\mathbf x_i-\mathbf p_i|^2$ over the atoms other than hydrogen (the Kabsch fit of the
polygon $\mathbf p_i$).

A riding hydrogen (`AFIX mn`, `n` = 3 or 7) keeps its coordinates in the frame of the bonds of its pivot
atom. For a methyl or hydroxyl group ($m$ = 13 or 14) whose pivot has one other neighbour, `n` = 7 adds one
parameter, the torsion of the group about that bond, and `n` = 3 holds the torsion of the input coordinates,
as in SHELXL.

## Restraints

Each restraint kind is a residual function of the positions and displacement tensors, divided by its
esd and squared, and distances are taken to the nearest
lattice image.

| Card | Residual |
|---|---|
| `DFIX`, `DANG` | $d-t$ |
| `SADI` | $\sqrt n\,(d_k-\bar d)$ over $n$ distances |
| `FLAT` | triple products $(\mathbf x_2-\mathbf x_1)\times(\mathbf x_3-\mathbf x_1)\cdot(\mathbf x_k-\mathbf x_1)$, $k\ge4$ |
| `RIGU` | $U_{zz}$, $U_{xz}$, $U_{yz}$ of the two atoms equal in a frame with $z$ along the bond, esds $s\,g$, $s\,g^2$, $s\,g^3$ |
| `DELU` | $U_{zz}$ of the two atoms equal along the bond |
| `ISOR` | the six components of $\mathbf U-U_\text{eq}\mathbb 1$ of the crystal axes |
| `SIMU` | the six components of $\mathbf U_i-\mathbf U_j$ of the crystal axes |

`RIGU` and `DELU` act on the 1,2 and 1,3 pairs with esds $s_1$ and $s_2$ of the cards. Without atom
names, `RIGU`, `DELU` and `ISOR` apply to the non-hydrogen atoms with anisotropic displacement
parameters; a residue qualifier (`ISOR_ALA`, `RIGU_12`, `DELU_*`) limits them to the atoms of each
residue it names, and the pairs to those bonded within that residue. An atom or pair that several
cards of one kind restrain takes the smallest of their esds.

`RIGU` and `SIMU` follow SHELXL, as its restraint listing shows them. In a `RIGU` pair $z$ lies along
the bond, $y$ along the part of the unit vector $(0.3845, 0.6185, 0.6853)$ (fitted to about four significant figures) normal to $z$, and
$\mathbf x=\mathbf y\times\mathbf z$. The esds of $U_{zz}$, $U_{xz}$ and $U_{yz}$ are $s\,g$, $s\,g^2$
and $s\,g^3$, with $g=d\sqrt{1+(U_{\text{eq},A}+U_{\text{eq},B})/p^2}$, $p=0.4$ Å, $d$ the
distance and $s$ the esd of the card. $U_{zz}$ is left out when the atomic numbers differ by more than 7.
In an oblique cell SHELXL multiplies the $x$ and $y$ components of the frame vectors by
$\sqrt{3/(aa^*+bb^*+cc^*)}$, and so does the engine. `DELU` has the same factor in its vector $\mathbf z$:
the residual is $\mathbf z^{\mathsf T}(\mathbf U_A-\mathbf U_B)\mathbf z$ with the scaled $\mathbf z$.
As in SHELXL, the direction $\mathbf z$ and the frame are constants within a cycle: the derivative
of these residuals with respect to the positions vanishes, and only $\mathbf U$ is differentiated.

`SIMU` pairs the listed atoms (all non-hydrogen atoms for a card without names, those of each
residue for `SIMU_ALA` or `SIMU_*`) that are closer than
$d_\text{max}$, whatever their `PART`, with the esd $s$, or $s_t$ when either atom has exactly one
bond to a non-hydrogen atom. The residuals are the six components of the difference of the
$U^{ij}$ of the crystal axes. An isotropic atom is $U_\text{iso}\mathbb 1$, and a pair of isotropic
atoms has the one residual $U_{\text{iso},i}-U_{\text{iso},j}$. When an isotropic atom comes first in a pair and the
second atom is anisotropic, SHELXL takes all six components of the first equal to $U_\text{iso}$, and
so does the engine.

For `ISOR`, use the terminal esd $s_t$ for atoms with zero or one non-hydrogen
neighbour, including isolated water oxygens. For `SIMU`, use $s_t$ if either atom
in the pair is a non-hydrogen atom with exactly one non-hydrogen neighbour.
Both counts include isotropic neighbours and symmetry and lattice images.

The engine uses the same covalent radii for these counts and for selecting `RIGU`
and `DELU` pairs. Only elements listed in `COVALENT_ORGANIC` contribute to this
connectivity. SHELXL also includes bonds to metals and other ions.

An esd below a floor is raised to it, as SHELXL does: 0.001 for `RIGU` and `DELU`, 0.0001 for the
others. An `ISOR` esd of zero leaves out the atoms it applies to
($s=0$ the non-terminal ones, $s_t=0$ the terminal ones). `DFIX` and `DANG` have no floor.

## Extinction, solvent and twinning

With an `EXTI` card and $x$ refined, the calculated intensity is attenuated as

$$
|F_c^*|^2 = \frac{|F_c|^2}{\sqrt{1 + x\,|F_c|^2\,10^{-3}\lambda^3/\sin 2\theta}}
$$ (eq-exti)

and $R_1$ then compares $F_o$ corrected for
extinction with $F_c$. `SWAT` multiplies $F_c$ by $1-g\,e^{-8\pi^2U\sin^2\theta/\lambda^2}$ with $g$ and $U$
refined, constant for $d>6.5$ Å, and a `.fab` mask term is added to $F_c$
before the `SWAT` factor. The data determine $g$ and $U$ poorly: the two are strongly correlated, and the objective
changes little along $g\approx c\,e^{2\pi^2U/6.5^2}$, so that with missing low-angle data an unbounded refinement can take $g$ to hundreds. The engine
holds them in $0\le g\le 1$ and $1\le U\le 10$ Å$^2$, where the factor stays between 0.37 and 1;
SHELXL has no bounds, and its manual states that "for proteins g usually refines to a value between
0.7 and unity, and U usually refines to a value between 2 and 5" (`SWAT` in the
[SHELXL manual](https://shelx.uni-goettingen.de/shelxl_html.php)). A parameter at its bound is
reported in the log and in `result.json` and has no standard uncertainty, and `--swat-bounds off`
lifts the bounds. For a twin, $|F_c|^2=(1-\sum\text{BASF})|F_c|_1^2+\sum_k\text{BASF}_k|F_c|_k^2$ over
the components at the transformed indices.

## Standard uncertainties

The covariance of the refined parameters is the inverse of the normal matrix, scaled by the GooF:

$$
\mathbf A = \mathbf J^{\mathsf T}\mathbf W\,\mathbf J + \tfrac12\,\mathbf H_{\text{restr}},
\qquad \mathrm{Cov}(\mathbf p) = \mathrm{GooF}^2\,\mathbf A^{-1}
$$ (eq-esd)

$$
\sigma^2(g) = \mathrm{GooF}^2\,\nabla g^{\mathsf T}\mathbf A^{-1}\nabla g
$$ (eq-esd-g)

where $\mathbf J=\partial(k|F_c^*|^2)/\partial\mathbf p$ is the Jacobian of the model intensities (analytic), $\mathbf W$ the
diagonal matrix of {eq}`eq-weights`, $\mathbf H_\text{restr}$ the Hessian of the scaled restraint term of {eq}`eq-S`, and
$g$ any function of the parameters, such as a bond length. In a polar space group, shifting all atoms
along the polar axis leaves $F_c$ unchanged. The engine projects out this common shift.

For models with up to 10 000 parameters by default (`--su-parameters`),
`formfactory refine kinematical` computes the covariance matrix and writes the resulting
standard uncertainties to `refined.cif`. Above that limit, it omits them from the CIF.

The Python method `Uncertainties.esd` can also compute $\sigma(g)$ without forming the full
covariance matrix. Above its own `max_parameters` limit (3000 by default), it uses conjugate
gradients with matrix-vector products $\mathbf A\mathbf v$. The engine also uses this method
for `SWAT` uncertainties when the covariance matrix is unavailable. If the solver fails to
converge, the engine reports the residual in a warning and omits that uncertainty.

(sec-exact-gradient)=
## Frozen tables and the exact gradient

Every Hirshfeld atom refinement, including wavefunction-based ones, keeps the form factors fixed while the least squares moves the atoms, and updates them in an outer loop. The result is a fixed point of these frozen-table steps, which is not a minimum of the objective once the response of the density to the geometry is taken into account [{ref}`6 <ref-midgley2021>`].

```{mermaid}
flowchart LR
    G["Geometry x"] --> F["Form factors f(x)<br/>(density model)"]
    F --> L["Least squares<br/>at fixed f"]
    L --> G
    L -. "exact gradient adds v" .-> G
```

The dependence of the form factors $f_j$ of {eq}`eq-fc` on the geometry is part of the true objective
$S(\mathbf x, f(\mathbf x))$, whose gradient with respect to $\mathbf x$ has one more term than the frozen-table
refinement uses:

$$
\frac{\mathrm dS}{\mathrm d\mathbf x} = \left.\frac{\partial S}{\partial\mathbf x}\right|_{f}
 + \mathbf v,\qquad
\mathbf v = \mathrm{Re}\sum_{\mathbf h} \kappa_{\mathbf h}\,\frac{\partial V_{\mathbf h}}{\partial\mathbf x}
$$ (eq-exact)

$$
\kappa_{\mathbf h}=\frac{\partial S}{\partial\,\mathrm{Re}F_{\mathbf h}}-i\,\frac{\partial S}{\partial\,\mathrm{Im}F_{\mathbf h}}
$$

where $V_{\mathbf h}$ is the density part of $F_c$ at fixed phases and displacement factors, differentiated
through the density model by automatic differentiation and through the partition as in {ref}`sec-ff-response`, and $F_{\mathbf h}$ is $F_c$ before the `SWAT` factor, the sum
$V_{\mathbf h}$ is part of, so that $\mathrm dS=\mathrm{Re}\sum_{\mathbf h}\kappa_{\mathbf h}\,\mathrm dF_{\mathbf h}$.
Each macrocycle minimises $S(\mathbf x;f)+\mathbf v\cdot(\mathbf x-\mathbf x_0)+\tfrac{p}{2}|\mathbf x-\mathbf x_0|^2$ with $\mathbf v$ evaluated at the
start point $\mathbf x_0$ and $p=\mathrm{GooF}^2/\sigma_{\text{prox}}^2$, $\sigma_{\text{prox}}=0.01$ Å by default. The proximal term keeps the
step small where the data barely constrain an atom, and vanishes at the fixed point.

The form factors of formfactory come from a model that takes the geometry as input, so the missing term is computed by automatic differentiation through the density prediction, with the derivative of the Hirshfeld or RI partition of {ref}`sec-ff-response`. Both are the derivatives of the form factors as they are tabulated, so the converged model is a stationary point of $S(\mathbf x, f(\mathbf x))$ for either `--partition`. Restraints, constraints, weights and standard uncertainties work as usual. The option `--exact` of `formfactory refine kinematical` selects this objective:

```console
$ formfactory refine kinematical prep/m.ins prep/m.hkl runs/exact --exact
```

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $S$ of {eq}`eq-S` | `formfactory.refine.engine.refinement.objective.Objective` and its methods `objective`, `restraint_penalty`, `sump_loss` | `formfactory refine kinematical`; `SUMP` and restraint cards |
| $k$ | `Objective.fit_scale` | none |
| $w$ of {eq}`eq-weights` | `Objective.refresh_weights`, `formfactory.refine.engine.refinement.instructions.shelx_weight` | `WGHT` card |
| $R_1$, $wR_2$, GooF | `Objective.fit` (`Fit`) | none |
| restraints | `formfactory.refine.engine.refinement.terms.geometry_terms`, `adp_terms` | `DFIX`, `DANG`, `SADI`, `FLAT`, `RIGU`, `DELU`, `ISOR`, `SIMU` cards |
| extinction | `formfactory.refine.engine.refinement.kernel.Kernel.attenuate`, `formfactory.refine.engine.refinement.instructions.shelx_exti` | `EXTI` card |
| `SWAT` | `Kernel.swat_terms` | `--solvent {auto,none,swat}`, `--swat-bounds {on,off}` |
| rigid groups of {eq}`eq-rigid` | `formfactory.refine.parameters.StructureParameters` | `AFIX` cards |
| $\mathrm{Cov}(\mathbf p)$, $\sigma(g)$ | `formfactory.refine.engine.refinement.uncertainties.Uncertainties` (`esd`, `parameter_covariance`, `propagate`) | none |
| $\mathbf v$ | `formfactory.refine.engine.refinement.density_response.DensityResponse`, `formfactory.refine.engine.refinement.specs.Exact` | `--exact`, `--exact-prox` |
