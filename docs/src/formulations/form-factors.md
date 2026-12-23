# Atomic form factors

The density model predicts a single electron density for the whole crystal.
Along a bond, for instance, there is no sharp boundary between the two atoms.
To calculate atomic form factors we first need a rule for sharing that density
between them. We can then Fourier transform each atom's share, as in
{doc}`the L-alanine example </examples/plot_form_factors>`.

## Hirshfeld partition

The stockholder weight of atom $A$ [{ref}`1 <ref-hirshfeld1977>`] is the share of the free-atom density it contributes:

$$
w_A(\mathbf r) = \frac{\rho^0_A(|\mathbf r-\mathbf R_A|)}{\sum_B \rho^0_B(|\mathbf r-\mathbf R_B|)},
\qquad \rho_A(\mathbf r) = w_A(\mathbf r)\,\rho(\mathbf r)
$$ (eq-hirshfeld)

where $\rho^0_B$ is the spherically averaged free atom of the element of $B$, a restricted
Hartree–Fock atom in `def2-SVP`. For a periodic system, the sum
over $B$ takes every atom of the cell and its lattice images within 6 Å of the grid points of $A$.

Each atom has its own single-centre grid, Gauss–Chebyshev radial points times a Lebedev sphere, which are the pruned grids of PySCF at level 2. The weight $w_A$
serves as the partition function of a single-centre decomposition of the integral [{ref}`40 <ref-becke1988>`], so no
molecular (Becke) partition is added. The density of
{eq}`eq-rho` is evaluated on these grids from the auxiliary shells that reach each point.

## RI partition

With `--partition ri` [{ref}`38 <ref-seifert2026>`], each auxiliary function belongs to the atom it is centred on, and the weights
of {eq}`eq-hirshfeld` are not used:

$$
\rho_A^{\text{RI}}(\mathbf r) = \sum_{P\in A} c_P\,\chi_P(\mathbf r-\mathbf R_A)
$$ (eq-ri)

Its transform is analytic, so no quadrature is involved, but X–H bonds refined against these form factors are systematically too short.

## The Fourier transform of an atom

The form factor of atom $A$ is the Fourier transform of its density about its own nucleus:

$$
f_A(\mathbf q) = \int \rho_A(\mathbf R_A+\mathbf u)\;e^{i\mathbf q\cdot\mathbf u}\,\mathrm d^3u
$$ (eq-ff)

For the Hirshfeld density, $f_A$ is not a function of $|\mathbf q|$ alone, since it depends on the direction of
$\mathbf q$ in the frame of the cell. The code therefore expands it in spherical harmonics, with a radial
function that is tabulated once per atom:

$$
f_A(\mathbf q) = \sum_{\ell=0}^{\ell_{\max}} i^{\ell}\sum_{m=-\ell}^{\ell} S_{\ell m}(\hat{\mathbf q})\,F_{A,\ell m}(|\mathbf q|),
\qquad F_{A,\ell m}(q) = 4\pi\sum_k j_\ell(q\,r_k)\,M_{A,k\ell m}
$$ (eq-multipole)

with the moments $M_{A,k\ell m}=\sum_{j\in k} g_j\,S_{\ell m}(\hat{\mathbf r}_j)$ summed over the grid points $j$ of radial shell $k$
(radius $r_k$). Here $g_j$ is the quadrature weight times $\rho_A$ at the point, $j_\ell$ the spherical Bessel
function and $S_{\ell m}$ the real spherical harmonics. {eq}`eq-multipole` follows from the plane-wave
expansion of $e^{i\mathbf q\cdot\mathbf u}$ in {eq}`eq-ff`. Since $g_j$ is real, so is $F_{A,\ell m}$, and the
phase $i^\ell$ enters only when a reflection is evaluated.

There is no local atomic frame. The harmonics are taken along the Cartesian axes of the cell, and
a reflection is evaluated by looking up $F_{A,\ell m}$ at $|\mathbf q|$ (four-point Lagrange interpolation on a
grid of $0.02$ Å$^{-1}$) and contracting with $i^\ell S_{\ell m}(\hat{\mathbf q})$. The truncation is $\ell_{\max}=12$.
Evaluating $n$ reflections for all atoms is a matrix product per $|\mathbf q|$ node.

For the RI partition, the transform of {eq}`eq-ri` is
$f_A^{\text{RI}}(\mathbf q)=\sum_{P\in A}c_P\,\tilde\chi_P(\mathbf q)$, where $\tilde\chi_P$ is the analytic transform of a Gaussian times a
solid harmonic, a Hermite polynomial times $e^{-q^2/4a}$.
In other words, $\sum_A f_A^{\text{RI}}(\mathbf q)\,e^{i\mathbf q\cdot\mathbf R_A}$ is the exact transform of $\rho$.

(sec-ff-response)=
## Response to the geometry

The exact gradient of {ref}`sec-exact-gradient` needs the change of $f_A$ when the atoms move. For the RI
partition, $f_A^{\text{RI}}$ depends on the positions only through the coefficients $c_P$ of the atom's own
functions. For the Hirshfeld partition, the radial tables of {eq}`eq-multipole` are linear in the integrand
$g_j = w_j\,w_A(\mathbf r_j)\,\rho(\mathbf r_j)$ at the points $\mathbf r_j=\mathbf R_A+\mathbf u_j$ of
the grid of $A$, with $w_j$ the quadrature weight. The grid moves with $\mathbf R_A$, so $g_j$ depends on the
geometry through the offsets $\mathbf d_{jC}=\mathbf r_j-\mathbf R_C$ from every atom $C$ of the
density and of the promolecule, periodic images included, and through every coefficient:

$$
\mathrm dg_j = w_j\,w_A\sum_P \chi_P(\mathbf d_{j,a(P)})\,\mathrm dc_P
 + w_j\sum_{C\neq A}\Big[w_A\,\nabla\rho_C(\mathbf d_{jC})
 - \rho\,w_A w_C\,\nabla\ln\rho^0_C(|\mathbf d_{jC}|)\Big]\cdot(\mathrm d\mathbf R_A-\mathrm d\mathbf R_C)
$$ (eq-hirshfeld-response)

where $\rho_C=\sum_{P\in C}c_P\,\chi_P$ is the part of {eq}`eq-rho` centred on $C$, $a(P)$ the atom of
function $P$, and a periodic image moves with the atom it copies. The sum over $P$ runs over the functions of
all atoms, so the coefficients of the neighbours enter $f_A$ through the tails of their functions inside the
weight of $A$. The terms of $A$ and of its images vanish, since their functions and free atoms move with the grid. The
derivative is taken of the quadrature as it is evaluated: the same points, kept points, shells, free atoms and
linear interpolation of $\rho^0$, followed by the moments, the Bessel sum and the Lagrange interpolation of
{eq}`eq-multipole`, which are linear in $g_j$.

## ECP core correction

For elements with a def2 effective core potential (ECP), $\rho$ omits the $n_\text{core}$ electrons
replaced by the ECP. In X-ray calculations formfactory approximates the spherical core form factor
by subtracting the ECP free-atom form factor from the tabulated all-electron form factor
[{ref}`5 <ref-kleemiss2025ecp>`].

$$
f^{\text{core}}_Z(|\mathbf q|) = f^{\text{IT}}_Z(|\mathbf q|) - f^{\text{val}}_Z(|\mathbf q|),
\qquad f^{\text{val}}_Z(q) = 4\pi\int_0^\infty \rho^0_Z(r)\,r^2\,\frac{\sin qr}{qr}\,\mathrm dr
$$ (eq-ecp)

Here $Z$ is the atomic number, $f^{\text{IT}}_Z$ is the four-Gaussian sum from
*International Tables* in {eq}`eq-iam`, and $\rho^0_Z$ is the free-atom density in {eq}`eq-hirshfeld`.

Small differences in core charge and valence density between the two atomic models have
little effect on X-ray form factors. For electron diffraction, dividing by $s^2$ in
{eq}`eq-mott-bethe` magnifies these differences at low angles.

For electron diffraction we therefore calculate the core density $\rho^{\text{core}}_Z$
directly from the $n_\text{core}$ lowest-energy electrons of the all-electron atom.
We use the same electronic configuration as for $\rho^0_Z$ in a restricted, spherically
averaged calculation with the scalar-relativistic X2C Hamiltonian and Dyall's valence
double-zeta basis.

$$
f^{\text{core},e}_Z(q) = 4\pi\int_0^\infty \rho^{\text{core}}_Z(r)\,r^2\,\frac{\sin qr}{qr}\,\mathrm dr,
\qquad f^{\text{core},e}_Z(0) = n_\text{core}.
$$ (eq-ecp-electron)

The core form factor is added to $f_A$ for every atom of such an element, and is zero below rubidium. The
tables of {doc}`structure-factors` hold the sum.

(sec-mott-bethe)=
## Electron form factors

Electron diffraction probes the electrostatic potential, and the Mott–Bethe
formula [{ref}`20 <ref-mott1930>`] turns the X-ray form factor into the electron one, as with the multipole
model [{ref}`22 <ref-gruza2020>`, {ref}`23 <ref-olech2024>`]:

$$
f^{e}(\mathbf q) = \frac{m_{e}e^{2}}{8\pi\varepsilon_{0}h^{2}}\,\frac{Z-f(\mathbf q)}{s^{2}}
$$ (eq-mott-bethe)

with $f^{e}$ in Å (the convention of Peng [{ref}`21 <ref-peng1999>`]), $m_e$ and $e$ the mass and elementary charge, $\varepsilon_0$ the vacuum permittivity, $h$ the Planck constant, $s=|\mathbf q|/4\pi$ in Å$^{-1}$, $f$ the X-ray form factor of {eq}`eq-multipole`, including {eq}`eq-ecp-electron` for elements with an ECP, and $Z$
the nuclear charge. The $\mathbf q=0$ value is undefined and not tabulated.

The electron form factors enter {eq}`eq-fc` as the X-ray ones do. For the refinement, the difference is that net charges, which spherical
atoms set to zero, dominate the low-angle reflections.

{doc}`/examples/plot_electron_form_factors` compares electron and X-ray form factors for L-alanine.

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $\rho^0_A$ | `formfactory.formfactors.partition.atoms.free_atom_density` | none |
| grids of the partition | `formfactory.formfactors.partition.grid.atomic_grid` | none |
| $w_A$, $F_{A,\ell m}$, $f_A$ | `formfactory.formfactors.partition.hirshfeld.HirshfeldQuadrature`, `HirshfeldExpansion`, `hirshfeld_expansion` (`lmax=12`, `q_step=0.02`) | `partition=hirshfeld` (`--partition`), the default |
| $\mathrm dg_j$ of {eq}`eq-hirshfeld-response` | `formfactory.refine.engine.refinement.hirshfeld_response.HirshfeldResponse` | `--exact` |
| $S_{\ell m}$ | `formfactory.formfactors.partition.harmonics.real_harmonics` | none |
| $f^{\text{RI}}_A$ | `formfactory.formfactors.partition.ri.RIExpansion` | `partition=ri` |
| $f_A$ of a structure | {py:func}`formfactory.expansion_form_factors` | `radiation`, `partition`, `unit` |
| $f^{\text{core}}$, $f^{\text{core},e}$ | `formfactory.formfactors.scattering.ecp.ecp_core_form_factors`, `core_form_factor`, `spherical_atom_form_factor` | `radiation` |
| $\rho^{\text{core}}_Z$ | `formfactory.formfactors.partition.atoms.core_density` | none |
| $f^{e}$ | `formfactory.formfactors.scattering.iam.mott_bethe` | `radiation=electron` (`--radiation`) |
