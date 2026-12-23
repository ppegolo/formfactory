# Mathematical conventions

All equations use the following Fourier signs, units and symbols.

## Scattering vector

Atomic positions are Cartesian vectors $\mathbf r$ in Å, and lattice vectors are the rows of the
cell matrix $\mathbf A$. The scattering vector of a Miller index $\mathbf h$ carries the factor
$2\pi$ (`formfactory.structure.cell.Cell.q`):

$$
\mathbf q = 2\pi\,\mathbf h\cdot\mathbf B, \qquad \mathbf B = (\mathbf A^{-1})^{\mathsf T}, \qquad
s = \frac{\sin\theta}{\lambda} = \frac{|\mathbf q|}{4\pi}
$$ (eq-q)

so that $\mathbf q\cdot\mathbf r = 2\pi\,\mathbf h\cdot\mathbf x$ for fractional coordinates $\mathbf x$.
Both $|\mathbf q|$ and $s$ appear in the formulas. The vector $\mathbf q$ is the argument of the form factors and
the radial functions, while $s$ is the variable of the tabulated spherical atoms
({eq}`eq-iam`), of the Mott–Bethe formula and of the `SWAT` term. Where a quantity is
called $f(s)$, it is $f(|\mathbf q|)$ with $|\mathbf q| = 4\pi s$.

## Fourier transforms

Fourier transforms from real to reciprocal space use $e^{+i\mathbf q\cdot\mathbf r}$, as in
{eq}`eq-ff`, and the structure factor of {eq}`eq-fc` carries the phase $e^{+i\mathbf q\cdot\mathbf r_j}$.
The form factors of an aspherical atom are complex in general; those of a spherical atom are real.

## Units

| Quantity | Unit |
|---|---|
| positions, cell, distances | Å |
| $\mathbf q$ | Å$^{-1}$, with the factor $2\pi$ |
| $s$ | Å$^{-1}$ |
| X-ray form factors, structure factors | electrons |
| electron form factors, structure factors | Å (Mott–Bethe potential form factors, {ref}`sec-mott-bethe`) |
| crystal potential $U_{\mathbf g}$ | Å$^{-2}$ |

The bohr, the length unit of the coefficients of the density model, is 0.52917721092 Å (CODATA 2010, as in PySCF; `formfactory.structure.constants.BOHR`), and the electron wavelength of the dynamical refinement takes $m_0c^2$ and $hc$ from `scipy.constants` (CODATA 2022).

## Displacement parameters

The displacement tensor $\mathbf U_j$ of an atom is Cartesian and in Å$^2$. The Debye–Waller factor of
{eq}`eq-fc` is $\exp(-\tfrac12\,\mathbf q^{\mathsf T}\mathbf U\,\mathbf q)$. For the CIF and SHELX
components $U^{ik}$, which are defined against the reciprocal axes, it is
$\exp(-2\pi^2\sum h_ih_k a_i^*a_k^*U^{ik})$, and `formfactory.structure.cell.adp_cif_to_cartesian`
converts between the two. For an isotropic atom $\mathbf q^{\mathsf T}\mathbf U\mathbf q=|\mathbf q|^2U$
and the factor is $\exp(-8\pi^2U s^2)$, so $B = 8\pi^2 U$.

## Symbols

The following symbols have different meanings in different equations.

- $P$: an auxiliary function ({doc}`density`) and the weight variable ({doc}`refinement`).
- $\mathsf M$ and $\mathbf M$: the charge metric ({doc}`density`) and the Bloch structure matrix ({doc}`dynamical`).
- $\mathbf A$: the cell matrix and the normal matrix ({doc}`refinement`).
- $x$: a fractional coordinate and the extinction coefficient ({doc}`refinement`).
- $\mathbf q$: the scattering vector, and in the rigid-group parametrisation of {doc}`refinement` the Cayley vector $\boldsymbol\omega/2$.
- $K$: the restraint scale of {eq}`eq-restraint-scale` and the electron wave number $1/\lambda$ ({doc}`dynamical`).
- $p$: the number of parameters ({eq}`eq-indices`), the `RIGU` length of 0.4 Å and the proximal weight of the exact gradient ({doc}`refinement`).
- $g$: a quadrature weight $g_j$ ({doc}`form-factors`), the `RIGU` esd factor and the `SWAT` scale ({doc}`refinement`), and a beam index ({doc}`dynamical`).
- $U$: a displacement parameter, the `SWAT` displacement term and the crystal potential $U_{\mathbf g}$ ({doc}`dynamical`).
- $S$: the objective ({eq}`eq-S`), the integral $S_P$, the real spherical harmonics $S_{\ell m}$ and the excitation error $S_g$.

| Symbol | Meaning | Page |
|---|---|---|
| $\mathbf r$, $\mathbf x$, $\mathbf A$, $\mathbf B$ | Cartesian and fractional position, cell matrix, reciprocal matrix | here |
| $\mathbf h$, $\mathbf q$, $s$ | Miller index, scattering vector with $2\pi$ (Å$^{-1}$), $\sin\theta/\lambda$ | here |
| $\rho$, $c_P$, $\chi_P$ | density, auxiliary coefficients and functions | {doc}`density` |
| $\mathbf R_A$, $S_P$, $N_e$ | position of atom $A$, integral of $\chi_P$, electron count | {doc}`density` |
| $\mathsf M$, $J_{PQ}$ | charge metric, one-centre Coulomb matrix | {doc}`density` |
| $\rho^0_A$, $w_A$, $\rho_A$ | free-atom density, stockholder weight, atomic density | {doc}`form-factors` |
| $f_A$, $F_{A,\ell m}$, $M_{A,k\ell m}$ | atomic form factor, its radial multipole function and moments | {doc}`form-factors` |
| $f^{e}$, $n_\text{core}$ | electron form factor, ECP core electrons | {doc}`form-factors` |
| $o_j$, $\mathbf U_j$, $T_j$ | occupancy, displacement tensor and factor | {doc}`structure-factors` |
| $F_c$, $\mathbf R_s$, $\mathbf t_s$ | calculated structure factor, symmetry operation | {doc}`structure-factors` |
| $f^\text{IAM}$, $a_i$, $b_i$, $c$ | spherical form factor and its four-Gaussian coefficients | {doc}`structure-factors` |
| $\Delta F$ | the `ABIN` term | {doc}`structure-factors` |
| $F_o^2$, $k$, $x$, $F_c^*$ | measured intensity, overall scale, extinction coefficient, $F_c$ with extinction | {doc}`refinement` |
| $w$, $a$, $b$, $P$ | reflection weight, `WGHT` parameters, weight variable | {doc}`refinement` |
| $R_1$, $wR_2$, $\mathrm{GooF}$ | agreement indices | {doc}`refinement` |
| $\mathbf J$, $\mathbf W$, $\mathbf A$ | Jacobian, weight matrix, normal matrix | {doc}`refinement` |
| $\mathbf v$, $\kappa_{\mathbf h}$, $p$ | missing gradient term, cotangent of $S$, proximal weight | {doc}`refinement` |
| $U_{\mathbf g}$, $\gamma$, $V$ | crystal potential, relativistic factor, cell volume | {doc}`dynamical` |
| $\mathbf M$, $S_g$, $K$, $\psi_g$, $I_g$ | Bloch structure matrix, excitation error, wave number, beam amplitude and intensity | {doc}`dynamical` |

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $\mathbf q$ of {eq}`eq-q` | `formfactory.structure.cell.Cell.q` | none |
| $\mathbf A$, $\mathbf B$ | `formfactory.structure.cell.Cell` | `CELL` card |
| $\mathbf U$ conversion | `formfactory.structure.cell.adp_cif_to_cartesian`, `adp_cartesian_to_cif` | none |
| Mott–Bethe constant $m_e e^2/8\pi\varepsilon_0 h^2 = 0.023934$ Å | `formfactory.structure.constants.MOTT_BETHE` | none |
