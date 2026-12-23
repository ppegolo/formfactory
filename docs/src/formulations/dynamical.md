# Dynamical diffraction (experimental)

The {doc}`dynamical engine </guides/dynamical>` follows Dyngo and Jana2020
[{ref}`24 <ref-palatinus2015theory>`, {ref}`25 <ref-palatinus2015tests>`,
{ref}`26 <ref-jana2020software>`]. Beam selection and rocking curves follow the
continuous-rotation conventions of Klar *et al.* [{ref}`27 <ref-klar2023>`].

## The crystal potential

For dynamical electron diffraction, the intensities are not $|F_c|^2$ but come from the Bloch-wave
solution of the crystal in a given orientation and thickness. The electron structure factors of
{eq}`eq-fc`, built with the form factors of {eq}`eq-mott-bethe`, give the Fourier coefficients of the
crystal potential:

$$
U_{\mathbf g} = \frac{\gamma\,F^{e}(-\mathbf g)}{\pi V} = \frac{\gamma\,F^{e}(\mathbf g)^{*}}{\pi V}
$$ (eq-potential)

with $V$ the cell volume (Å$^3$) and $\gamma=1+eU/m_0c^2$ the relativistic factor of the accelerating
voltage. The potential is expanded as $U(\mathbf r)=\sum_{\mathbf g}U_{\mathbf g}\,e^{+2\pi i\,\mathbf g\cdot\mathbf r}$,
while the structure factor carries $e^{+i\mathbf q\cdot\mathbf r}$ ({doc}`conventions`), hence the
conjugate. The choice matters for a non-centrosymmetric crystal, where the other one gives the
intensities of the opposite enantiomorph.

## The Bloch matrix

The implementation is independent, written in PyTorch with automatic differentiation ({doc}`/credits`). For every frame, a block of integration points along the rotation
has its own set of beams $\{\mathbf{g}\}$: the reflections with $|\mathbf{g}| \le g_\mathrm{max}$
and an excitation error $|S_g| \le$ `--sg-matrix` at some point of the block. The structure matrix is

$$
M_{gg} = S_g, \qquad M_{gh} = \frac{U_{g-h}}{2K}, \qquad
S_g = \mathbf{g}\cdot\mathbf{n} - \frac{|\mathbf{g}|^2}{2K}, \qquad K = \frac{1}{\lambda},
$$ (eq-dyn-matrix)

with $\mathbf n$ the unit vector antiparallel to the incident wave vector, so that
$S_g=(K^2-|\mathbf k+\mathbf g|^2)/2K$ for $\mathbf k=-K\mathbf n$, and the Fourier coefficients of the crystal potential
$U_g$ of {eq}`eq-potential` in Å$^{-2}$ ($\gamma$ is 1.3914 at 200 kV). Absorption adds an absorptive potential
proportional to the elastic one, $U_g \to U_g(1 + ia)$ (`--absorption`), and with absorption the diagonal also holds
$U_0(1+ia)/2K$, whose imaginary part is the mean absorption (its real part shifts only the common phase). The transmitted beam is beam 0, and the
amplitude of beam $g$ after a thickness $t$ is the first column of a matrix exponential,

$$
\psi_g(t) = \left[\exp(2\pi i\, \mathbf{M}\, t)\right]_{g0}
= \left[\mathbf{C}\, e^{2\pi i \boldsymbol{\Lambda} t}\, \mathbf{C}^{\dagger}\right]_{g0},
\qquad I_g = |\psi_g|^2,
$$ (eq-dyn-bloch)

where $\mathbf{M} = \mathbf{C}\boldsymbol{\Lambda}\mathbf{C}^{\dagger}$ is the eigendecomposition of the
Hermitian matrix, which is the eigenproblem of the Bloch waves. Without absorption the matrices are solved
with `eigh` (`--solver eigh`, the default). With absorption the potential part is $(1+ia)$ times a Hermitian matrix, so $\mathbf M$ is not Hermitian, and the exponential is
taken directly, as it is with `--solver matrix_exp`. The exponential is also taken for a matrix with nearly degenerate eigenvalues and, with a warning, for a batch on which `eigh` fails. With a warning too, it is taken for a matrix whose eigenvectors miss $\|\mathbf{M}\mathbf{C} - \mathbf{C}\boldsymbol{\Lambda}\| \le \sqrt{\epsilon}\,\|\mathbf{M}\|$ or $\|\mathbf{C}^{\dagger}\mathbf{C} - 1\| \le \sqrt{\epsilon}$. The batched complex `eigh` of cuSOLVER 11.7.1 (CUDA 12.6) returns such eigenvectors for part of a batch.
Beams outside the set are left out, not folded in as Bethe potentials.

In the thin-crystal limit {eq}`eq-dyn-bloch` reduces to the kinematical
$I_g = (\pi t |U_g|/K)^2\,\mathrm{sinc}^2(\pi t S_g)$, and for two beams at $S_g = 0$ to the Pendellösung
$I_g = \sin^2(\pi t |U_g|/K)$. The intensities are averaged over the thickness profile and the beam spread
(`--thickness-profile`, `--mosaic`).

## Least-squares refinement

As in Jana2020, the engine minimises $\sum w\,(F_o - \sqrt{s_f I_c})^2$.
Each frame has one scale $s_f$, fitted in closed form. The weights are
$w = [\sigma^2(F_o) + (0.01 F_o)^2]^{-1}$.

The conversion from intensity to amplitude follows [{ref}`27 <ref-klar2023>`].

| Intensity | $F_o$ | $\sigma(F_o)$ |
|---|---|---|
| $I < 0.01\,\sigma(I)$ | $0$ | $5\sqrt{\sigma(I)}$ |
| Otherwise | $\sqrt I$ | $\sigma(I)/(2F_o)$ |

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $U_{\mathbf g}$ of {eq}`eq-potential` | `formfactory.refine.dynamical.model.DynamicalModel` (`electron_structure_factors`, `potential_grid`) | `--ff {iam,ml,table}` |
| $\gamma$ | `formfactory.refine.dynamical.bloch.relativistic_gamma` | wavelength of the `CELL` card |
| $S_g$ | `formfactory.refine.dynamical.bloch.excitation_errors` | `--g-max`, `--sg-matrix` |
| $\psi_g$, $I_g$ | `formfactory.refine.dynamical.bloch.bloch_amplitudes`, `formfactory.refine.dynamical.solver.BlochSolver` | `--absorption`, `--block`, `--precision` |
| $F_o$, $\sigma(F_o)$, $w$ | `formfactory.refine.dynamical.bloch.observed_amplitudes`, `formfactory.refine.dynamical.model.DynamicalModel.weights` | none |
| thickness and beam-spread averaging | `formfactory.refine.dynamical.solver.BlochSolver` | `--thickness-profile`, `--mosaic` |
