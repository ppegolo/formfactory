# The predicted density

The point-edge transformer (PET) [{ref}`36 <ref-pet2023>`] described by Abbott *et al.*
[{ref}`35 <ref-abbott2026>`] is distributed as a metatrain checkpoint and runs as a metatomic
model [{ref}`37 <ref-bigi2026metatensor>`]. It predicts coefficients in the atom-centred
`def2-universal-jfit` auxiliary basis [{ref}`19 <ref-weigend2006>`].

$$
\rho(\mathbf r) = \sum_{A}\sum_{P\in A} c_P\,\chi_P(\mathbf r-\mathbf R_A)
$$ (eq-rho)

where $A$ runs over the atoms (all lattice images of the cell for a periodic system), $\chi_P$ are the
contracted Gaussian auxiliary functions of atom $A$ with real solid-harmonic angular parts, and $c_P$ are the coefficients the model
returns. The functions $\chi_P$ follow the PySCF order and normalisation. When a def2 effective core
potential replaces core electrons [{ref}`18 <ref-weigend2005>`], $\rho$ describes the remaining electrons.

## Electron-count normalisation

Only the $\ell=0$ functions have a non-zero integral $S_P=\int\chi_P\,\mathrm d^3r$, so the predicted
density integrates to $\sum_P S_P c_P$. Every prediction is shifted to the electron count of the formula
by the smallest correction in a chosen metric, where $\mathsf{S}$ is the vector of the $S_P$:

$$
\mathbf c' = \mathbf c + \frac{\Delta N}{\mathsf S^{\mathsf T}\mathbf d}\,\mathbf d,
\qquad \Delta N = N_e - \mathsf S^{\mathsf T}\mathbf c,
\qquad \mathbf d = \mathsf M^{-1}\mathsf S
$$ (eq-charge)

where $N_e$ is the electron count (the sum of the effective nuclear charges $Z-n_\text{core}$ minus
the net charge). The correction $\delta\mathbf c=\mathbf c'-\mathbf c$ minimises
$\delta\mathbf c^{\mathsf T}\mathsf M\,\delta\mathbf c$ under the constraint $\mathsf S^{\mathsf T}\delta\mathbf c=\Delta N$, the charge constraint of variational density fitting [{ref}`41 <ref-dunlap2010>`]. The metric $\mathsf M$ is the
block-diagonal one-centre Coulomb matrix $J_{PQ}=(P|Q)$ of each atom, so the correction is solved
one atom at a time.

A shift $|\Delta N|>\max(0.5,\,0.003\,N_e)$ electrons is still applied but logged as a warning, since it
usually means a wrong formula or missing hydrogens. With `unit=cell`, the default, oxygens without bonded
atoms (waters deposited without hydrogens) are left out of the prediction and scatter as the spherical
atoms of the IAM table ({doc}`../guides/validity`). With `unit=molecule` each such oxygen is a molecule of
its own, and its density is corrected to eight electrons whatever the `charge`. `DensityModel.predict_systems`
corrects every such oxygen of a system in this way, apart from the rest of the system.

## In the code

| Quantity | Function or class | Control |
|---|---|---|
| $\rho$, $c_P$ | `DensityModel.predict_systems` (`formfactory.model.model`), {py:func}`formfactory.load_density_model` | `--model`; `unit`, `charge`, `multiplicity`, `fragment` |
| $\chi_P$ | `formfactory.model.basis.AuxBasis`, `element_basis` | none |
| $S_P$ | `formfactory.model.charge.s_integrals` | none |
| $\mathbf c'$ of {eq}`eq-charge` | `formfactory.model.charge.normalize_charge`, `atom_coulomb_direction` | none |
| $N_e$, $Z-n_\text{core}$ | `formfactory.model.charge.electron_count`, `formfactory.model.basis.effective_charge` | `charge` |
| warning threshold | `formfactory.model.charge.max_shift` | none |
