# From a structure to a form-factor table

A form-factor table translates the predicted density into scattering terms that a refinement
program can use. See {doc}`/concepts` for the workflow and {doc}`conventions` for the Fourier conventions.

## Why spherical atoms fall short

The independent atom model (IAM) assigns each element a spherical form factor
[{ref}`7 <ref-sheldrick2015>`]. It misses the redistribution of electrons in bonds.
In X-ray refinements this often places hydrogen atoms too close to their neighbours.

Two common approaches account for this redistribution.

- **Hirshfeld atom refinement** [{ref}`2 <ref-jayatilaka2008>`, {ref}`3 <ref-capelli2014>`]
  partitions a quantum-chemical density into atoms [{ref}`1 <ref-hirshfeld1977>`].
  Each geometry update requires a new calculation. NoSpherA2 implements HAR in Olex2
  [{ref}`4 <ref-kleemiss2021>`, {ref}`9 <ref-dolomanov2009>`].
- **Multipole databanks** supply parameters for tabulated atom types. They are fast,
  but coverage depends on the available types [{ref}`10 <ref-hansen1978>`,
  {ref}`11 <ref-pichon-pesme1995onb>`, {ref}`12 <ref-dittrich2004asi>`,
  {ref}`13 <ref-jarzembska2012ubdb>`, {ref}`14 <ref-jha2022review>`].

## The density model

formfactory uses a Hirshfeld partition with a machine-learned density. The model predicts
Gaussian coefficients from the geometry, charge and spin multiplicity ({doc}`density`).
The diffraction data influence the prediction through the refined geometry.

Training used about four million isolated OMol25 molecules [{ref}`16 <ref-omol25>`]
at $\omega$B97M-V/def2-TZVPD [{ref}`17 <ref-mardirossian2016>`], fitted to
`def2-universal-jfit` [{ref}`19 <ref-weigend2006>`]. By default, prediction covers the
periodic unit cell, including polarisation by neighbouring molecules. See
{doc}`/guides/validity` for the tested chemistry.

## Diffraction and structure factors

Diffraction gives intensities proportional to $|F(\mathbf h)|^2$, without the phases.
The structure factors are Fourier coefficients of the electron density for X-rays and
of the electrostatic potential for electrons. Each atom contributes its form factor,
thermal motion and phase ({eq}`eq-fc`).

Refinement adjusts positions and displacement parameters to fit the intensities.
$R_1$ measures agreement with the data. $R_\text{free}$ measures agreement on reflections
held out of the fit ({doc}`refinement`).

```{mermaid}
flowchart LR
    S["Structure<br/>(.ins, .hkl)"] --> D["Density<br/>(density model)"]
    D --> P["Atoms<br/>(Hirshfeld)"]
    P --> F["Form factors<br/>f(q) per atom"]
    F --> T["Table<br/>.fab / .tsc"]
    T --> R["SHELXL, ShelXle,<br/>Olex2"]
    F --> E["Engine<br/>(least squares)"]
```

## How a table is built

1. Expand the asymmetric unit using `LATT` and `SYMM`. SHELXL treats an atom within
   0.2 Å of its own symmetry image as occupying a special position. Include it once per site.
2. Predict the periodic density ({eq}`eq-rho`) and correct its electron count
   ({eq}`eq-charge`). Large corrections trigger a {ref}`warning <validity-warnings>`.
3. Partition the density with Hirshfeld weights ({eq}`eq-hirshfeld`). The alternative
   `--partition ri` assigns each basis function to its centre ({eq}`eq-ri`).
4. Fourier-transform the functions on each asymmetric-unit atom. No lattice sum is needed.

### Disorder

For each configuration, combine the ordered atoms with a largest compatible set of
`PART` groups. Two groups clash if any pair of atoms is closer than the sum of their
covalent radii plus 0.4 Å. Each atom takes its form factor from the first predicted
configuration containing it.

A negative `PART` marks a group whose symmetry image is an alternative position.
Keep the original group and consider further images in symmetry-operation order.
Omit an image if an atom clashes with one already present in the same `PART` and
their occupancies sum to at most 1.1.

This decision applies to a whole bonded group with the same `PART`, residue and
occupancy. Full-occupancy atoms retain their images.

## What reaches the refinement

{doc}`/guides/shelxle` and {doc}`/guides/shelxl` use the difference between ML and
spherical structure factors through `ABIN` ({eq}`eq-abin`, {eq}`eq-abin-fc`).
Updates stop when the correction and $R_1$ stabilise or the round limit is reached
({doc}`/reference/tables`).

With Olex2, NoSpherA2 reads a `.tsc` with the form factor of every atom at every symmetry image of every reflection, and Olex2 applies the displacement parameters and the dispersion itself ({doc}`/guides/olex2`).

With the engine, {eq}`eq-fc` and the objective of {eq}`eq-S` are evaluated on a GPU or CPU, with SHELXL weights and restraints, and the standard uncertainties come from the inverse normal matrix ({eq}`eq-esd`; {doc}`/guides/engine`).

For electron diffraction, the same tables hold Mott–Bethe potential form factors ({eq}`eq-mott-bethe`), and dynamical refinement feeds them into a Bloch-wave calculation ({doc}`/guides/electron`, {doc}`/guides/dynamical`).

## In the code

| Step | Function or class | Control |
|---|---|---|
| Density prediction | {py:func}`formfactory.load_density_model`, `DensityModel.predict_systems` (`formfactory.model.model`) | `--model`, `FORMFACTORY_MODEL`; `unit`, `charge`, `multiplicity`, `fragment` ({doc}`/reference/settings`) |
| Hirshfeld or RI atoms | `formfactory.formfactors.partition.hirshfeld.hirshfeld_expansion`, `formfactory.formfactors.partition.ri.RIExpansion` | `partition` (`--partition`) |
| Form factors of a structure | {py:func}`formfactory.expansion_form_factors` | `radiation` (`--radiation`) |
| `.fab` term | {py:func}`formfactory.make_fab`, {py:func}`formfactory.write_fab` | `formfactory fab`, `formfactory-shelxl` |
| `.tsc` table | {py:func}`formfactory.write_ml_tsc` | `formfactory tsc` |
| Least-squares engine | `formfactory.refine.engine.refinement.objective.Objective` | `formfactory refine kinematical` |
