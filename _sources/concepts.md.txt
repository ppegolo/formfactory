# Concepts

In the independent atom model (IAM), each atom scatters like a free, spherical atom.
In a crystal, bonding redistributes electrons. formfactory uses a machine-learned (ML)
density to account for bonds, lone pairs and atomic charges.

## How the ML form factors enter a refinement

Refinement adjusts atomic positions and displacement parameters to fit the diffraction data.
As the atoms move, their electron density changes, so the form factors need updating.

```{mermaid}
flowchart LR
    A[model<br>positions, ADPs] --> B[predict the density<br>of the crystal]
    B --> C[form factors or<br>aspherical term]
    C --> D[refine with them<br>held fixed]
    D --> E{changed?}
    E -- yes --> A
    E -- no --> F[converged]
```

The refinement program determines how you supply the new form factors.

- **SHELXL and ShelXle** use a correction for each reflection. With `ABIN` in `NAME.ins`,
  SHELXL adds the **aspherical term** from `NAME.fab` to its calculated structure factors.
- **Olex2** reads atomic form factors from `NAME.tsc` through NoSpherA2.
- **The built-in engine** uses the form factors directly.

Near convergence the density changes little, so a few rounds usually suffice.

## Glossary

Aspherical term
: The difference, for each reflection, between the structure factor computed with ML form factors and
  the one computed with spherical atoms. SHELXL reads it from `NAME.fab`.

Form factor
: For X-rays, the Fourier transform of one atom’s electron density. It gives the scattering
  amplitude as a function of the scattering vector. Its value at zero angle is the number
  of electrons in the atom.

Independent atom model (IAM)
: The standard model of crystallography, in which every atom is spherical and has the density of the
  free atom. It misses the bonding density, the lone pairs and the charges.

Deformation density
: The difference between the predicted electron density and the sum of the densities
  of spherical free atoms. Positive values indicate more electrons, for instance in
  bonds and lone pairs. See the {doc}`examples/index`.

Riding hydrogen
: A hydrogen without position parameters of its own. The refinement program places it at a fixed
  distance from its parent atom and moves it along with the parent. In SHELXL this is written with
  `AFIX` cards; removing them makes the hydrogen free.

X-ray and internuclear distances
: Bonding shifts the electron density maximum of hydrogen towards its parent atom.
  With spherical atoms, X-ray refinements therefore give X–H distances about 0.1 Å
  too short. These are the tabulated “X-ray distances” for riding hydrogens.
  Neutron diffraction measures internuclear distances. ML form factors account for
  the bonding density, so the refined positions can be closer to the nuclei.

$R_1$
: The agreement between measured and computed structure factors, as a percentage: lower is better.

Free set and $R_\mathrm{free}$
: Reserve a subset of reflections (typically 5 %) before refining. Calculate
  $R_\mathrm{free}$ as $R_1$ on this subset alone. For the same free set, a lower
  value indicates better agreement with measurements excluded from the fit.

Cross-validation
: When a data set has no deposited free set, the reflections are split into $k$ groups ("folds"),
  and the refinement is repeated $k$ times, each time leaving one fold out. The held-out $R$ is
  pooled over the folds. Used in the dynamical electron-diffraction refinements (`--folds`).

Anomalous scattering
: Near an absorption edge, atoms scatter X-rays with two small corrections, $f'$ and $f''$, that
  depend on the wavelength. SHELXL has tables for common laboratory wavelengths. For other
  wavelengths, such as at a synchrotron, supply the values with `DISP` cards.

Electrostatic potential (ESP)
: Electrons are scattered by the electrostatic potential of the crystal, which the nuclei and the
  electron density generate together. The electron form factor follows from the X-ray one by the Mott–Bethe formula, which amplifies the
  low-angle reflections and makes electron diffraction very sensitive to the charges of atoms and
  groups.

Kinematical and dynamical refinement
: A kinematical refinement assumes that each electron is scattered once, as for X-rays. Electrons
  are often scattered several times in the crystal, and a dynamical refinement describes this
  multiple scattering with Bloch waves. The {doc}`glycine example <tutorials/glycine-dynamical>`
  compares scattering models using held-out reflections.

Restraint
: A soft condition added to the refinement, such as a target bond length (`DFIX`), a target 1,3
  distance (`DANG`) or similar motion of bonded atoms (`RIGU`). Unlike a constraint, it can be
  violated at a cost.
