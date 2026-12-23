# Electron diffraction

For kinematical electron diffraction, use the same commands as for X-rays. A wavelength below
0.1 Å on the `CELL` card selects electron form factors automatically. To account for multiple
scattering, use the experimental {doc}`dynamical` workflow.

(electron-sfac)=
## Prepare the scattering factors

:::{warning}
Before running `formfactory-shelxl`, `formfactory fab` or `formfactory refine kinematical`,
supply a long-form `SFAC` card with electron scattering factors for every element.
SHELXL uses X-ray coefficients for cards that only list element symbols, regardless of wavelength.
`formfactory tsc` can generate an electron table from a model with either form of `SFAC`.
:::

Olex2 writes cards of the form `SFAC El a1 b1 a2 b2 a3 b3 a4 b4 c ...` in ED mode.
The four-Gaussian coefficients are also given in Table 3 of Peng [{ref}`21 <ref-peng1999>`]
for $\sin\theta/\lambda$ up to 2 Å$^{-1}$. The five-Gaussian coefficients in
*International Tables* Vol. C (Table 4.3.2.2) require a different form.

For H, C, N and O, the cards of the {doc}`glycine tutorial </tutorials/glycine-ed>` can be copied
as they are. After the eight coefficients come four zeros ($c$, $f'$, $f''$ and the absorption
coefficient), the covalent radius and the atomic mass:

```text
SFAC C 0.1361 0.3731 0.5482 3.2814 1.2266 13.0456 0.5971 41.0202 0 0 0 0 =
  0.75 12.011
SFAC H 0.0367 0.5608 0.1269 3.7913 0.236 13.5557 0.129 37.7229 0 0 0 0 0.32 =
  1.008
SFAC N 0.1372 0.3287 0.5344 2.6733 1.0862 10.3165 0.4547 32.7631 0 0 0 0 =
  0.71 14.007
SFAC O 0.1433 0.3055 0.5103 2.2683 0.937 8.2625 0.3923 25.6645 0 0 0 0 0.63 =
  15.999
```

## Refine against electron data

::::{tab-set}
:sync-group: program

:::{tab-item} SHELXL
:sync: shelxl

Run this in the directory containing `m.ins` and `m.hkl`.

```console
$ formfactory-shelxl m --rounds 10
```
:::

:::{tab-item} ShelXle
:sync: shelxle

Set the executable to `formfactory-shelxl`, then open `m.ins` and press F2.
See the {doc}`ShelXle setup <shelxle>` for details.
:::

:::{tab-item} Olex2
:sync: olex2

Olex2 refines in ED mode when the wavelength on the `CELL` card is that of electrons.
Generate the electron table, then load it as the NoSpherA2 source in {doc}`Olex2 <olex2>`.

```console
$ formfactory tsc m.ins m.hkl m.tsc
```
:::

::::

The {doc}`glycine tutorial </tutorials/glycine-ed>` works through a full refinement.

## Set the radiation explicitly

Add `radiation: electron` to `NAME.formfactory.yaml` to override detection from the wavelength
({doc}`../reference/settings`). With `formfactory refine kinematical`, you can also pass
`--radiation electron` on the command line.
