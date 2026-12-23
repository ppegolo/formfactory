# formfactory

Use machine-learned (ML) form factors to refine X-ray or electron diffraction data in SHELXL,
ShelXle or Olex2. formfactory predicts the crystal's electron density and partitions it into
atoms as in Hirshfeld atom refinement (HAR), without a quantum-chemical calculation.

```{raw} html
:file: _static/overview.html
```

The L-alanine deformation map shows where the crystal gains (blue) or loses (orange) electron
density relative to free atoms. The last image shows the density assigned to the carboxylate carbon.

## Getting started

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} Installation
:link: installation
:link-type: doc

Install with pip and run `formfactory configure` once.
:::

:::{grid-item-card} Quickstart
:link: quickstart
:link-type: doc

Refine L-alanine with ML form factors in a few minutes.
:::

:::{grid-item-card} Concepts
:link: concepts
:link-type: doc

See how ML form factors enter a refinement.
:::
::::

## Refine in your program

::::{grid} 1 1 3 3
:gutter: 3

:::{grid-item-card} ShelXle
:link: guides/shelxle
:link-type: doc

Point ShelXle to `formfactory-shelxl` and press refine as usual.
:::

:::{grid-item-card} SHELXL
:link: guides/shelxl
:link-type: doc

Run `formfactory-shelxl` where you would run `shelxl`.
:::

:::{grid-item-card} Olex2
:link: guides/olex2
:link-type: doc

Write a NoSpherA2 table with `formfactory tsc` and refine in Olex2.
:::
::::

Try a {doc}`refinement tutorial <tutorials/index>` with measured data or use the
{doc}`Python examples <examples/index>` to plot form factors and write tables.
Check {doc}`where the model applies <guides/validity>` before refining your own structure.
If you run into an error, see {doc}`guides/troubleshooting`.

The {doc}`experimental engine <guides/engine>` also supports
{doc}`dynamical electron diffraction <guides/dynamical>`.

## Citing formfactory

> P. Pegolo, J. W. Abbott, R. Breznikar, M. Ceriotti and B. Dittrich, *Machine-learned electron
> density as a fast and accurate scattering model for X-ray and electron crystallography*,
> [arXiv:2612.20561](https://arxiv.org/abs/2612.20561) (2026).

:::{dropdown} BibTeX
```bibtex
@misc{pegolo2026machinelearnedelectrondensityfast,
  title         = {Machine-learned electron density as a fast and accurate scattering model for X-ray and electron crystallography},
  author        = {Paolo Pegolo and Joseph W. Abbott and Rok Breznikar and Michele Ceriotti and Birger Dittrich},
  year          = {2026},
  eprint        = {2612.20561},
  archivePrefix = {arXiv},
  primaryClass  = {physics.chem-ph},
  url           = {https://arxiv.org/abs/2612.20561},
}
```
:::

```{toctree}
:hidden:
:caption: Getting started

installation
quickstart
concepts
```

```{toctree}
:hidden:
:caption: Tutorials

tutorials/index
examples/index
```

```{toctree}
:hidden:
:caption: Refinement guides

guides/shelxle
guides/shelxl
guides/olex2
guides/electron
guides/validity
guides/deposition
```

```{toctree}
:hidden:
:caption: Experimental engine

guides/engine
guides/dynamical
guides/clusters
```

```{toctree}
:hidden:
:caption: Theory

formulations/overview
formulations/conventions
formulations/density
formulations/form-factors
formulations/structure-factors
formulations/refinement
formulations/dynamical
formulations/references
```

```{toctree}
:hidden:
:caption: Reference

reference/cli
reference/engine-cli
reference/settings
reference/combinations
reference/tables
reference/environment
reference/python
```

```{toctree}
:hidden:
:caption: Help and development

faq
guides/troubleshooting
code/architecture
code/data-flow
code/modules
code/recipes
code/conventions
code/testing
code/development
credits
```
