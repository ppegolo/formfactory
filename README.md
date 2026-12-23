<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ppegolo/formfactory/main/docs/src/_static/logo-name-dark.svg">
    <img src="https://raw.githubusercontent.com/ppegolo/formfactory/main/docs/src/_static/logo-name-light.svg" width="120" alt="formfactory">
  </picture>
</p>

<p align="center">
  <strong>Machine-learned aspherical form factors for X-ray and electron crystallography</strong>
</p>

<p align="center">
  <a href="https://ppegolo.github.io/formfactory/installation.html"><img src="https://img.shields.io/badge/Python-3.12%2B-3776AB" alt="Python 3.12 or later"></a>
  <a href="https://github.com/ppegolo/formfactory/blob/main/LICENSE"><img src="https://img.shields.io/badge/Licence-MIT-52677D" alt="MIT licence"></a>
  <a href="https://github.com/ppegolo/formfactory/actions/workflows/tests.yml"><img src="https://github.com/ppegolo/formfactory/actions/workflows/tests.yml/badge.svg" alt="Tests"></a>
  <a href="https://arxiv.org/abs/2612.20561"><img src="https://img.shields.io/badge/arXiv-2612.20561-B31B1B" alt="arXiv 2612.20561"></a>
</p>

<p align="center">
  <a href="https://ppegolo.github.io/formfactory/">Documentation</a> ·
  <a href="https://ppegolo.github.io/formfactory/quickstart.html">Quickstart</a> ·
  <a href="https://ppegolo.github.io/formfactory/tutorials/index.html">Tutorials</a> ·
  <a href="https://ppegolo.github.io/formfactory/guides/validity.html">Where the model applies</a> ·
  <a href="#citing-formfactory">Citation</a>
</p>

Use **formfactory** with your existing **SHELXL, ShelXle or Olex2** project.
A machine-learning (ML) model predicts the crystal’s electron density without a
quantum-chemical calculation. formfactory partitions it among the atoms as in
Hirshfeld atom refinement (HAR).

<p align="center">
  <a href="https://ppegolo.github.io/formfactory/">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ppegolo/formfactory/main/docs/src/_static/overview-dark.png">
      <img src="https://raw.githubusercontent.com/ppegolo/formfactory/main/docs/src/_static/overview-light.png" width="760" alt="The refinement program (SHELXL, ShelXle or Olex2) holds the structure model and the X-ray or electron data and passes the geometry to formfactory. An ML model predicts the electron density of the crystal, which is partitioned into Hirshfeld atoms. Their aspherical form factors go back to the refinement program, for a few rounds.">
    </picture>
  </a>
  <br>
  <a href="https://ppegolo.github.io/formfactory/tutorials/alanine-shelxl.html">See it on L-alanine</a>
</p>

## Install

You’ll need Python 3.12 or later. Install SHELXL or Olex2 separately.
On Linux without a GPU, follow the [CPU installation instructions](https://ppegolo.github.io/formfactory/installation.html) first.

```bash
pip install formfactory
formfactory configure
```

`configure` downloads the density model and looks for SHELXL.

## Refine your structure

Start in the directory containing `NAME.ins` and `NAME.hkl` (HKLF 4).

| Program | First steps |
| --- | --- |
| [**SHELXL**](https://ppegolo.github.io/formfactory/guides/shelxl.html) | Run `formfactory-shelxl NAME --rounds 10` for up to ten rounds, stopping at convergence. |
| [**ShelXle**](https://ppegolo.github.io/formfactory/guides/shelxle.html) | Set the SHELXL executable to `formfactory-shelxl`. Press **F2** to update the form factors and refine. |
| [**Olex2**](https://ppegolo.github.io/formfactory/guides/olex2.html) | Run `formfactory tsc NAME.ins NAME.hkl NAME.tsc`. Select the table in NoSpherA2 and regenerate it from the refined model between rounds. |

For electron diffraction, compare the [kinematical](https://ppegolo.github.io/formfactory/tutorials/glycine-ed.html)
and [dynamical](https://ppegolo.github.io/formfactory/tutorials/glycine-dynamical.html)
refinements of α-glycine. The built-in engine (`formfactory refine`) is experimental.
For deposition, use SHELXL or Olex2.

## Licence and credits

formfactory is [MIT licensed](https://github.com/ppegolo/formfactory/blob/main/LICENSE). See [NOTICE](https://github.com/ppegolo/formfactory/blob/main/NOTICE) for third-party code and data.
The density model was trained on OMol25 (CC BY 4.0). Its weights are available under BSD-3-Clause.

The dynamical diffraction method follows Dyngo/Jana2020 by Lukáš Palatinus, Václav Petříček
and co-workers. See [Credits and data](https://ppegolo.github.io/formfactory/credits.html).

## Citing formfactory

If you use formfactory, please cite our preprint.

> P. Pegolo, J. W. Abbott, R. Breznikar, M. Ceriotti and B. Dittrich, *Machine-learned electron
> density as a fast and accurate scattering model for X-ray and electron crystallography*,
> [arXiv:2612.20561](https://arxiv.org/abs/2612.20561) (2026).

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

---

<p align="center">
  <a href="https://github.com/ppegolo/formfactory/issues">Questions and issues</a> ·
  <a href="https://ppegolo.github.io/formfactory/code/development.html">Development</a> ·
  <a href="https://ppegolo.github.io/formfactory/code/testing.html">Tests</a> ·
  <a href="https://github.com/ppegolo/formfactory/blob/main/CHANGELOG.md">Changelog</a>
</p>
