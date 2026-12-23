# Python API

Import the names below directly from `formfactory`. Internal modules may change between releases.
PyTorch loads only when you first use a function that needs it.

To see the same progress messages as on the command line, call
`logging.basicConfig(level=logging.INFO)`. The library uses the `formfactory` logger
and installs no handler.

```{eval-rst}
.. currentmodule:: formfactory
```

## Public API

The public API is the set of names exported by `formfactory` itself: the functions, classes
and exceptions below.

- Load models and reflections with {py:func}`load` and {py:func}`example_data`. Use
  {py:class}`Experiment`, {py:class}`Structure`, {py:class}`Atom`, {py:class}`Reflections`
  and {py:class}`Cell` to access the results, or {py:func}`write_hkl` to save reflections.
- Configure a run with {py:class}`Settings` and get a {py:class}`DensityModel` with
  {py:func}`load_density_model`.
- Compute scattering with {py:func}`expansion_form_factors`, {py:func}`iam_form_factors`,
  {py:class}`FormFactors`, {py:class}`StructureFactors` and {py:func}`aspherical_term`.
- Write tables with {py:func}`write_ml_tsc`, {py:func}`write_tsc`, {py:func}`make_fab`
  and {py:func}`write_fab`.
- Handle {py:exc}`FormfactoryError` and {py:exc}`InputError`. The sections below describe
  when each exception is raised.

## Examples

::::{tab-set}

:::{tab-item} Arrays
The form factors of each atom and the aspherical term of each reflection, as arrays:

```python
import numpy as np

import formfactory

experiment = formfactory.load("structure.ins", "structure.hkl")
structure, hkl = experiment.structure, experiment.require_data().hkl
settings = formfactory.Settings.resolve("structure.ins", device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)

q = structure.cell.q(hkl)                                   # (n, 3), 1/Å
ml = formfactory.expansion_form_factors(structure, model, q_max=np.linalg.norm(q, axis=1).max(),
                                        settings=settings)
f = ml(q)                                                   # (n, atoms), complex
delta = formfactory.aspherical_term(structure, hkl, model, settings)   # (n,), complex
```

`delta` is $F_\mathrm{ML} - F_\mathrm{IAM}$, the numbers that `make_fab` writes.
:::

:::{tab-item} Table for Olex2
```python
import formfactory

settings = formfactory.Settings.resolve("structure.ins", device="cpu")
model = formfactory.load_density_model(settings.model, settings.device)
experiment = formfactory.load("structure.ins", "structure.hkl")
formfactory.write_ml_tsc("structure.tsc", experiment.structure, experiment.require_data().hkl,
                         model, settings=settings)
```
:::

:::{tab-item} Aspherical term for SHELXL
This writes `structure.fab` and `structure.fab.json`, and adds the `ABIN` card to `structure.ins`. The reflections are those of `structure.hkl`.

```python
import formfactory

formfactory.make_fab("structure.ins", formfactory.Settings.resolve("structure.ins", device="cpu"))
```
:::
::::

## Conventions

- Scattering vectors `q` are Cartesian, in Å$^{-1}$, and include the $2\pi$: $|q| = 2\pi/d$ and $\sin\theta/\lambda = |q|/4\pi$. `Cell.q(hkl)` converts Miller indices.
- Call a `FormFactors` object with `q` of shape `(n, 3)`. The result is a complex array
  of shape `(n, atoms)` in electrons for X-rays and Å for electron diffraction.
  Columns follow `structure.atoms`. `StructureFactors` and `aspherical_term` sum over
  symmetry images using the positions, displacement parameters and occupancies.
- `iam_form_factors` includes dispersion by default, and `aspherical_term` subtracts the spherical atoms without it, as SHELXL adds dispersion itself.
- To include `NAME.formfactory.yaml`, pass `settings=Settings.resolve("NAME.ins")`. Omitting `settings` skips the structure file even in `make_fab` ({doc}`settings`).
- An argument of the wrong kind, a file that cannot be read and a setting that is not valid raise `InputError` with a one-line message.

## Input and settings

```{eval-rst}
.. autofunction:: formfactory.load
.. autoclass:: formfactory.Experiment
.. autoclass:: formfactory.Structure
.. autoclass:: formfactory.Atom
.. autoclass:: formfactory.Reflections
.. autoclass:: formfactory.Cell
   :members: q, from_parameters, reciprocal, lengths, angles, volume, adp
.. autofunction:: formfactory.write_hkl
.. autofunction:: formfactory.example_data
.. autoclass:: formfactory.Settings
   :members: resolve, record
```

## Density model

```{eval-rst}
.. autofunction:: formfactory.load_density_model
.. autoclass:: formfactory.DensityModel
```

## Form factors

```{eval-rst}
.. autofunction:: formfactory.expansion_form_factors
.. autofunction:: formfactory.iam_form_factors
.. autoclass:: formfactory.FormFactors
   :members: __call__
.. autofunction:: formfactory.aspherical_term
.. autoclass:: formfactory.StructureFactors
   :members: complex_fc, fc_chunk
```

## Tables

```{eval-rst}
.. autofunction:: formfactory.write_ml_tsc
.. autofunction:: formfactory.write_tsc
.. autofunction:: formfactory.make_fab
.. autofunction:: formfactory.write_fab
```

## Errors

Two exceptions are raised, and the command line prints the message of either as one line:

- `InputError` for a file, an option or a setting that is not valid;
- `FormfactoryError` for a missing or failing SHELXL.

```{eval-rst}
.. autoexception:: formfactory.FormfactoryError
.. autoexception:: formfactory.InputError
```
