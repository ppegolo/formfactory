# Checks and builds

Run the same checks locally as the workflows in `.github/workflows`.

## Formatting and linting

```console
$ tox -e format
$ tox -e lint
```

`tox -e format` runs `ruff format` and applies the fixes of `ruff check`. `tox -e lint` installs the package and the `dev` dependency group in its own environment and runs these checks:

| Tool | Checks |
|---|---|
| `ruff` | the formatting, then style, import order and the form of docstrings (rule sets `E`, `F`, `I`, `B`, `UP`, `D`, `ANN`, Google convention) |
| `mypy` | the annotations of the package; every function is annotated |
| `pydoclint` | that the `Args`, `Returns` and `Raises` of each public docstring match the signature and the exceptions the function raises itself ({doc}`conventions`) |
| `lint-imports` | the contracts of `[tool.importlinter]` ({doc}`architecture`) |
| `tools/check_licenses.py` | that the licence of every dependency and extra is compatible with the MIT licence of the package (`licensecheck`, which reads the licences from PyPI) |

`tools/check_licenses.py` screens the dependencies and reads only the licences they declare in their package metadata. It exempts `nvidia-*` and `cuda-*`, the NVIDIA runtime libraries that CUDA builds of torch pull in, under NVIDIA's own licences. They come with the torch build a user installs, and formfactory does not ship them.

It does not inspect code or data embedded in the package (such as the exported basis set and free-atom densities) or a built wheel, so it does not settle what a wheel may redistribute.

Run `tox -e lint` before pushing and fix every finding. The lint job of `.github/workflows/tests.yml` runs the same environment. The versions are pinned in the `dev` dependency group of `pyproject.toml`.

## Building the documentation

```console
$ pip install -e ".[docs]"
$ sphinx-build -W -n --keep-going docs/src docs/build/html
```

The build treats warnings and unresolved references as errors. It runs the
{doc}`gallery </examples/index>` on the CPU using the bundled L-alanine data and
downloads the density model on first use. Allow about two minutes once it's cached.

Edit `docs/examples`. Sphinx regenerates `docs/src/examples` on each build.

Classes that an exported name mentions in an annotation but that no page indexes are listed in `nitpick_ignore_regex` of `docs/src/conf.py`, so a new public name with such an annotation needs an entry there. The build does not validate Mermaid: read each diagram once in the output. `docs/STYLE.md` holds the page conventions.

The pages at <https://ppegolo.github.io/formfactory> are those of the `gh-pages` branch, which GitHub Pages serves. `python tools/publish_docs.py REMOTE` runs the build above from a clean checkout and pushes its output there as one commit that names the commit it was built from.

## Building the kernels

The compiled kernels (`formfactory._kernels`, source in `src/formfactory/_kernels_src/kernels.cpp`) speed up two CPU loops of the Hirshfeld partition: `local_density` and `free_atom_total_own`. They need `cmake` 3.26 or newer, a C++17 compiler, and `nanobind` and `scikit-build-core` as declared in `[build-system]`. `pip install .` builds them. To build them in an editable install, use:

```console
$ pip install nanobind scikit-build-core
$ pip install -e . --no-build-isolation
```

`FORMFACTORY_NO_KERNELS=1` at install time builds a pure-Python wheel, as does a failed CMake configure. At run time the same variable makes `core/native.py` report no extension, and the partition code uses its torch and NumPy paths. `core.provenance` records whether the kernels are in use, and `tools/benchmark_kernels.py` times both paths.

## Scripts in tools/

The scripts of `tools/` export the package data, rebuild the test fixtures, compare the engine with SHELXL and build and publish the documentation. `tools/README.md` lists them, and the module docstring of each says how to run it. `pip install . --group tools` installs what they need beyond the package, except for `publish_docs.py`, which builds the documentation and needs the `docs` extra (`pip install -e ".[docs]"`, as in [Building the documentation](#building-the-documentation)).
