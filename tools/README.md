# Development scripts

These scripts export the data of the package, rebuild the test fixtures, time the compiled
kernels, compare the engine with SHELXL and build the documentation; `shelxl_remote.py` is the
stand-alone drop-in for a laptop. They are not part of the installed `formfactory` package, and
the module docstring of each says how to run it. The dependency group `tools`
(`pip install . --group tools`) holds the packages they need beyond those of the package.
`publish_docs.py` builds the documentation, which needs the `docs` extra instead
(`docs/src/code/development.md` describes the build):

```console
$ pip install -e ".[docs]"
```

| script | does |
|---|---|
| `export_basis.py` | exports the def2-universal-jfit auxiliary basis from PySCF to `src/formfactory/model/data/def2-universal-jfit.json` |
| `export_free_atoms.py` | exports the free-atom densities of the Hirshfeld promolecule from PySCF to `src/formfactory/formfactors/partition/data/free_atoms.npz` |
| `export_completions.py` | writes the bash, zsh and fish completions of `formfactory` and `formfactory-shelxl` into `completions/` from the parsers of the two commands; the wheel installs them |
| `shelxl_remote.py` | stand-alone ShelXle drop-in for a laptop: runs `formfactory fab` on a host over ssh, then the local SHELXL; standard library only, so it can be copied alone (`docs/src/guides/shelxle.md`) |
| `benchmark_kernels.py` | times the CPU Hirshfeld path with and without the compiled `formfactory._kernels` extension |
| `make_glycine_synthetic.py` | rebuilds the synthetic glycine fixture of `tests/data/glycine` (instructions, tables, `.fab` term and SHELXL `.fcf` files) in a folder given on the command line; the table needs the density model, the `.fcf` files SHELXL |
| `make_tiny_pet.py` | rebuilds `tests/data/tiny-pet.ckpt`, the random-weight PET checkpoint of the tests, from the scaler, composition model and target of the released checkpoint; needs that checkpoint |
| `make_glycine_goldens.py` | rebuilds the electron refinement in `tests/data/glycine/refinements.json`, the `model_*` goldens next to it (outputs of `tests/data/tiny-pet.ckpt`) and `tests/data/dynamical_toy.npz` |
| `make_rigid_group_fixture.py` | rebuilds the rigid-group fixture in `tests/data/rigid` from `tests/data/riders/MORPHINE.ins` and runs the SHELXL refinements the rigid-group tests compare with; needs SHELXL |
| `make_acentric_fixture.py` | rebuilds the acentric L-alanine fixture in `tests/data/acentric` (instructions, reflections and the SHELXL `LIST 6` and `LIST 4` `.fcf` files) from `tests/data/riders/ALA.ins`; needs SHELXL |
| `make_crysalis_fixture.py` | rebuilds the CrysAlisPro reader fixtures in `tests/data/crysalis` from the L-tyrosine data of Zenodo record 16752042 |
| `make_rider_models.py` | rebuilds the riding-hydrogen models in `tests/data/riders` from four COD entries, with the variants and the two files Olex2 saves; needs SHELXL and Olex2 |
| `make_alanine_tutorial.py` | rebuilds the input of the alanine tutorials in `docs/tutorials_data/alanine` from COD entry 1566428; needs SHELXL |
| `_fixture.py` | the SHELXL runs, synthetic reflections and `DISP` cards that the `make_*` scripts share |
| `compare_shelxl.py` | compares the engine's reading of `.ins`/`.hkl` inputs with SHELXL's at zero cycles (structure factors, merged reflections, agreement, parameters, restraints, atoms) and writes a JSON record per input and a summary; needs SHELXL (`docs/src/code/testing.md`) |
| `make_glycine_stored_density.py` | rebuilds the `rho_*` goldens in `tests/data/glycine` (expansion form factors, `ABIN` term, `.fab`, `.tsc`) from the stored density coefficients; with `--coefficients` it first predicts them again, which needs the density model |
| `screens.py` | takes full-page screenshots of pages of the built documentation in headless Chromium, in the light or dark scheme; needs Playwright (`docs/STYLE.md`) |
| `check_licenses.py` | checks that the licences the dependencies and extras declare in their package metadata are compatible with the MIT licence of the package, with `licensecheck`; it exempts `nvidia-*` and `cuda-*` (NVIDIA runtime libraries of CUDA builds of torch, not shipped with formfactory) and does not inspect code or data embedded in the package or a built wheel (`docs/src/code/development.md`) |
| `publish_docs.py` | builds the documentation with the strict build and pushes it to the `gh-pages` branch, which GitHub Pages serves (`docs/src/code/development.md`) |
