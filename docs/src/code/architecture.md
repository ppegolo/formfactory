# Architecture

Subpackages can import layers below them. Run `lint-imports` to check the contracts
in `pyproject.toml`.

## The layers of the stack

Arrows point from a module to its dependencies. The diagram omits most imports of
`core` and `structure`, which nearly every layer uses.

```{mermaid}
flowchart TB
    cli["_cli<br/>formfactory, formfactory-shelxl"]
    eng["refine.engine"]
    dyn["refine.dynamical"]
    shared["refine: shared modules"]
    shx["shelxl"]
    tab["tables"]
    ff["formfactors"]
    mod["model"]
    st["structure"]
    core["core"]

    cli --> eng
    cli --> dyn
    cli --> shx
    cli --> tab
    eng --> shared
    dyn --> shared
    eng -->|"dispersion, merge, convergence"| shx
    eng --> tab
    dyn --> tab
    shx --> tab
    tab --> ff
    ff --> mod
    mod --> st
    st --> core
```

| Layer | Responsibilities |
|---|---|
| `core` | errors and logging, torch devices and process groups, the settings (`KEYS`, `Settings` and its resolver) and the settings file, provenance, the text files shared with SHELXL, the status of the compiled kernels |
| `structure` | cell, symmetry, geometry, atoms, and the readers and writers of SHELX, CIF and reflection files, the reflection loops of PDB entries' CIFs included |
| `model` | the density model: checkpoint, download and export, auxiliary basis, charge normalisation |
| `formfactors` | the density to per-atom form factors (`partition`, `scattering`), their sum into structure factors (`structurefactor`), and the warnings for structures where the model is weak |
| `tables` | the `.tsc` and `.fab` writers and readers, and the form factors of a run (`FormFactorBuild`, `form_factors`) |
| `shelxl` | SHELXL as a program and the `ABIN` term |
| `refine` | the refinement layer: `engine` (GPU least squares), `dynamical` (Bloch waves), the modules they share, and the options of the `refine` commands with their resolver (`EngineSpec`) and compatibility tables |
| `_cli` | the parser machinery and every command: `formfactory` with its subcommands, and the drop-in `formfactory-shelxl`; the flags of the `refine` commands generated from their option table (`engine_options.py`) |

## The import contracts

The contracts in `[tool.importlinter]` also cover imports inside functions.

- Keep argument parsing in `_cli` and PyTorch out of `core`. The exception for `core.native`
  allows it to load `formfactory._kernels`, which the checker sees as a root package import.
- Table generation and the SHELXL wrapper must work independently of `refine`.
  Building the command parser imports `_cli.refine` without loading the engine or PyTorch.
  `tests/test_boundary.py` checks the intervening `__init__` files too.
- The engine uses SHELXL for dispersion values and merged reflections. It shares the
  convergence test and card checks with the wrapper, but runs independently of the `ABIN` loop.
- Work with the decoded `Structure`. Only the reader and SHELXL adapter scan SHELX text.
  Outside `shelxl`, access to the source text is limited to `refine.engine.inputs.load`,
  `write_res` in `refine.refined` and the included-file list in `_cli.run`.
- Keep the dynamical model independent of the engine. Put shared code in `refine`.
- Inside the engine, `workflow` coordinates `inputs` and `outputs`. Both can import
  `refinement` but neither imports the other. This keeps file handling out of the numerical core.

See {doc}`conventions` for the PyTorch import rules.
