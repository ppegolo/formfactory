# Module map

Use {doc}`architecture` to check which modules can import one another and
{doc}`data-flow` to trace a refinement. Each subpackage's `__init__.py` describes its role.

## Where to find the calculations

| Folder | Holds |
|---|---|
| `formfactors/partition` | the atomic partition of the density: free-atom densities, integration grids, Hirshfeld weights, the RI assignment |
| `formfactors/scattering` | the form-factor providers (spherical, ML), the protocols all providers follow, and the loop from the predicted density to the ML form factors |
| `formfactors/structurefactor` | the structure factors of a SHELX model: the sum over atoms and symmetry images |
| `refine/engine/inputs` | what the engine reads: the inputs of a run, and SHELX models prepared from a CIF |
| `refine/engine/refinement` | the least squares: kernel, objective, restraints, minimisers, standard uncertainties, multi-GPU ranks |
| `refine/engine/outputs` | what the engine writes: `.cif` and `.fcf`, the geometry table, maps, statistics, the report |
| `refine/dynamical` | the Bloch-wave model, its data readers and its refinement |

`refine/engine/workflow.py` coordinates input, refinement and output. Start in
`_cli/cli.py` for command-line parsing and `_cli/dropin.py` for `formfactory-shelxl`.

The compiled kernels live in `_kernels_src/kernels.cpp` ({doc}`development`).
Look under `model/data` and `formfactors/partition/data` for parameter tables
and `structure/data` for example structures.
