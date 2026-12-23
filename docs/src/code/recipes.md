# Recipes

Choose a recipe by what you want to add. The examples use paths relative to `src/formfactory` unless stated otherwise.

## Adding a setting or a command-line option

| Where should users set the value? | Start here |
|---|---|
| A settings file or environment variable | `KEYS` and `Settings` in `core/settings.py` |
| Only on `fab` or `tsc` | `add_argument` in `_cli/fab.py` or `_cli/tsc.py` |
| A `refine` command or a kinematical `--config` file | `OPTIONS` in `refine/options.py` |

After changing a command or option, run `python tools/export_completions.py` from the
repository root to update the shell completions. The tests check that they match the parsers.

### A setting

For example, the `damping` entry in `KEYS` limits each step to a fraction of the full
coordinate shift. The validator rejects values outside $(0, 1]$.

```python
KEYS["damping"] = Key(
    "move the atoms only this fraction of the way between form-factor updates",
    1.0, float, "structure",
    valid=(lambda value: 0 < value <= 1, "must be in (0, 1]"),
)
```

1. Add the `Key` and a matching `Settings` field. Field order determines the order in `result.json`.
   Put validation in `valid` so file, command-line and Python inputs all follow the same rule.
2. Choose `"structure"` for `NAME.formfactory.yaml` or `"machine"` for `formfactory configure`,
   the settings file and `FORMFACTORY_<KEY>`. Use `locate` to resolve a value before saving it.
   Check `Settings.origins` for the source of each value ({doc}`/reference/settings`).
3. For machine settings, update the independent reader in `tools/shelxl_remote.py`.
   Check parity with `tests/shelxl/test_remote_config_parity.py`.
4. If the setting affects prediction or partitioning, include it in `Settings.prediction`
   so it appears in `NAME.fab.json` and the `.tsc` header.
5. Read the value as `settings.damping` in table commands or `spec["damping"]` in the engine.
6. Update {doc}`/reference/settings`, {doc}`/reference/environment` and any related advice in {doc}`/guides/troubleshooting`.

The table commands read structure settings only from YAML. They share the flags
`--model`, `--device` and `--deterministic` through `add_model_flags` in `_cli/parser.py`.

### A flag of `formfactory fab` or `formfactory tsc`

The parsers of the two commands are plain argparse, written out in `add_parsers` of `_cli/fab.py` and `_cli/tsc.py`. To add a flag:

1. Add it in `add_parsers`. `--no-abin`, `--complete` and `--no-olex2-labels` are options of the command itself, and `--distributed` and the flags of `add_model_flags` sit in the group titled `GROUPS["model"]`.
2. Pass it on from the handler as a keyword argument, as `run_fab(name, given, *, abin, distributed)` (`shelxl/abin.py`), `write_ml_tsc(..., complete=, olex2_labels=)` (`tables/tsc.py`) and `Run(out, device, distributed, deterministic)` take theirs.

A value that `NAME.formfactory.yaml` should also give is a setting instead. `reference/cli.md` runs sphinx-argparse-cli on `build_parser`, so the reference needs no edit.

### An option of the `refine` commands

1. Define the option in `refine/options.py`. Use `_setting` to reuse a `KEYS` entry.
   Use `By` for command-specific fields. For example, `--ff` defaults to `ml` for
   kinematical refinement and is required for dynamical refinement.
2. Add the name to `COMMANDS` in help order for each command that accepts it.
   For `refine kinematical`, this also enables the `--config` key. Explicit flags override the file.
3. Read the resolved value from `EngineSpec`, for example `spec["max_u"]`. Use
   `spec.with_values(...)` for choices that depend on the input, such as radiation.
4. Add options needed in `result.json` to `RECORDED`. Settings are already recorded.
   Mark input paths with `file` so reuse checks compare the file contents.
5. Define any conflicts in `refine/compatibility.py` and update {doc}`/reference/combinations`.
   A test checks the published combinations against the code.

The settings in `spec.settings` depend on the command. During resolution, `keys=`
limits the YAML lookup to options listed in `COMMANDS`. Other settings keep their defaults.

## Adding a table format

Keep file output separate from density prediction. Implement the writer in `tables/` alongside `tsc.py` and `fab.py`.

| Writer | Receives | Receives from |
|---|---|---|
| `write_tsc(path, hkl, form_factors, labels, *, title, binary, anomalous)` | indices `(n, 3)`, complex form factors `(n, atoms)` or a block function `(start, stop)`, atom labels | `form_factors(build, structure, hkl, model, dist=)` (`tables/factory.py`) on `expand_hkl(structure, hkl, complete=)`, block by block, and `table_labels(structure)` |
| `write_fab(path, hkl, delta)` | indices `(n, 3)`, one complex number per reflection | `aspherical_term(structure, hkl, model, settings=)` |

To add a format and its command:

1. Use `form_factors` for atomic form factors and `StructureFactors.complex_fc` for
   structure factors ({doc}`data-flow`). Only `form_factors` should call the underlying
   providers outside their modules (`tests/tables/test_factory.py`). Keep SHELXL-specific
   code in `shelxl/` to preserve the import boundary.
2. Register the parser in `_cli/tsc.py` with `add_parsers`. Reuse `add_model_flags` and set
   `parser.set_defaults(handler=_run, log_prefix="formfactory NAME: ")`.
3. In `_run(args, argv)`, load the structure, resolve settings and call `check_prediction`
   before loading the model. Use `Run` for device and distributed execution, and
   `describe` and `table_title` for provenance.
4. If you create a new command module, register it in `_cli/cli.py` under `build_parser`.
   Add new subpackages to the import layers in `pyproject.toml`.
5. Document the command with an entry in `COMMANDS` of `_cli_parsers.py` and a `{sphinx_argparse_cli}` block in `reference/cli.md`, a line in its command table and a section in `reference/tables.md`. The epilog of `_cli/cli.py` lists the commands by hand.
6. If the writer is a public name, add it to `__all__` and `_LAZY` in `__init__.py` and to `reference/python.md`; `tests/test_public_api.py` compares them.

## Adding a form-factor source

The structure-factor code reads form factors through the protocols of `formfactors/scattering/provider.py`, and `FormFactorTable.tabulator` chooses among them with `isinstance`:

| Protocol | Method | Returns |
|---|---|---|
| `FormFactorProvider` | `__call__(q)`, `q` in Å⁻¹ with the 2π, `(n, 3)` | complex `(n, n_asym)`, a NumPy array or a torch tensor on the device |
| `KindProvider` | `by_type(q)` and `atom_types` | one column per kind, such as an element, which the table gathers per atom |
| `TabulatedFormFactorProvider` | `by_hkl(h)`, `h` the indices of the images | complex `(n, n_asym)` |

Providers that implement one of these protocols already work with `StructureFactors.set_form_factors`
and `Engine`. See `iam_form_factors`, `table_form_factors` and `parts_form_factors` for examples.

1. Implement the provider in `formfactors/scattering/`.
2. Build it in `form_factors` (`tables/factory.py`). Put differences between commands in
   `FormFactorBuild`, including the `q` margin, precision and treatment of missing indices.
   Keep the table commands' defaults there and set engine overrides in `form_factor_build(spec)`.
3. Add the new `--ff` choice to `OPTIONS` in `refine/options.py`, `FormFactorBuild.ff`
   and `form_factors`.
4. Check `refine/compatibility.py` for both engines. For kinematical refinement, check
   `har_rounds`, model loading and convergence in `run_refinement`, and the CIF writer's
   `ff` tag. For dynamical refinement, check `set_form_factors` and the provenance
   recorded in `run_dynamical`.

## Adding a restraint

Work in `refine/engine/refinement/`. Keep the card disabled until the engine can read,
evaluate and count it.

1. Define a record in `restraints.py` and add the default and minimum esds to `ESDS`.
   `shelxl_esd` enforces the minimum.
2. Parse the card in `restraint_cards.py`. Reuse the atom lookup helpers for residues and
   `PART` groups. See `parse_restraints` for positions and `adp_restraint_cards` for ADPs.
3. Store the records on `RefinementProblem` in `problem.py`.
4. Implement the residual in `terms.py` and build a `Term` in `geometry_terms` or `adp_terms`.
   `Objective` divides each residual by its esd and squares it.
5. Check `Term.count` against SHELXL. Override it if one residual does not correspond to
   one restraint. The total goes into `_refine_ls_number_restraints` in the CIF.
6. Add the card to `IMPLEMENTED` in `refusals.py`. Reject unsupported forms in `_card_refusal`.
7. Test the residual and esd under `tests/refine/engine/refinement/`. For comparison with
   SHELXL, extend `SUMMARY`, `COMPONENTS` and, for `MORE 3` output, `LISTED` in
   `tools/compare_shelxl.py`. Add the card to `RESTRAINTS` in
   `tests/refine/engine/test_compare_shelxl.py` and run it with SHELXL.
8. Document supported forms in {doc}`/guides/engine/input` and the residual and minimum esd
   in {doc}`/formulations/refinement`.
