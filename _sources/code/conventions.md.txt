# Coding conventions

Check these conventions in review. The automated checks cover only part of each rule.

## Keeping Torch out of the import path

`import formfactory`, every module of `core`, and `formfactory._cli.cli` (with everything it imports) must not import torch. Building the parser, `formfactory --help` and `formfactory configure` then run without loading it.

The rule is kept in three ways:

- The names of `formfactory` that need torch are listed in `_LAZY` in `__init__.py` and resolved by the module-level `__getattr__` on first lookup.
- A command handler imports its torch-dependent modules inside its body.
- Torch is imported at module level only in the modules that compute with it, and a torch-free module imports those inside the function that uses them.

Two tests check the rule, which `import-linter` does not: `test_importing_the_package_does_not_import_torch_or_refine` in `tests/test_public_api.py` and `test_building_the_parser_does_not_import_torch` in `tests/cli/test_cli.py`. A new top-level import of a module that imports torch, from a module on the import path of the package or the parser, fails them. To see which modules import torch at module level, use:

```console
$ grep -rl "^import torch" src/formfactory
```

## Function-local imports

Keep imports inside functions for either of these reasons.

| Reason | Example |
|---|---|
| defer torch or a heavy library (`gemmi`, `huggingface_hub`, `metatomic`, `metatrain`, `vesin`) | `load_density_model` in the handlers; `gemmi` in `structure/cif.py` |
| let a test replace the name where it is looked up | `run_shelxl` in `_cli/dropin.py` (tests set `shelxl.program.run_shelxl`), `shelxl_disp` in `refine/engine`, `model_file` in `_cli/cli.py` and `shelxl/abin.py`, the `run_*` of the two workflows in `_cli/refine.py` |

Moving such an import to the top of the module changes what a test patch reaches. The import-linter contracts read function-level imports as well, so a local import does not hide an edge.

## Docstrings

Use Google-style docstrings for public functions and methods. Include `Args`, `Returns`
and `Raises` where applicable. Keep types in annotations. Document constructor arguments
on the class and give each private helper a one-line summary.

`ruff` (convention `google`) checks the form, and `pydoclint` checks that the sections match the signature and the `raise` statements of the function itself. Tests are exempt. In the documentation, the roles `{py:func}` and `{py:class}` name only the objects of `formfactory.__all__`; other names go in backticks.

## Errors

| Raise | When |
|---|---|
| `InputError` | a file, an option or a setting that the user can correct; `UnsupportedModel` is a subclass for a SHELX instruction, or a combination, that the command cannot handle |
| `FormfactoryError` | another failure the user can act on, such as a SHELXL that cannot be run or wrote nothing |

The `reported` wrapper in `core/errors.py` prints a one-line message for
`FormfactoryError` and exits with status 1. `formfactory-shelxl` sends it to standard
output so ShelXle can display it. Ctrl-C reports `interrupted` and exits with status 130.

For unexpected exceptions, set `FORMFACTORY_DEBUG=1` to get the full traceback.
Use `logging.getLogger(__name__)` in library modules. Commands attach handlers with `to_stream`.
