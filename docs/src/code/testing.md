# Tests and golden data

The default tests run on a CPU without a model download, SHELXL or Olex2. Use pip 25.1 or later.

```console
$ pip install -e "." --group dev
$ python -m pytest tests
```

`tox -e tests` runs the same tests with CPU PyTorch in an isolated environment. Pass pytest arguments after `--`.

## Tiers

Run the fast tests while editing, the full suite before pushing and exhaustive checks before a release or after changes to the engine, form factors or compatibility rules.

| Tier | Command | Holds | Time |
|---|---|---|---|
| fast | `python -m pytest tests` | a unit-level check of every module and small engine refinements with the tiny model; no checkpoint, SHELXL, GPU or network | 1.5 min on 4 cores |
| full | `python -m pytest tests -m "not exhaustive"` | the fast tier, the tests that need the checkpoint, SHELXL, a GPU or the workspace data, and those that take a second or more | 9 min on a 24-core workstation with a GPU |
| exhaustive | `python -m pytest tests -m exhaustive` | every case of `test_pairs.py` and the finite differences of the density response along every direction | 6 min on the same workstation |

Use `-m ""` to run all three tiers. Pytest lists missing prerequisites as skips.
Tests outside the selected tier are deselected.

New tests belong in the fast tier by default. Mark tests that need external inputs or take
more than a second with `@pytest.mark.full`. The `model_gated` and `shelxl_gated` helpers
already do this. Reserve `@pytest.mark.exhaustive` for feature pairs and extra numerical checks.

## Running the five tutorials as an acceptance test

The acceptance script runs the {doc}`five tutorials </tutorials/index>` and compares
the results with `docs/acceptance/expected.json`. Choose an empty or new directory.

```console
$ python docs/acceptance/run_acceptance.py /scratch/acceptance --olex2-dir /path/to/olex2
```

To run two of them without Olex2, a GPU or the network, use:

```console
$ python docs/acceptance/run_acceptance.py /scratch/acceptance --examples alanine-shelxl glycine-ed --skip olex2 gpu network
```

Check `logs/` for command output. The report lists each result, its expected value and
tolerance. Skipped groups and missing tools are listed separately. Check these even when
the script succeeds. Exit status 1 means a command failed, a value fell outside tolerance
or a command disappeared from the tutorial.

Runs are deterministic where supported. Pass `--no-deterministic` to disable this.
GPU figures measure peak memory reserved by the process. Set `FORMFACTORY_PEAK_MEMORY=FILE`
to record both allocated and reserved peaks in bytes.

`--write-expected FILE` saves candidate results with default tolerances. Changing the
expected values requires maintainer approval.

| Tutorial | Needs | Time |
|---|---|---|
| alanine in SHELXL | SHELXL, density model | 1 min |
| alanine in Olex2 | `olex2c`, density model | 1 min |
| glycine, kinematical | SHELXL and `olex2c`, density model | 3 min |
| 3UI4 | GPU with 16 GB, network, SHELXL for the last row | 20 min |
| glycine, dynamical | GPU | 5 min |

The whole run takes about 30 minutes on one RTX 4070 Ti SUPER. The Olex2 tutorials run through `docs/acceptance/olex2_loop.py`, which drives `olex2c` and `formfactory tsc` as the pages describe. The X-H distances are compared with the neutron structure COD 7050084, which the script downloads unless `--neutron-cif` gives a file.

## Comparing input handling with SHELXL

`tools/compare_shelxl.py` runs SHELXL with `L.S. 0` and stops the engine before its
first spherical refinement step. This isolates differences in how they read the model.

The comparison covers merged reflections, complex structure factors, agreement indices,
parameter counts, `MORE 3` restraints and the atoms after idealisation. Tolerances
reflect SHELXL's printed precision. Documented differences are reported separately.

```console
$ python tools/compare_shelxl.py OUT --list inputs.txt --workers 8
```

Check `OUT/summary.txt` for rejected inputs and disagreements. `DIFFERS` gives exit
status 1. With `--strict`, a refusal by the engine or by SHELXL does too. Each distinct pair
of resolved `.ins` and `.hkl` paths has its own record in `OUT/records` and work directory.
Each record holds a fingerprint of the instructions, their include files, the reflections,
the `.fab`, the files of the formfactory package and the SHELXL executable. A restart skips
the pairs whose fingerprint is unchanged and compares the others again. The corresponding
tests are `tests/refine/engine/test_compare_shelxl.py` and
`tests/refine/engine/test_compare_shelxl_pairs.py`.

## Regenerating the 3D maps of the alanine tutorial

The interactive maps on {doc}`/tutorials/alanine-shelxl` are two JSON files in `docs/src/_static/maps`, which `docs/src/_static/maps3d.js` draws with 3Dmol.js. Regenerate them after a change of the model or of the refinement. The script needs scikit-image, which the `docs` extra installs. `RUNS_DIR` is the folder that holds the `iam_free` and `ml_free` runs of the tutorial, and `OUT_DIR` is the current directory when it is left out:

```console
$ python docs/tutorials_figures/maps3d.py RUNS_DIR OUT_DIR
```

The script loads the density model like the `formfactory` commands do: `--model` (a name or a checkpoint file), else the `model` setting, else the default. Generate the static previews from the same contours and copy both JSON and PNG files to
`docs/src/_static/maps`.

```console
$ python docs/tutorials_figures/map_previews.py OUT_DIR
```

Open the built HTML directly to see the static images. For interactive views, serve the
build directory over HTTP and allow JavaScript from cdn.jsdelivr.net.

## Layout

`tests/` mirrors `src/formfactory/`, with `cli` for `_cli`. Top-level tests cover
integration, public imports, examples and installed wheels. Look in `conftest.py`
and `helpers.py` for shared fixtures and `tests/data/` for stored inputs.

## Gating

| Needs | How it is gated | Set |
|---|---|---|
| the density checkpoint | markers `model` and `full` (`model_gated` in `tests/_workspace.py`); `pytest_runtest_setup` in `conftest.py` skips the test without a checkpoint: `models/pet-rho-omol-nospin-l-v1.0.0.ckpt` in the workspace, or else the copy that `formfactory fetch-model` left in the download cache | `FORMFACTORY_TEST_WORKSPACE`, the directory that holds `models/`, or run `formfactory fetch-model pet-rho-omol-l` |
| SHELXL | marker `full`; `shelxl_gated` skips without a binary | `FORMFACTORY_SHELXL`, or `shelxl` on the path |
| a GPU | marker `full` and `skipif` on `torch.cuda.is_available()` | |
| the workspace data | marker `full`; the test skips without its files | `FORMFACTORY_TEST_WORKSPACE` |
| the compiled kernels | `test_kernels.py` skips when `formfactory._kernels` is absent | |
| the documentation next to the tests | `test_public_api.py` skips the page check when `docs/src` is absent | |

`python -m pytest tests -m "not (model or exhaustive)"` runs the full tier without the checkpoint tests. `-m model` runs only them and fails, in place of skipping, when the checkpoint is missing. Without `FORMFACTORY_TEST_WORKSPACE` there is no workspace, and the tests that read the workspace data skip. The checkpoint lookup never downloads: it takes the workspace file if the variable is set and the file exists, and otherwise the cached copy. The `fake_shelxl` fixture is an executable that stands in for SHELXL for the drop-in tests, and an autouse fixture makes `os.exec*` raise so that a drop-in call that is not mocked cannot replace the test process.

## The tiny models

Choose the fixture according to what the test needs to establish.

- **Interface and charge projection** — `tiny_model` supplies random equivariant coefficients
  with the expected charge, spin and neighbour-list interface. Its predictions have no physical meaning.
- **Export and batched prediction** — `tiny_pet` exports `tests/data/tiny-pet.ckpt`.
  This small random PET matches the released checkpoint layout. Its stored outputs stay
  stable across model releases. See `tools/make_tiny_pet.py`.
- **Numerical table checks** — `StoredDensity` in `tests/helpers.py` returns the glycine
  coefficients from `rho_coeffs.npy`.
- **Physical results** — Use the released checkpoint for claims such as a lower $R_1$
  than the spherical refinement.

## Golden data

The glycine fixture in `tests/data/glycine` is synthetic: an alpha-glycine-like model with random displacements, and F² computed from it with noise from a fixed seed.

| Files | Pin | Check | Rebuilt by |
|---|---|---|---|
| `m.ins`, `m08.hkl`, the other instruction files, `mask.fab`, `ml08.tscb` | the inputs: models, reflections, a solvent-mask term, the ML table that made `m08.hkl` | every test of the engine and the tables | `tools/make_glycine_synthetic.py` |
| `*.fcf` | SHELXL `LIST 4` and `LIST 6` output on those inputs | the engine and the `ABIN` term against SHELXL | the same, with `--shelxl` |
| `refinements.json`, keys `iam` and `ml_table` | CPU refinements with spherical atoms and with the stored ML table: R factors and parameters | `test_golden.py`, `test_wheel_smoke.py` | `FORMFACTORY_REGENERATE_GOLDEN=1 python -m pytest tests/test_golden.py` |
| `refinements.json`, key `electron`; `model_table.npz`, `model_gradient.npy`, `model_gradient_hirshfeld.npy`, `model_abin.npy`; `tests/data/dynamical_toy.npz` | an electron refinement; the ML table, the exact gradient of the RI and of the Hirshfeld partition and the `ABIN` term from the tiny PET; the dynamical model of a two-atom toy crystal | `test_golden.py` | `tools/make_glycine_goldens.py` |
| `rho_coeffs.npy`, `rho_table.npz`, `rho_abin.npy`, `rho.fab`, `rho.tsc` | tables computed from stored coefficients | `test_golden_table.py`, to 1e-10 | `tools/make_glycine_stored_density.py` |
| `tests/data/density_arrays.npz` | arrays of the Hirshfeld expansion, the atomic grids, the basis integrals and the predicted coefficients | `_golden.check` | `FORMFACTORY_REGENERATE_GOLDEN=1` |

`tests/data/golden.sha256` holds the sha256 of every file under `tests/data` except the `README` files, and of the Jana2020 deposit in `docs/tutorials_data/glycine-dynamical` that `test_glycine_forward.py` reads. `test_golden_integrity.py` hashes them and fails on a mismatch, a missing file, or a file under `tests/data` that is not in the list.

:::{important}
Golden and regression data are never added or regenerated to make a test pass, and an existing test is never edited to make it pass, without the maintainer's approval. A failure of `test_golden_integrity.py` is reported to the maintainer with the differing hashes. A deliberate change of the numerics regenerates the files in the same commit as their hashes in `golden.sha256`, with a note in the commit message.
:::
