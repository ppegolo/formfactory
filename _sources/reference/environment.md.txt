# Environment variables

Command-line flags override environment variables. Empty variables count as unset. See {doc}`settings` for the full order of precedence.

## Machine settings

| Variable | Used by | Meaning |
|---|---|---|
| `FORMFACTORY_MODEL` | the table commands, `formfactory-shelxl` and the engine | density model; overrides the settings file |
| `FORMFACTORY_SHELXL` | every command that runs SHELXL: `formfactory-shelxl`, `tools/shelxl_remote.py`, `formfactory refine prepare`, and `formfactory refine kinematical` when it asks SHELXL for `DISP` values or its merged list ({ref}`engine-shelxl`) | path of the SHELXL executable; overrides the settings file (else `shelxl` on the `PATH`) |
| `FORMFACTORY_DEVICE` | the table commands, `formfactory-shelxl` and the engine | torch device; overrides the settings file |

## Settings file

| Variable | Used by | Meaning |
|---|---|---|
| `FORMFACTORY_CONFIG` | the table commands, the engine, `formfactory configure`, `tools/shelxl_remote.py` | another settings file in place of `formfactory/config.toml` |
| `XDG_CONFIG_HOME`, `APPDATA` | the table commands, the engine | the base of the default settings file on Linux (`XDG_CONFIG_HOME`, default `~/.config`) and on Windows (`APPDATA`); macOS uses `~/Library/Application Support` |

## Other files and programs

| Variable | Used by | Meaning |
|---|---|---|
| `XDG_CACHE_HOME`, `LOCALAPPDATA` | every command that loads a `.ckpt` checkpoint | the base of `formfactory/`, the folder of the exported models, on Linux (`XDG_CACHE_HOME`, default `~/.cache`) and on Windows (`LOCALAPPDATA`); macOS uses `~/Library/Caches` |
| `ProgramFiles`, `ProgramFiles(x86)` | `formfactory configure` on Windows | the install folders searched for SHELXL and ShelXle |

## Behaviour

| Variable | Used by | Meaning |
|---|---|---|
| `FORMFACTORY_DEBUG` | every command, `tools/shelxl_remote.py` | `1` adds the debug lines to the log and, on an unexpected error, prints its traceback instead of the one-line message |
| `FORMFACTORY_NO_KERNELS` | install and run time | `1` installs or runs without the compiled kernels |
| `FORMFACTORY_SHELXL_TIMEOUT` | every command that runs SHELXL | seconds one SHELXL run may take before it is stopped with an error (default 7200) |
| `FORMFACTORY_PEAK_MEMORY` | `formfactory` | a JSON file to which the command writes the peak GPU memory of PyTorch when it ends |

## Multi-GPU runs and the engine

| Variable | Used by | Meaning |
|---|---|---|
| `RANK`, `LOCAL_RANK` | multi-GPU runs under `torchrun` | the process group of a `--distributed` run; only rank 0 prints the log and writes the files, and rank `LOCAL_RANK` picks the GPU |
| `CUBLAS_WORKSPACE_CONFIG` | `--deterministic` | set to `:4096:8` if not already set, so that cuBLAS is reproducible |
| `TORCHINDUCTOR_CACHE_DIR` | PyTorch, for the engine on the GPU | a persistent `torch.compile` cache ({doc}`/guides/clusters`); read by PyTorch, not by formfactory |
