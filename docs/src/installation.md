# Installation

You'll need Python 3.12 or later. Install SHELXL or Olex2 separately if you plan to refine
with either program. The built-in engine can refine prepared inputs on its own. See
{ref}`engine-shelxl` for steps that call SHELXL.

## Installing the package

PyTorch runs the density model. Choose the instructions for your hardware.

::::{tab-set}
:sync-group: device

:::{tab-item} NVIDIA GPU
:sync: cuda

On Linux, pip installs the CUDA build of PyTorch with formfactory:

```console
$ pip install formfactory
```

The CUDA build is several GB. If the environment already has a CUDA build of PyTorch, pip keeps it.
To check that formfactory will use the GPU:

```console
$ python -c "import torch; print(torch.cuda.is_available())"
True
```

If this prints `False`, formfactory selects the CPU by default. For the CUDA install command on
other systems, see the [PyTorch installation instructions](https://pytorch.org/get-started/locally/).
:::

:::{tab-item} CPU only
:sync: cpu

On a laptop or a machine without an NVIDIA GPU, install the CPU build of PyTorch first. It is much
smaller than the CUDA build, and pip keeps it when it installs formfactory:

```console
$ pip install torch --index-url https://download.pytorch.org/whl/cpu
$ pip install formfactory
```

On macOS, `pip install formfactory` alone is enough, because PyTorch has no CUDA build there.
:::

::::

After installation, you can run `formfactory` and `formfactory-shelxl`.

### From the source code

To run the latest code from a clone, make an editable install:

```console
$ git clone https://github.com/ppegolo/formfactory
$ cd formfactory
$ pip install -e .
```

To install the test and lint tools as well, add `--group dev` (pip 25.1 or later).
See {doc}`code/development` for the checks.

When you install from source, pip builds a C++ extension, `formfactory._kernels`, to speed up
form-factor calculations on the CPU. Building the extension requires CMake and a C++17 compiler.
If the build tools are unavailable, or if you set `FORMFACTORY_NO_KERNELS=1` at install time,
pip installs the pure-Python implementation, which gives the same results more slowly. `tools/benchmark_kernels.py` measures the gain on a given machine.

ShelXle on Windows can also send the computation to a Linux workstation with
`tools/shelxl_remote.py` ({doc}`guides/shelxle`).

### Tab completion

Press Tab to complete commands, options and filenames in `formfactory` and
`formfactory-shelxl`. For example, type `formfactory refine kin` and press Tab to
complete `kinematical`.

::::{tab-set}
:::{tab-item} Bash

With [bash-completion](https://github.com/scop/bash-completion#faq) 2.12 or later
enabled, Bash finds the scripts automatically when the environment is active.
If Tab doesn't complete the example above, run these commands after activating
the environment:

```bash
prefix=$(python -c 'import sys; print(sys.prefix)')
source "$prefix/share/bash-completion/completions/formfactory"
source "$prefix/share/bash-completion/completions/formfactory-shelxl"
```
:::

:::{tab-item} zsh

In the environment where you installed formfactory, print the completion directory:

```console
$ python -c "import sys; print(sys.prefix + '/share/zsh/site-functions')"
```

Add the following line to `~/.zshrc` before `compinit`, replacing `DIRECTORY` with
the printed path:

```zsh
fpath=("DIRECTORY" $fpath)
```

If your shell doesn't already run `compinit`, add these two lines immediately below it:

```zsh
autoload -Uz compinit
compinit
```

Restart zsh and activate the environment.
:::

:::{tab-item} fish

In the environment where you installed formfactory, print the completion directory:

```console
$ python -c "import sys; print(sys.prefix + '/share/fish/vendor_completions.d')"
```

Add this line to `~/.config/fish/config.fish`, replacing `DIRECTORY` with the printed
path. Then restart fish and activate the environment.

```fish
set -p fish_complete_path "DIRECTORY"
```
:::
::::

## Setting up

Check the install, then run `formfactory configure` once:

```console
$ formfactory --version
formfactory 0.1.0
$ formfactory configure
```

`formfactory configure` downloads the density model, looks for SHELXL and saves your
{doc}`reference/settings`. The output shows each setting's active value and source.
If the command finds SHELXL, the last line gives the executable path to enter in
{doc}`ShelXle <guides/shelxle>`. To supply the path to SHELXL yourself, see {ref}`install-shelxl`.

An editable install prints the commit after the version, for example `formfactory 0.1.0 (c69d397f)`.

(install-model)=
## The density model

`formfactory configure` has already downloaded the model. This section matters only if you want to
keep one version of the model, use formfactory on a machine without internet, or use a checkpoint of
your own.

The default model is `pet-rho-omol-l`, which always means the latest version of the density model.
When a new version is released, the same command can therefore give slightly different numbers. To
keep the results reproducible, for example for a paper, name the model with its version:
`pet-rho-omol-l:1.0.0`. A named model is
downloaded from Hugging Face (<https://huggingface.co/lab-cosmo/pet-rho>) the first time a command
needs it, and read from the local cache afterwards, without internet. `formfactory fetch-model`
downloads it explicitly and prints its path, size and SHA-256:

```console
$ formfactory fetch-model
/home/USER/.cache/huggingface/hub/models--lab-cosmo--pet-rho/snapshots/.../models/pet-rho-omol-nospin-l-v1.0.0.ckpt (... MB, sha256 ...)
```

To use formfactory on a machine without internet:

1. On a machine with internet, download the model into a folder: `formfactory fetch-model --to DIR`.
2. Copy the file to the offline machine.
3. There, point formfactory to it: `formfactory configure --model /path/to/model.ckpt`.

For a one-off run with a different checkpoint, pass `--model` to that command.

The weights of the model are distributed under the BSD-3-Clause licence. It was trained on the
OMol25 data set [{ref}`16 <ref-omol25>`], distributed under CC-BY-4.0.

## External programs

SHELXL and Olex2 are available separately under their own licences. SHELXL is free for academic
use, and for-profit users are expected to pay a licence fee. Olex2 is freeware under the OlexSys
licence. Install it from the OlexSys site and use it to load tables from
{doc}`formfactory tsc <guides/olex2>`.

(install-shelxl)=
### Getting SHELXL

Install the SHELXL binary for `formfactory-shelxl`. ShelXle is an optional graphical front end.

1. Register at <https://shelx.uni-goettingen.de/>. The registration is free for academics, and the credentials arrive by email.
2. Download the SHELXL binary for your platform. It is a single file, for example `shelxl` for 64-bit Linux.
3. Make it executable, so that formfactory can run it: `chmod +x /path/to/shelxl`.
4. Save the path to the executable.

```console
$ formfactory configure --shelxl /path/to/shelxl
```

If `shelxl` is on your `PATH`, `formfactory configure` finds it without the option.

(choose-device)=
## Choosing a device

The default device (`auto`) uses CUDA if PyTorch detects it and the CPU otherwise.
Use `formfactory configure --device` to save a choice, or pass `--device` to a single command.
Common choices are `cpu`, `cuda`, `cuda:N` for GPU number N and `mps` for an Apple GPU.

A cell whose density prediction does not fit the GPU in one pass is predicted in slices of atoms, with the same result. Several GPUs are used together under `torchrun` ({doc}`guides/clusters`).
