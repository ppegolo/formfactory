# ShelXle

Set ShelXle's SHELXL executable to `formfactory-shelxl`. Each time you press F2,
formfactory updates the {doc}`aspherical term </concepts>` and runs SHELXL.
We tested this setup with ShelXle 1.0.1552. You can also use the wrapper in WinGX or a script.

## Setting up ShelXle

```console
$ formfactory configure
```

The command finds SHELXL, downloads the density model and ends with the line `Set the SHELXL path in ShelXle to: …/formfactory-shelxl`. If SHELXL is not found, run it again with `--shelxl /path/to/shelxl`. (`formfactory-shelxl --configure` does the same as `formfactory configure`.)

Then point ShelXle to the printed path:

1. In ShelXle, open the SHELX menu and choose "Specify SHELXL runtime options".
2. Paste the printed path into "Full path to executable".
3. Leave "Commandline options" as it is.

ShelXle may start without your shell's environment variables. That's why the wrapper
reads its settings from `formfactory/config.toml` in your user configuration directory
({doc}`../installation`).

`formfactory configure` takes three options:

- `--shelxl PATH` for the SHELXL executable, if it is not found;
- `--model FILE` for a density model file, on a machine without internet;
- `--device cpu` to predict on the CPU and leave the GPU free.

The variables `FORMFACTORY_MODEL`, `FORMFACTORY_SHELXL` and `FORMFACTORY_DEVICE` override the settings file ({doc}`../reference/settings`).

## Refining until converged

1. Open the `.res` or `.ins` file and press F2. Each click updates the aspherical term
   and runs the `L.S.` cycles in your file. The first update downloads the model if needed.
   Later updates work offline.
2. When SHELXL finishes, click "Load refinement results".
3. Press F2 again to update the term at the new coordinates. From the second click on,
   look for `converged` at the end of the comparison line. Load the final results too.

```text
formfactory-shelxl: aspherical term for 10 atoms, 617 reflections (xray, pet-rho-omol-nospin-l-v1.0.0.ckpt) in 19.1 s
formfactory-shelxl: since the last update: largest shift 0.0005 Å (H4), aspherical term changed by 0.0 %, R1 0.0206 to 0.0205; converged
```

At convergence, the term has changed by less than 1 % and $R_1$ by at most 0.0001.
Individual atoms can still move, particularly waters and hydrogens in proteins.

- For `not converged`, check which threshold was exceeded. Load the results and repeat.
- `convergence not judged` means the model was edited since the last update (atoms added or
  removed, or their `AFIX`, `PART` or riding $U_\mathrm{iso}$ changed), the settings or density
  model changed, a previous term is missing, or one of the models lacks a SHELXL $R_1$. After an
  edit, the next click judges the edited model.
- `no comparison with the last update` means SHELXL hasn't refined this input since the
  last update. Check that you loaded the results before pressing F2 again.

The line also reports two changes, stored in `NAME.fab.json` under `since_last`:

- the largest shift of any atom, hydrogens included, measured before `damping`;
- the relative change of the aspherical term: the root mean square of the difference over that of the new term, on the reflections both updates share, without a solvent mask.

A few points concern the results:

- The standard uncertainties of the CIF are approximate. The deposition guide explains how they are obtained ({doc}`deposition`).
- With a reference set, report the value on the line beginning `formfactory-shelxl: R1(Free) =`.
  This value includes the aspherical correction for the free reflections ({ref}`shelxl-reference-sets`).
- A failure shows as one line starting with `formfactory-shelxl:` and no SHELXL output. The troubleshooting page lists the messages ({doc}`troubleshooting`).

To repeat the clicks from a terminal, run `formfactory-shelxl NAME --rounds 10` in the directory of `NAME.ins`, as described in the SHELXL guide ({doc}`shelxl`).

## What runs when you press F2

```{mermaid}
sequenceDiagram
    participant X as ShelXle
    participant W as formfactory-shelxl
    participant S as SHELXL
    X->>W: NAME (as for SHELXL)
    Note over W: reads NAME.ins, NAME.hkl,<br/>NAME.formfactory.yaml
    W->>W: formfactory fab NAME
    Note over W: writes NAME.fab, NAME.fab.json,<br/>adds ABIN after UNIT
    W->>S: same arguments
    S-->>X: output, NAME.res, NAME.lst, NAME.fcf
```

## Returning to spherical refinement

In ShelXle's runtime options, change the executable back to SHELXL. Before pressing F2,
check the `ABIN` card. If you leave it in place, SHELXL will read the last `NAME.fab`,
including the aspherical correction.

- **Without a solvent mask**, delete `ABIN`.
- **To keep a solvent mask**, leave `ABIN` in place. In a separate copy of the project,
  replace `NAME.fab` with a copy of the original `NAME.mask.fab`. Open that copy of the
  project in ShelXle.

## What to watch for

Most refinements need nothing special, but a few cases behave differently:

- Use plain SHELXL for `HKLF 5` or neutron data (`NEUT`). For `HKLF 4`, twins with any
  number of components are supported (`TWIN`).
- For electron data, check that the `CELL` wavelength is below 0.1 Å or set
  `radiation: electron` in `NAME.formfactory.yaml`. Supply the
  {ref}`electron scattering factors <electron-sfac>` before pressing F2.
- If SHELXL needs to generate missing hydrogens with `HFIX`, the first run uses spherical
  atoms. Load the results and press F2 again for the first aspherical correction.
- A solvent mask from Olex2 or PLATON must be renamed from `NAME.fab` to `NAME.mask.fab` before the first click ({ref}`solvent-masks`).
- "Try to refine until WGHT converges" and the twin test run the executable up to ten and six times, and every run computes the form-factor update again.
- The Stop button ends the program ShelXle started: SHELXL itself on Linux and macOS, but only the wrapper on Windows.
- For structures with more than 300 atoms, allow several minutes and a few GB of memory per update.

## Refining on a laptop with a remote computation

On a laptop without a GPU, the update of a large structure is slow. The script `tools/shelxl_remote.py` lets you keep ShelXle and SHELXL on the laptop while the aspherical term is computed on a workstation or cluster login node over ssh. It is a single file of the repository, not part of the installed package, and uses only the Python standard library. The two machines need:

- the laptop: Python 3.9 or later, OpenSSH and SHELXL;
- the workstation: formfactory (the density model is downloaded on first use), and no SHELXL.

First, get the script:

```console
$ curl -L -o shelxl_remote.py https://raw.githubusercontent.com/ppegolo/formfactory/main/tools/shelxl_remote.py
$ chmod +x shelxl_remote.py
```

Alternatively, copy `tools/shelxl_remote.py` from the formfactory repository.

Next, set up a passwordless ssh key, because ShelXle cannot answer a password prompt:

1. run `ssh-keygen`;
2. run `ssh-copy-id HOST`;
3. check that `ssh -o BatchMode=yes HOST true` succeeds.

Entries in `~/.ssh/config` (alias, user, jump host) are used. Then configure the script once:

```console
$ ./shelxl_remote.py --configure --host HOST \
    --remote-command "/path/on/workstation/bin/formfactory fab" --shelxl /path/to/shelxl
```

Give a full path in `--remote-command`, because ssh starts it without the login environment. `--shelxl` is the laptop's SHELXL; without it, `FORMFACTORY_SHELXL` is used, or `shelxl` on the path. The command tests the connection and prints the path to enter in ShelXle. On Windows, that path is `shelxl_remote.bat`, a launcher written beside the settings file.

From then on, each click goes through these steps:

1. The script sends `NAME.ins` and its `+file` includes to the workstation under
   `--remote-dir` (default `~/.cache/formfactory-remote`). It also sends `NAME.hkl`,
   `NAME.fab`, `NAME.mask.fab` and `NAME.formfactory.yaml` (or `.yml`) when they change.
   If you remove the correction, mask or settings file on the laptop, the script removes
   its remote copy too. If `+file` selects `file.rests` on the laptop, the script removes
   any stale `file` on the host that would take precedence. A missing include stops the
   call before anything is sent.
2. `formfactory fab NAME` runs there, with its output streamed to ShelXle.
3. `NAME.fab`, `NAME.ins` and `NAME.fab.json` are copied back. If the command failed, the
   wrapper keeps its output and any returned files in a new `NAME.remote-failed` folder,
   appends a suffix if that name is taken, and reports the folder before exiting with the
   command's status. If an input changed on the laptop during the run, nothing is copied
   back and the call stops before SHELXL.
4. The laptop's SHELXL runs and takes over the process, so "Finish" and "Stop" act on it as usual.

The model and device are those set by `formfactory configure` on the workstation.
