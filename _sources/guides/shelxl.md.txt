# SHELXL

Run `formfactory-shelxl` in place of `shelxl`. It computes the {doc}`aspherical term </concepts>`
from machine-learned (ML) form factors before each SHELXL run. In {doc}`shelxle`, the same
command runs when you press F2.

## Refining with ML form factors

Run `formfactory-shelxl NAME --rounds 10` beside `NAME.ins` and `NAME.hkl` (HKLF 4).
This excerpt shows the final round for the L-alanine files from the {doc}`/quickstart`.

```console
$ formfactory-shelxl ALA --rounds 10
...
formfactory-shelxl: round 3 of 10: SHELXL refines with this term
...
 R1 = 0.0251 for 2372 Fo > 4sig(Fo) and 0.0255 for all 2404 data
...
formfactory-shelxl: converged in round 3 of 10: ALA.res is refined with the term in ALA.fab
```

Single-dash options such as `-t4` and `-b` go straight to SHELXL in the order you give them.
The wrapper rejects unknown double-dash options.

The first run backs up `NAME.ins` as `NAME.ins.orig`. Each round writes the correction to
`NAME.fab`, records its settings in `NAME.fab.json` and adds `ABIN` to the instructions
so SHELXL reads the correction. Between rounds the wrapper copies `NAME.res` to `NAME.ins`.

- **Without `--rounds`**, you get one update and one SHELXL run.
- **At convergence**, SHELXL runs once more with the latest correction. Only updates from
  round two onward can end the loop because the first comparison uses an earlier run.
  See {doc}`shelxle` for the thresholds.
- **At the round limit**, if the model hasn't converged, copy `NAME.res` to `NAME.ins`
  and repeat the command to continue.

Look for the usual SHELXL files (`NAME.res`, `NAME.lst`, `NAME.fcf` and, with `ACTA`, `NAME.cif`).
If SHELXL fails, the wrapper returns its exit status. Ctrl-C stops both programs with status 130.
See {doc}`troubleshooting` for errors such as `BAD AFIX`.

## Writing the term alone

To write the term without running SHELXL, use:

```console
$ formfactory fab NAME
```

This writes `NAME.fab` and `NAME.fab.json` and adds the `ABIN` card to `NAME.ins`.
`formfactory fab NAME.ins` does the same. A subsequent `shelxl NAME` run refines with the term held fixed.

With `--no-abin`, `NAME.ins` is left without the card, and a card that is already there is removed, as in a `.ins` copied from a `.res`. The command-line reference lists the other options ({doc}`../reference/cli`).

## Changing the refinement

You set up the refinement as for plain SHELXL, in `NAME.ins` and on the command line:

| To | Do |
|---|---|
| refine with spherical atoms, for a comparison | copy the original `NAME.ins` and `NAME.hkl` into a separate directory and remove `ABIN`. To retain a {ref}`solvent mask <solvent-masks>`, keep `ABIN` and copy the original `NAME.mask.fab` there as `NAME.fab`. Run `shelxl NAME` in that directory |
| set the number of cycles, or use conjugate-gradient least squares | the `L.S.` or `CGLS` card |
| refine riding hydrogens freely | remove their `AFIX` cards |
| update the weights | replace the `WGHT` card of `NAME.ins` by the one SHELXL suggests at the end of `NAME.res`, and refine again |
| write the CIF with standard uncertainties | the `ACTA` card |
| refine a protein | SHELXL's `-b` option and `BLOC` cards |
| damp free hydrogens that move back and forth between two positions | `damping: 0.5` in `NAME.formfactory.yaml` |

The weights stay fixed between rounds. To update them, copy the suggested `WGHT`
card from after `END` in `NAME.res` into `NAME.ins` ({doc}`/tutorials/alanine-shelxl`).

To refit the weights automatically, use `examples/shelxl_loop.py` from the repository.
By default, the script refits the weights each round, estimates standard uncertainties
in a final round and saves `result.json`. Run `python examples/shelxl_loop.py --help`
for options.

Two kinds of settings apply to both `formfactory fab` and `formfactory-shelxl`:

- The settings of the structure (`radiation`, `partition`, `unit`, `charge`, `multiplicity`, `fragment`, `damping`) are read from `NAME.formfactory.yaml` (or `.yml`) beside `NAME.ins`. The `--help` of both commands lists the keys with an example, and the settings reference describes them ({doc}`../reference/settings`).
- The machine settings (density model, SHELXL path, device) come from `formfactory configure` or from the `FORMFACTORY_*` variables.

For a single call, both commands also take `--model` and `--device`, and `--deterministic` gives identical results on repeated GPU runs.

## How the term works

The `ABIN` card tells SHELXL to read the matching `.fab` file. In this example,
`formfactory fab` wrote the term for the bundled L-alanine data
({ref}`tutorial-data`), with `ALA.res` copied to `ALA.ins`. It adds `ABIN` just
after `UNIT`.

```diff
 SFAC  C  H  N  O
 UNIT    12   28   4   8
+ABIN
```

Rows from the matching `ALA.fab` give the Miller indices `h k l` followed by the real
and imaginary parts of the correction, `A B`.

```text
0 0 2 -2.72972 0.00000
0 0 4 -0.71214 0.00000
0 1 1 0.00000 -0.65845
```

For each reflection $\mathbf h=(h,k,l)$, formfactory computes

$$
\Delta F(\mathbf h)
  = F_\mathrm{ML}(\mathbf h) - F_\mathrm{IAM}(\mathbf h)
  = A+iB.
$$

SHELXL adds $\Delta F$ to its spherical structure factor and keeps that correction
fixed while it refines the model. Between runs, formfactory recalculates $\Delta F$
at the updated geometry. In {doc}`olex2`, the equivalent update uses a table of
atomic form factors. See {doc}`/formulations/structure-factors` and {doc}`/reference/tables`.

```{mermaid}
sequenceDiagram
    participant W as formfactory-shelxl
    participant S as SHELXL
    loop at most --rounds N
        Note over W: reads NAME.ins, NAME.hkl,<br/>NAME.formfactory.yaml
        Note over W: writes NAME.fab, NAME.fab.json,<br/>adds ABIN after UNIT
        W->>S: NAME and SHELXL's options
        S-->>W: NAME.res, NAME.lst, NAME.fcf
        opt another round follows
            Note over W: copies NAME.res to NAME.ins
        end
    end
```

The anomalous-scattering corrections $f'$ and $f''$ depend on the wavelength, and SHELXL has tables for the common laboratory wavelengths only. At any other X-ray wavelength, SHELXL would apply its Mo values. Each update therefore adds `DISP` cards with computed $f'$ and $f''$ after the `SFAC` card, for the elements that have none. For an electron wavelength, it adds none.

## Convergence and standard uncertainties

SHELXL builds its normal matrix from the derivatives of the spherical model and
omits the derivatives of the aspherical correction. The rounds therefore converge
more slowly than a full Hirshfeld atom refinement (HAR), to a point close to the HAR
solution but not on it. On L-alanine at 23 K, the hydrogens end within about one
standard uncertainty of it (X–H rms 4.6 mÅ) and the other atoms within 10⁻⁴ Å.
For the same reason, the standard uncertainties in the CIF are approximate. See
{doc}`deposition`.

A round has converged when the aspherical term changed by less than 1 % since the previous
update and $R_1$ by at most 0.0001; atoms may still move. A model edited between rounds (atoms
added or removed, or their `AFIX`, `PART` or riding $U_\mathrm{iso}$ changed) is judged from the
round after the edit, since SHELXL has not refined it yet.

For a protein, waters and hydrogens that hop between positions keep the term changing from one round to the next. The verdict can then stay `not converged` after $R_1$ has stopped changing. The $R_1$ values of the `since the last update` lines show when that is the case.

(shelxl-reference-sets)=
## Reference sets

Use `R1(Free)` to check agreement with reflections excluded from the fit. Mark those
reflections with batch number `-1` in the last column of `.hkl` and end the `L.S.` or
`CGLS` card with `-1`.

Report the value on the line beginning `formfactory-shelxl: R1(Free) =`.
SHELXL omits the `.fab` correction for held-out reflections, so the value in
`NAME.lst` uses spherical scattering at the refined coordinates.

After refinement, the wrapper runs SHELXL in a temporary directory with
`L.S. 0 -1` and the working and free sets exchanged. SHELXL now treats the
original free reflections as working reflections and includes the correction
for them. Zero cycles keep the refined model fixed, and the wrapper reports
the working-set $R_1$ from that calculation as `R1(Free)`.

(solvent-masks)=
## Solvent masks

A solvent mask from Olex2 or PLATON is also given to SHELXL as a `.fab` file, and SHELXL reads only one `.fab` per job. To combine the two:

1. Rename the mask to `NAME.mask.fab`, beside `NAME.ins`, before the first update. If `NAME.fab` doesn't match the saved record, the run stops ({doc}`troubleshooting`).
2. Refine as usual. Each update writes the sum of the mask and the ML term to `NAME.fab` ({doc}`/reference/tables`).

The mask is not recomputed: it stays at the geometry it was computed for. The term change reported on the convergence line leaves it out. To drop the mask, delete `NAME.mask.fab`.
