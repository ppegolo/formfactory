# Engine input

Supply a SHELX model (`.ins` or `.res`) and reflections (`.hkl`, `HKLF 4`).
For an Olex2 CIF with embedded reflections, pass the CIF directly. The engine extracts
`input.ins`, `input.hkl` and any solvent mask (`input.fab`) into the run directory.
For other CIFs, see the {ref}`conversion command <engine-refine>`.

(engine-shelxl)=
## When the engine uses SHELXL

For X-ray inputs that already supply dispersion values for every element (`DISP` or long-form
`SFAC`), the kinematical engine can run independently. If values are missing, formfactory computes
them at wavelengths outside SHELXL's tabulated ranges and calls SHELXL inside those ranges.
Electron models need long-form `SFAC` cards with {ref}`electron scattering factors <electron-sfac>`.
In either case, requesting `--merge shelxl` calls SHELXL for the merged reflection list.

## Supported instructions

| Group | Instructions |
|---|---|
| Restraints | `DFIX`, `DANG`, `SADI`, `FLAT`, `RIGU`, `DELU`, `ISOR`, `SIMU`, `SUMP` |
| Structure | `TITL`, `CELL`, `ZERR`, `LATT`, `SYMM`, `SFAC`, `UNIT`, `DISP`, `RESI`, `PART`, `AFIX`, `FVAR` |
| Data and weights | `WGHT`, `EXTI`, `OMIT`, `SHEL`, `MERG`, `HKLF`, `END`, `XNPD` |
| Twinning | `TWIN` with two components, `BASF` |
| Solvent | `SWAT`, with `--solvent auto` or `swat`, not together with `EXTI`; $g$ and $U$ are held in $0\le g\le 1$ and $1\le U\le 10$ Å$^2$ unless `--swat-bounds off` |
| Read and ignored | `L.S.`, `CGLS`, `BLOC`, `DAMP`, `LIST`, `FMAP`, `PLAN`, `ACTA`, `BOND`, `CONF`, `WPDB`, `MORE`, `TEMP`, `SIZE`, `HTAB`, `MPLA`, `RTAB`, `WIGL`, `STIR`, `REM`, `EQIV`, `MOLE`, `GRID`, and `SPEC` with its default 0.2 |

Before refinement, the engine checks the instructions and reports any unsupported cards.
Some otherwise valid cards have restrictions.

| Instruction | Unsupported form |
|---|---|
| `RIGU`, `ISOR`, `DELU` | on named atoms (the form without names, also with a residue qualifier, and `DELU $El_*` are read) |
| `DFIX`, `DANG`, `SADI`, `FLAT` | on an atom of an `EQIV` operation (`O1_$1`) |
| `DFIX`, `DANG` | with a free-variable target (`DFIX 21 ...`); a negative target is read as SHELXL's anti-bumping form |
| `WGHT` | with parameters `c` to `f` other than their defaults |
| `OMIT` | `OMIT s 2θ` (only `OMIT h k l` is read) |
| `HKLF`, `MERG`, `SPEC`, `DEFS` | other than `HKLF 4` with the default scale and matrix, `MERG` 2 or 3, `SPEC 0.2` and the default `DEFS` |
| occupancies | refined on their own (a value below 5 that is not a code `10 m + p`) |
| `AFIX mn` | with `sof` or `U`; `n` = 1, 2, 4 or 8; `m` = 10, 11 or above 16 |
| `ABIN` | without `--fab`, or with arguments |

With `--ff ml` or `--ff table`, use `--fab` only for a solvent mask. A formfactory
`.fab` would count the ML correction twice.

In a residue-class restraint such as `DFIX_* 1.329 0.02 C N_+`, the suffixes `_+` and
`_-` refer to the next and previous residue numbers. For a specific residue, use explicit
labels (`DFIX 1.329 0.02 C_9 N_10`). The engine rejects `DFIX_9 C N_+`.

A residue qualifier applies a restraint card to each residue it names on its own:
`ISOR_ALA 0.1 0.2` restrains the atoms of every ALA residue, `RIGU_12` the pairs bonded within
residue 12, and `SIMU_*` the close pairs within each residue. The engine rejects a qualifier that
matches no residue, such as `ISOR_3` in a model without `RESI 3`.

## Fixing coordinates and displacement parameters

To fix a parameter at $v$, enter `10 + v` or `-10 + v` in the SHELX file.

```text
C7  1   10.3 10.25 10.7   11.0   0.0211    ; the position is held at 0.3 0.25 0.7
O3  3   0.1234 0.5521 0.0412   11.0   10.025   ; U_iso is held at 0.025
```

An atom with fixed coordinates still contributes to the structure factors. Fixed values
have no standard uncertainties and don't count towards the number of refined parameters.
The engine preserves their codes in `refined.res`.

Riding hydrogens remain attached to a fixed parent. Restraints involving a fixed atom
still affect its neighbours.

:::{note}
Fix all three coordinates together. You can also fix all displacement parameters as a
group, independently of the coordinates. Free-variable codes (`21.0`, `-31.0`) apply
only to occupancies.
:::

If an atom moves more than 5 Å from its starting position, check the warning for its
label. If the data are insufficient to locate it, consider fixing its position.

## Refined parameters and riding atoms

The engine refines the positions, the displacement parameters, the free variables of the occupancies of disordered parts (`PART` with `21`/`-21`), `EXTI` and one overall scale. An atom within 0.2 Å of a special position is moved onto it and held there. Its default occupancy `11` becomes the share of its site (`10.5` on a two-fold axis), as in SHELXL.

Riding hydrogens turn with the bonds of their parent atom. For methyl and hydroxyl groups,
`AFIX 137` and `147` refine the torsion, while `133` and `143` keep the input torsion.

A negative $U_\mathrm{iso}$ ties the value to the $U_\mathrm{eq}$ of the preceding atom that does not ride
itself, the parent atom.
Releasing positions with `--free-h` preserves that link.

The engine starts from the hydrogen coordinates of the input, whereas SHELXL places the `AFIX` hydrogens again at the start of a run. To compare the two programs, start from a `.res` that SHELXL wrote.

## Rigid groups

A rigid group begins at `AFIX m6` or `AFIX m9` and ends at `AFIX 0` or the next group.
Both forms refine three coordinates for the first atom and three rotation parameters.
`AFIX m9` also refines a common distance scale.

- **Water** can appear as `AFIX 6` followed by `O`, `HA` and `HB`.
- **Aromatic rings** can use `AFIX 66`, with `AFIX 43` for each hydrogen and `AFIX 65`
  to resume the ring. Before refinement, `m = 6` gives a regular hexagon (default side
  1.39 Å) and `m = 5` a regular pentagon (1.42 Å). Set `d` to change the side length.

Hydrogens in a rigid group still ride with `--free-h`. The engine propagates group
uncertainties to individual atoms and preserves the `AFIX` cards in `refined.res`.

`refine dynamical` rejects rigid groups. Table commands use their individual atoms.
