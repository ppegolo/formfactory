# Refinement tutorials

Choose a data set and compare spherical and machine-learned (ML) form factors.
{doc}`Install formfactory </installation>` and run `formfactory configure` to get the density model.

| Tutorial | Data | Programs | Hardware | Runtime estimate |
|---|---|---|---|---|
| {doc}`Alanine in SHELXL <alanine-shelxl>` | L-alanine, X-ray | SHELXL, optional ShelXle | CPU or GPU | Depends on device and number of ML rounds |
| {doc}`Alanine in Olex2 <alanine-olex2>` | L-alanine, X-ray | Olex2 | CPU or GPU | ~2 min to build five tables on the reference GPU |
| {doc}`Protein 3UI4 <pdb-3ui4>` | Parvulin 14, 0.8 Å X-ray | formfactory, optional SHELXL | 16 GB GPU for engine ML | 20 min for four refinements |
| {doc}`Kinematical glycine <glycine-ed>` | α-glycine, merged electron diffraction | SHELXL or Olex2 | CPU or GPU | <1 min per refinement |
| {doc}`Dynamical glycine <glycine-dynamical>` | α-glycine, 76 electron diffraction frames | formfactory (experimental) | ~5 GiB free GPU memory | A few min per command |

The {doc}`Python examples </examples/index>` run on a CPU without SHELXL or Olex2.

:::{dropdown} Reference software and reproducibility

These results used formfactory 0.1.0, `pet-rho-omol-nospin-l-v1.0.0.ckpt`, SHELXL 2025/1,
Olex2 1.5 (`olex2c`, revision 7661) and an NVIDIA RTX 4070 Ti SUPER (16 GB).

Expect the last digit or two of $R_1$ to vary with hardware and software versions.
For the protein and dynamical runs, even repeats can differ by a few hundredths of a
percentage point in $R_1$ and up to 0.2 points in the protein's $R_\mathrm{free}$.
Use `--deterministic` for repeat runs on the same machine.
:::

(tutorial-data)=
## Getting the input files

Clone the repository if you need a copy of the input files. Run the tutorial copy
commands from the directory containing the checkout (`formfactory/`).

```console
$ git clone https://github.com/ppegolo/formfactory
```

Each folder under `docs/tutorials_data` includes a `README.md` with the source and licence.
Both alanine tutorials use the same files. To redraw the figures from saved results,
run `docs/tutorials_figures/plot_tutorials.py`.

```{toctree}
:hidden:

alanine-shelxl
alanine-olex2
pdb-3ui4
glycine-ed
glycine-dynamical
```
