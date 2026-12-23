# Frequently asked questions

## Running formfactory

**Do I need a GPU?**
No. A CPU is enough for small molecules. A GPU speeds up density prediction, especially for proteins and dynamical electron diffraction. See {ref}`choose-device` for device selection.

**Why do the commands in the docs contain no paths to SHELXL or the model?**
`formfactory configure` saves these paths and the device. Run it again to see the active values and their sources ({doc}`reference/settings`).

**How do I use formfactory on a machine without internet?**
On a machine with internet, download the model into a folder with `formfactory fetch-model --to DIR`.
Copy the file to the offline machine and run `formfactory configure --model /path/to/file.ckpt`
there. See {ref}`install-model` for checkpoint versions and caching.

**Which structures can I refine?**
Most organic molecules, salts, closed-shell metal complexes, minerals and proteins work with the defaults. Check {doc}`guides/validity` for open-shell metals and species with a specific charge or spin.

## Reading the results

**Why do my numbers differ from those in the tutorials?**
Hardware and software versions can change the last digits of $R_1$. The {doc}`tutorial index <tutorials/index>` lists the versions we used and the variation to expect.

**Why do two identical protein runs give slightly different results?**
GPU arithmetic can vary between runs. For reproducible results on the same GPU and software, add `--deterministic`. This costs some run time ({doc}`guides/engine`).

**Which $R_\mathrm{free}$ should I report from SHELXL?**
Report the value on the line beginning `formfactory-shelxl: R1(Free) =`. The wrapper
includes the aspherical correction for the free reflections in a zero-cycle
calculation at the refined model ({ref}`shelxl-reference-sets`).

**What is the aspherical term, and why does the refinement run in rounds?**
SHELXL adds a correction to its spherical structure factors. As atoms move, the predicted density changes, so each round recalculates the correction at the new coordinates ({doc}`concepts`).
