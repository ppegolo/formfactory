# Alpha-glycine, dynamical 3D electron diffraction

The same alpha-glycine data set as `glycine-ed`, from Zenodo record 7185657, DOI
[10.5281/zenodo.7185657](https://doi.org/10.5281/zenodo.7185657)
([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)): P. B. Klar, Y. Krysiak, H. Xu,
G. Steciuk, J. Cho, X. Zou & L. Palatinus, *Accurate structure models and absolute configuration
determination using dynamical effects in continuous-rotation 3D electron diffraction data*,
Nat. Chem. 15, 848 (2023), DOI
[10.1038/s41557-023-01186-1](https://doi.org/10.1038/s41557-023-01186-1).

- `aGly7gd_filter_dyn_s2m5.cif_pets`: the PETS2 export of the dynamical data, 76 frames with their
  orientation matrices and intensities, from the record.
- `glycine_dyn.m42`, `glycine_dyn.m50`, `glycine_dyn.m90`: the files of the deposited dynamical
  refinement in Jana, from the record: the frame geometry and the zones used (`.m42`), the
  refinement settings and the cell (`.m50`) and the reflections with the intensities that
  refinement used (`.m90`).
- `m.ins`: the model of the deposited Jana refinement written as SHELX instructions, with the
  `SFAC` cards of `glycine-ed/glycine.ins` and the hydrogens as isotropic atoms without `AFIX`.

No script in `tools/` writes these files. All of them come from the record or are derived from it,
and remain under its licence, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
