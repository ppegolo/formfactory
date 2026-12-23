# Alpha-glycine, kinematical 3D electron diffraction

Alpha-glycine, P2<sub>1</sub>/n, 3D electron diffraction at 100 K, from Zenodo record 7185657, DOI
[10.5281/zenodo.7185657](https://doi.org/10.5281/zenodo.7185657)
([CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/)): P. B. Klar, Y. Krysiak, H. Xu,
G. Steciuk, J. Cho, X. Zou & L. Palatinus, *Accurate structure models and absolute configuration
determination using dynamical effects in continuous-rotation 3D electron diffraction data*,
Nat. Chem. 15, 848 (2023), DOI
[10.1038/s41557-023-01186-1](https://doi.org/10.1038/s41557-023-01186-1).

- `glycine.hkl`: the kinematical intensities of the Jana2020 refinement of the record
  (`glycine_kin.m90` in `glycine_JANA.zip`), 619 reflections, cut at d = 0.588 Å, the resolution of
  the deposited refinement. The intensities in the `glycine_kinematical` block of the record's CIF
  are on another scale, with a ratio to these that changes from reflection to reflection, and do
  not give the R1 of the tutorial.
- `glycine.ins`: the instructions, written in a SHELX template, with riding hydrogens (`AFIX 23` on
  C1, `AFIX 137` on N1), the wavelength of the data on the `CELL` card, and on the `SFAC` cards the
  electron scattering factors of L.-M. Peng, Micron 30, 625 (1999), Table 3. The title line is shortened to
  80 characters.

No script in `tools/` writes these files. Both are derived from the record and remain under its
licence, [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
