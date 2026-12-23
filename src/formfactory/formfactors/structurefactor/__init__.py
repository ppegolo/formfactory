"""Structure factors of a SHELX model: the image/atom sum.

:class:`~formfactory.formfactors.structurefactor.kernel.StructureFactors` sums ``F_c`` over symmetry
images and atoms from a form-factor table, at the values of
:func:`~formfactory.structure.values.model_values` or at those of a parametrisation of the model
(:class:`~formfactory.refine.parameters.StructureParameters` in the engine and the dynamical
route). Import from the submodules.
"""
