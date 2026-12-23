"""From the density model to the per-atom form factors, and the structure-factor sum of a model.

:mod:`~formfactory.formfactors.partition` splits the predicted density into atoms (Hirshfeld, RI),
:mod:`~formfactory.formfactors.scattering` turns it into per-atom form factors (ML, IAM, ECP) and
:mod:`~formfactory.formfactors.structurefactor` sums them into structure factors, which the
``.fab`` term needs.
"""
