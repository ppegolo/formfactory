"""Refinement in formfactory itself: the least-squares engine and the dynamical ED model.

:mod:`~formfactory.refine.engine` refines a SHELX model against kinematical X-ray or ED data,
:mod:`~formfactory.refine.dynamical` against dynamical electron diffraction, and
:mod:`~formfactory._cli.refine` is the ``formfactory refine`` command.
:mod:`~formfactory.refine.options` declares and resolves the options of its commands, and
:mod:`~formfactory.refine.compatibility` refuses the features of a run that do not go together.
The whole package is experimental (its commands and options may change): the supported interface
of formfactory is the form-factor tables and the SHELXL and Olex2 routes. Only the command-line
interface imports the package.

No public API of its own; import from the submodules.
"""
