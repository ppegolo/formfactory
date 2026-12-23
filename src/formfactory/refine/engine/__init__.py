"""The least-squares engine, on a GPU or the CPU.

:mod:`~formfactory.refine.engine.refinement` is the refinement itself and imports nothing else of
the engine; :mod:`~formfactory.refine.engine.inputs` and :mod:`~formfactory.refine.engine.outputs`
import from it and not from each other; :mod:`~formfactory.refine.engine.workflow` imports from all
three, and :mod:`~formfactory._cli.refine` from the workflows. Import from the submodules.
"""
