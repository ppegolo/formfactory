"""Machine-learned atomic form factors for crystal-structure refinement.

Start with :func:`formfactory.load` and :meth:`formfactory.Settings.resolve`.
Use :func:`formfactory.make_fab` for SHELXL or ShelXle and
:func:`formfactory.write_ml_tsc` for Olex2.

For numerical work, compare :func:`formfactory.iam_form_factors` with
:func:`formfactory.expansion_form_factors`. Compute structure factors with
:class:`formfactory.StructureFactors` or the ML correction alone with
:func:`formfactory.aspherical_term`.

Import public names directly from ``formfactory``. Internal modules may change
between releases. PyTorch loads on first use.
"""

from importlib import import_module
from importlib.metadata import version

__version__ = version("formfactory")

from formfactory.core.errors import FormfactoryError, InputError  # noqa: E402
from formfactory.core.settings import Settings  # noqa: E402
from formfactory.formfactors.scattering.provider import FormFactors  # noqa: E402
from formfactory.structure.cell import Cell  # noqa: E402
from formfactory.structure.example_data import example_data  # noqa: E402
from formfactory.structure.experiment import Experiment, load  # noqa: E402
from formfactory.structure.reflections import Reflections  # noqa: E402
from formfactory.structure.shelx import write_hkl  # noqa: E402
from formfactory.structure.structure import Atom, Structure  # noqa: E402

__all__ = [
    "Atom",
    "Cell",
    "DensityModel",
    "Experiment",
    "FormFactors",
    "FormfactoryError",
    "InputError",
    "Reflections",
    "Settings",
    "Structure",
    "StructureFactors",
    "__version__",
    "aspherical_term",
    "example_data",
    "expansion_form_factors",
    "iam_form_factors",
    "load",
    "load_density_model",
    "make_fab",
    "write_fab",
    "write_hkl",
    "write_ml_tsc",
    "write_tsc",
]

_LAZY = {
    "DensityModel": "formfactory.model.model",
    "StructureFactors": "formfactory.formfactors.structurefactor.kernel",
    "aspherical_term": "formfactory.tables.fab",
    "expansion_form_factors": "formfactory.formfactors.scattering.ml",
    "iam_form_factors": "formfactory.formfactors.scattering.iam",
    "load_density_model": "formfactory.model.model",
    "make_fab": "formfactory.shelxl.abin",
    "write_fab": "formfactory.tables.fab",
    "write_ml_tsc": "formfactory.tables.tsc",
    "write_tsc": "formfactory.tables.tsc",
}


def __getattr__(name: str) -> object:
    """Import the function or class behind a name that needs torch when it is first looked up.

    Args:
        name: Attribute name being looked up on this package.

    Returns:
        The name of the same spelling in its module (see :data:`__all__`).

    Raises:
        AttributeError: Any other name.
    """
    if name in _LAZY:
        return getattr(import_module(_LAZY[name]), name)
    raise AttributeError(f"module 'formfactory' has no attribute {name!r}")


def __dir__() -> list[str]:
    """The public names, the lazily imported ones among them.

    Returns:
        :data:`__all__`, sorted.
    """
    return sorted(__all__)
