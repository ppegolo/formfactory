"""Sphinx configuration for the formfactory documentation."""

import sys
import warnings
from importlib.metadata import version as _version
from pathlib import Path

from chemiscope.sphinx import ChemiscopeScraper

# sphinx-autodoc-typehints walks the torch namespaces, which still hold deprecated names
warnings.filterwarnings("ignore", message=r"`torch\.distributed\.", category=FutureWarning)

_root = Path(__file__).resolve().parents[2]
# the gallery sort key lives next to this file
sys.path.insert(0, str(Path(__file__).resolve().parent))
from _references_check import check_references  # noqa: E402

project = "formfactory"
author = "Paolo Pegolo"
copyright = "2026, Paolo Pegolo"
release = _version("formfactory")
version = release

extensions = [
    "myst_parser",
    "sphinx.ext.autodoc",
    "sphinx.ext.autosummary",
    "sphinx_autodoc_typehints",
    "sphinx.ext.napoleon",
    "sphinx.ext.intersphinx",
    "sphinx.ext.viewcode",
    "sphinx_argparse_cli",
    "sphinx_copybutton",
    "sphinxcontrib.mermaid",
    "sphinx_design",
    "sphinx_toggleprompt",
    "sphinx_gallery.gen_gallery",
    "chemiscope.sphinx",
]

# the gallery writes reStructuredText pages
source_suffix = {".md": "markdown", ".rst": "restructuredtext"}

# gallery pages are generated into docs/src/examples from docs/examples
sphinx_gallery_conf = {
    "examples_dirs": str(_root / "docs" / "examples"),
    "gallery_dirs": "examples",
    "image_scrapers": ("matplotlib", ChemiscopeScraper()),
    "filename_pattern": r"/plot_",
    "ignore_pattern": r"(^|/)_[^/]*\.py$",
    "within_subsection_order": "_gallery_order.ExampleOrder",
    "remove_config_comments": True,
    "min_reported_time": 10,
    "write_computation_times": False,
}
mermaid_version = "11.4.1"
mermaid_height = "auto"
myst_enable_extensions = ["amsmath", "attrs_inline", "colon_fence", "deflist", "dollarmath"]
myst_dmath_double_inline = True
myst_heading_anchors = 3

autodoc_member_order = "bysource"
typehints_defaults = "comma"
typehints_use_signature_return = True
typehints_document_rtype = False
python_use_unqualified_type_names = True
napoleon_google_docstring = True
napoleon_numpy_docstring = False

intersphinx_mapping = {
    "python": ("https://docs.python.org/3", None),
    "numpy": ("https://numpy.org/doc/stable/", None),
    "torch": ("https://docs.pytorch.org/docs/stable/", None),
}

# types of numpy, torch and the standard library, named in docstrings without their module
nitpick_ignore_regex = [
    ("py:class", r"Tensor|T|np\.ndarray|Path|torch\..*|numpy\..*|collections\..*|scipy\..*|gemmi\..*"),
    # classes that annotations of the exported names name, which no API page indexes
    ("py:class", r"(formfactory\.[a-z_.]+\.)?(Cell|SymOps|DensityModel|FormFactorProvider|KindProvider"
                 r"|TabulatedFormFactorProvider|Comm|StructureParameters|FormFactorTable|Afix"
                 r"|Instruction|Parametrisation)"),
    # internal functions that docstrings of the exported names refer to
    ("py:func", r"(formfactory\.[a-z_.]+\.)?(expansion_parts|parts_form_factors|load_source"
                r"|read_settings|twin_laws|model_values|form_factors|check)"),
    ("py:exc", "UnsupportedModel"),
]

smartquotes = False

copybutton_prompt_text = r"\$ |> "
copybutton_prompt_is_regexp = True

html_theme = "furo"
html_static_path = ["_static"]
html_css_files = ["custom.css"]
html_js_files = ["maps3d.js"]
html_title = f"formfactory {release}"
html_favicon = "_static/favicon-light.svg"
html_theme_options = {
    "light_logo": "logo-name-light.svg",
    "dark_logo": "logo-name-dark.svg",
    "sidebar_hide_name": True,
    "source_repository": "https://github.com/ppegolo/formfactory/",
    "source_branch": "main",
    "source_directory": "docs/src/",
}


def setup(app):  # noqa: ANN001, ANN201, D103
    app.connect("builder-inited", check_references)
