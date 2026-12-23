"""Sort key of the example gallery, named by ``sphinx_gallery_conf`` in ``conf.py``."""

from pathlib import Path


class ExampleOrder:
    """The examples in the order a reader meets the ideas."""

    ORDER = (
        "plot_form_factors.py",
        "plot_deformation_density.py",
        "plot_tables.py",
        "plot_electron_form_factors.py",
        "plot_refinement.py",
    )

    def __init__(self, src_dir: str) -> None:
        self.src_dir = src_dir

    def __call__(self, filename: str) -> int:
        return self.ORDER.index(Path(filename).name)
