"""Measured data sets shipped with the package, for the examples and for trying the commands."""

from __future__ import annotations

from importlib import resources
from pathlib import Path

from formfactory.core.errors import InputError

EXAMPLES = ("alanine",)


def example_data(name: str) -> Path:
    """Locate the example files bundled with formfactory.

    For L-alanine (23 K, Mo K-alpha, COD 1566428, CC0), the directory contains
    ``ALA.res`` with riding hydrogens, ``ALA.hkl`` with 2404 merged reflections,
    and ``README.md`` with the data source.

    Args:
        name: Data set name (``"alanine"``).

    Returns:
        Path to the data directory.

    Raises:
        InputError: Unknown data set.
    """
    if name not in EXAMPLES:
        raise InputError(f"no example data set {name!r}: the data sets are {', '.join(EXAMPLES)}")
    return Path(str(resources.files("formfactory.structure").joinpath("data", name)))
