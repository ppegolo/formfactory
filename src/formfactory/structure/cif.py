"""CIF readers: what an Olex2 CIF embeds, and the reflection loop of any CIF through gemmi."""

from __future__ import annotations

from typing import TYPE_CHECKING, cast

import numpy as np

from formfactory.core.errors import InputError
from formfactory.structure.reflections import Reflections, given_hkl

_EXCLUDED_STATUS = ("x", "-", "h", "l")

if TYPE_CHECKING:
    import gemmi


def cif_field(block: gemmi.cif.Block, key: str) -> str | None:
    """The text of the field ``key`` (e.g. ``"_shelx_res_file"``) of a CIF block, or ``None``.

    Args:
        block: The data block to search.
        key: Field tag.

    Returns:
        The field's text, without the delimiters, or ``None`` when the block has no such key.
    """
    import gemmi

    value = block.find_value(key)
    return None if value is None else gemmi.cif.as_string(value)


def excluded_rows(block: gemmi.ReflnBlock) -> np.ndarray:
    """The rows of a reflection block that its status column excludes from the observations.

    The codes of ``_refln_include_status`` and the older ``_refln_observed_status`` are read:
    ``o`` (observed) and ``<`` (below threshold) are kept; ``x`` (unreliable), ``-``
    (systematically absent), ``h`` and ``l`` (beyond the high- and low-angle limits) are excluded.

    Args:
        block: The reflection block, from ``gemmi.hkl_cif_as_refln_block``.

    Returns:
        A boolean mask over the rows, all false for a block without a status column.
    """
    import gemmi

    loop = block.default_loop
    tags = [tag.lower() for tag in loop.tags]
    for tag in ("_refln_include_status", "_refln_observed_status"):
        if tag in tags:
            status = loop.values[tags.index(tag) :: loop.width()]
            return np.isin([gemmi.cif.as_string(code) for code in status], _EXCLUDED_STATUS)
    return np.zeros(loop.length(), dtype=bool)


def refln_reflections(block: gemmi.ReflnBlock, *, estimate_sigma: bool = False) -> Reflections:
    """Read the reflections of a gemmi reflection block, whatever the CIF dialect.

    Intensities are taken when given (``intensity_net``/``intensity_u`` of an Olex2 CIF
    included), else squared amplitudes with ``sigma(F^2) = sqrt(4 F^2 sigma(F)^2 + 2 sigma(F)^4)``,
    else the Friedel columns of a structure-factor mmCIF, averaged over the two members of each
    pair; a row with only the minus member is indexed as -h. The
    calculated squared structure factors of an Olex2 CIF go to ``fc2``. Reflections with a missing
    or unreadable intensity or uncertainty, or a status that :func:`excluded_rows` excludes, are
    dropped.

    Args:
        block: The reflection block, from ``gemmi.as_refln_blocks`` (mmCIF structure
            factors) or ``gemmi.hkl_cif_as_refln_block`` (``_refln_`` loops).
        estimate_sigma: Give a column without uncertainties 5 % of its values instead of
            refusing it.

    Returns:
        The reflections, ``fo2`` the intensities; ``sigma_estimated`` tells whether a column
        without uncertainties got 5 % of its values.

    Raises:
        InputError: The block has no reflection loop, invalid Miller indices, no Miller index
            or intensity or amplitude column, or a column without uncertainties while
            ``estimate_sigma`` is not set.
    """
    try:
        labels = block.column_labels()
    except RuntimeError:  # gemmi: no reflection loop
        raise InputError("no reflection loop") from None

    written = {label.lower(): label for label in labels}

    def column(*names: str) -> np.ndarray | None:
        for name in names:
            if name.lower() in written:
                return np.array(block.make_float_array(written[name.lower()]))
        return None

    indices = [column(f"index_{axis}") for axis in "hkl"]
    if any(index is None for index in indices):
        raise InputError(f"no Miller index columns: {labels}")
    hkl = np.stack(cast("list[np.ndarray]", indices), axis=1)
    estimated = False

    def measured(
        intensity: tuple[str, ...],
        sigma: tuple[str, ...],
        amplitude: tuple[str, ...],
        amplitude_sigma: tuple[str, ...],
    ) -> tuple[np.ndarray, np.ndarray] | None:
        nonlocal estimated
        i, s = column(*intensity), column(*sigma)
        if i is None:
            f = column(*amplitude)
            if f is None:
                return None
            f_sigma = column(*amplitude_sigma)
            if f_sigma is None and not estimate_sigma:
                raise InputError(f"no uncertainties of the amplitudes: {labels}")
            if f_sigma is None:
                estimated = True
                f_sigma = 0.05 * np.abs(f)
            return f**2, np.sqrt(4 * f**2 * f_sigma**2 + 2 * f_sigma**4)
        if s is None:
            if not estimate_sigma:
                raise InputError(f"no uncertainties of the intensities: {labels}")
            estimated = True
            s = 0.05 * np.abs(i)
        return i, s

    only_minus = None
    data = measured(
        ("intensity_net", "intensity_meas", "F_squared_meas"),
        ("intensity_u", "intensity_sigma", "F_squared_sigma"),
        ("F_meas_au", "F_meas"),
        ("F_meas_sigma_au", "F_meas_sigma", "F_sigma"),
    )
    if data is None:
        plus = measured(
            ("pdbx_I_plus",), ("pdbx_I_plus_sigma",), ("pdbx_F_plus",), ("pdbx_F_plus_sigma",)
        )
        minus = measured(
            ("pdbx_I_minus",), ("pdbx_I_minus_sigma",), ("pdbx_F_minus",), ("pdbx_F_minus_sigma",)
        )
        if plus is None and minus is None:
            raise InputError(f"no intensity or amplitude column: {labels}")
        nan = np.full(len(hkl), np.nan)
        (i_plus, s_plus), (i_minus, s_minus) = plus or (nan, nan), minus or (nan, nan)
        both = np.isfinite(i_plus) & np.isfinite(i_minus)
        first = np.isfinite(i_plus)
        only_minus = ~first & np.isfinite(i_minus)
        data = (
            np.where(both, 0.5 * (i_plus + i_minus), np.where(first, i_plus, i_minus)),
            np.where(both, 0.5 * np.hypot(s_plus, s_minus), np.where(first, s_plus, s_minus)),
        )
    intensity, sigma = data
    fc2 = column("F_squared_calc")
    good = np.isfinite(intensity) & np.isfinite(sigma) & ~excluded_rows(block)
    if only_minus is not None:
        hkl[only_minus] *= -1
    return Reflections(
        given_hkl(hkl, "CIF Miller indices")[good],
        intensity[good],
        sigma[good],
        None if fc2 is None else fc2[good],
        sigma_estimated=estimated,
    )
