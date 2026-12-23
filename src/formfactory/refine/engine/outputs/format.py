"""Number formats of the refinement outputs: CIF values with their standard uncertainty."""

from __future__ import annotations

from decimal import ROUND_HALF_UP, Decimal

import numpy as np


def _round_at(x: float, place: int) -> Decimal:
    """``x`` rounded half up to a multiple of ``10**place``, from its shortest decimal form."""
    return Decimal(repr(float(x))).scaleb(-place).quantize(Decimal(1), ROUND_HALF_UP).scaleb(place)


def format_su(value: float, su: float | None, decimals: int = 4) -> str:
    """``value(su)`` in CIF convention with the IUCr rule of 19, as SHELXL writes it.

    The su keeps two digits when, rounded to two, they are 10 to 19, and one digit otherwise;
    one digit that rounds up to 10 is written as the two digits 10. The value is rounded at the
    last digit of the su, also left of the decimal point. Both are rounded half up: an su of
    0.0096 gives ``1.235(10)``, 0.0195 gives ``1.23(2)`` and 25 gives ``120(30)``.

    ``value`` alone to ``decimals`` decimals when ``su`` is ``None`` (not computed) or NaN
    (undetermined), and to six decimals with the trailing zeros dropped when it is zero (a value
    held exact). A value that rounds to zero has no sign.

    Args:
        value: The quantity.
        su: Its standard uncertainty.
        decimals: Decimals of ``value`` when there is no usable ``su``.

    Returns:
        The formatted number.
    """
    if su is None or not np.isfinite(su):
        return f"{round(value, decimals) + 0.0:.{decimals}f}"
    if su <= 0:
        return f"{round(value, 6) + 0.0:.6f}".rstrip("0").rstrip(".")
    place = Decimal(repr(float(su))).adjusted() - 1
    rounded = _round_at(su, place)
    if rounded.scaleb(-place) > 19:
        place += 1
        rounded = _round_at(su, place)
    shown = min(place, 0)
    return f"{_round_at(value, place):.{-shown}f}({rounded.scaleb(-shown):.0f})"


def percent(value: float | None) -> str:
    """A fraction as a percentage with two decimals, ``-`` for None.

    Args:
        value: The fraction.

    Returns:
        The formatted percentage.
    """
    return "-" if value is None else f"{100 * value:.2f} %"
