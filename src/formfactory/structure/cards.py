"""The twin laws of a model, with token helpers.

The reader keeps the ``TWIN`` cards as written; :func:`twin_laws` reads the twin for the routes
that use it, and refuses what it cannot read or use. Nothing here reads or edits
text: the scanner is :mod:`formfactory.structure.scan`, and the text of a model is a
:class:`~formfactory.structure.source.Source`. What a route makes of the cards the reader does
not decode (:attr:`~formfactory.structure.structure.Structure.undecoded`) is the route's
(:mod:`formfactory.refine.engine.refinement.problem`).
"""

from __future__ import annotations

import re
from collections.abc import Sequence

import numpy as np

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.structure.structure import Structure, unreadable


def is_float(token: str) -> bool:
    """Whether ``float(token)`` succeeds.

    Args:
        token: A token of an instruction line.

    Returns:
        Whether it reads as a number.
    """
    try:
        float(token)
    except ValueError:
        return False
    return True


def is_int(token: str) -> bool:
    """Whether a token is an optional sign and digits.

    Args:
        token: A token of an instruction line.

    Returns:
        Whether it reads as an integer.
    """
    return re.fullmatch(r"-?\d+", token) is not None


def number(tokens: Sequence[str], index: int, name: str) -> float:
    """A field of a card, read as a number.

    Args:
        tokens: The tokens of the card, its name first.
        index: Position of the field in ``tokens``.
        name: What the field holds, for the message.

    Returns:
        The number.

    Raises:
        InputError: The card has no such field, or it is not a number.
    """
    if index >= len(tokens):
        raise InputError(unreadable(tokens, f"no {name}"))
    if not is_float(tokens[index]):
        raise InputError(unreadable(tokens, f"the {name} {tokens[index]} is not a number"))
    return float(tokens[index])


def twin_laws(structure: Structure) -> tuple[tuple[np.ndarray, ...], int]:
    """The index laws of the twin components but the first, and ``N``, of the ``TWIN`` card.

    The components of SHELXL are the powers of the law, ``h' = M^k h`` for ``k = 0 ... |N| - 1``;
    a negative ``N`` adds the inverted components ``-M^k h`` (``2|N|`` in all). The default is
    ``N = 2`` with ``M = -I``. The routes that need the indices of the components call this; the
    others take the card as the structure keeps it.

    Args:
        structure: The model.

    Returns:
        The ``(3, 3)`` integer matrix of every component but the first (the identity), and
        ``N``; ``((), 0)`` without a ``TWIN`` card.

    Raises:
        InputError: A field of the card is not a number.
        UnsupportedModel: A repeated ``TWIN`` card, or one that is not an integer matrix with an
            optional ``N`` of at least two components.
    """
    if len(structure.twin) > 1:
        raise UnsupportedModel("TWIN is repeated, which SHELXL refuses")
    if not structure.twin:
        return (), 0
    try:
        values = [float(v) for v in structure.twin[0][1:]]
    except ValueError:
        raise InputError(unreadable(structure.twin[0])) from None
    if len(values) not in (0, 9, 10) or (len(values) == 10 and values[9] != int(values[9])):
        raise UnsupportedModel(
            "TWIN needs a 3 x 3 matrix and optionally an integer number of components"
        )
    if any(v != int(v) for v in values[:9]):
        raise UnsupportedModel("TWIN with a matrix that is not integer")
    count = int(values[9]) if len(values) == 10 else 2
    if abs(count) < 2 and count != -1:
        raise UnsupportedModel(f"TWIN with {count} components")
    matrix = (np.array(values[:9]).reshape(3, 3) if values else -np.eye(3)).astype(int)
    powers = [np.linalg.matrix_power(matrix, k) for k in range(abs(count))]
    components = powers + [-m for m in powers] if count < 0 else powers
    laws: list[np.ndarray] = []
    for law in components:
        if not np.array_equal(law, np.eye(3, dtype=int)) and not any(
            np.array_equal(law, seen) for seen in laws
        ):
            laws.append(law)
    return tuple(laws), count
