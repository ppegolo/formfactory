"""The notice a feature logs when it is experimental."""

from __future__ import annotations

import logging

log = logging.getLogger(__name__)

_announced: set[str] = set()


def warn_experimental(
    feature: str,
    scope: str = "it is tested for consistency with the rest of the package only",
) -> None:
    """Log at warning level that ``feature`` is experimental, once per process.

    Args:
        feature: What is used, as the notice names it (``--distributed``).
        scope: What the notice says after the colon: how far the feature is validated.
    """
    if feature in _announced:
        return
    _announced.add(feature)
    log.warning(f"{feature} is experimental: {scope}")
