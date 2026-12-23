"""The compiled ``formfactory._kernels`` extension, or ``None`` without it.

``kernels`` is ``None`` when the extension is not built; set ``FORMFACTORY_NO_KERNELS=1`` to force
that. The partition code then uses its torch and NumPy implementations.
"""

from __future__ import annotations

import os
from types import ModuleType

kernels: ModuleType | None
try:
    if os.environ.get("FORMFACTORY_NO_KERNELS"):
        raise ImportError
    from formfactory import _kernels as kernels
except ImportError:
    kernels = None
