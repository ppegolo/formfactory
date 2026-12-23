"""Check that the licences of the dependencies, extras included, are compatible with the package.

    python tools/check_licenses.py

Runs ``licensecheck`` (dependency group ``dev``) on ``pyproject.toml`` with every extra, against the
MIT licence of the package, and exits non-zero if a dependency's licence is incompatible or
unknown. The dependency groups are not checked: their packages are not installed with
``formfactory``.
"""

from __future__ import annotations

import subprocess
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

IGNORED = [
    # NVIDIA runtime libraries pulled in by CUDA builds of torch
    "nvidia-*",
    "cuda-*",
]


def main() -> int:
    """Run ``licensecheck`` on the dependencies and every extra.

    Returns:
        The exit code of ``licensecheck``.
    """
    with open(ROOT / "pyproject.toml", "rb") as fd:
        extras = tomllib.load(fd)["project"]["optional-dependencies"]
    return subprocess.call(
        [
            sys.executable,
            "-m",
            "licensecheck",
            "--zero",
            "--show-only-failing",
            "--license",
            "MIT",
            "--extras",
            *extras,
            "--ignore-packages",
            *IGNORED,
        ],
        cwd=ROOT,
    )


if __name__ == "__main__":
    sys.exit(main())
