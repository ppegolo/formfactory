"""Reading and writing the text files SHELXL shares with the commands, byte for byte."""

from __future__ import annotations

import os
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


def read_text(path: str | Path) -> str:
    """Read a text file whose bytes outside UTF-8 (a latin-1 ``TITL``) survive a write.

    Args:
        path: The file.

    Returns:
        The text, each byte that is not UTF-8 as a lone surrogate (``write_text`` restores it).
    """
    return Path(path).read_text(encoding="utf-8", errors="surrogateescape")


def write_text(path: str | Path, text: str) -> None:
    """Write text read by :func:`read_text`, with the bytes it had and no line-end translation.

    Args:
        path: The file.
        text: The text.
    """
    Path(path).write_text(text, encoding="utf-8", errors="surrogateescape", newline="")


@contextmanager
def replacing(path: str | Path) -> Iterator[Path]:
    """Write a file under a temporary name beside it and move it into place at the end.

    An interrupted write leaves the file as it was, and no partial one.

    Args:
        path: The file to write or replace.

    Yields:
        The temporary path to write to.
    """
    path = Path(path)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        yield part
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
