"""What a command tells the user: the errors it reports as one line, and the log lines.

The library reports through ``logging.getLogger(__name__)`` of its own modules, all beneath the
``formfactory`` logger, and installs no handler; a command attaches one with ``to_stream``.
"""

from __future__ import annotations

import logging
import os
import sys
from collections.abc import Iterator
from contextlib import contextmanager
from typing import TextIO


class FormfactoryError(Exception):
    """A problem the user can fix; the command that catches it prints the message, no traceback."""


class InputError(FormfactoryError):
    """A file, an option or a setting the user gave is not valid."""


class UnsupportedModel(InputError):
    """The model uses a SHELX instruction, or a combination, that the route does not implement."""


def wrong_argument(name: str, wanted: str, given: object) -> str:
    """The message for an argument of a public function that is not the object it takes.

    Args:
        name: The argument.
        wanted: What it takes, e.g. ``"the object that load_density_model returns"``.
        given: What it was given.

    Returns:
        ``"NAME: expected WANTED, got a TYPE"``.
    """
    kind = type(given).__name__
    got = "None" if given is None else f"{'an' if kind[0].lower() in 'aeiou' else 'a'} {kind}"
    return f"{name}: expected {wanted}, got {got}"


class _Line(logging.Formatter):
    """The message after ``prefix``, a warning after ``prefix`` and ``warning: ``.

    Args:
        prefix: Written before each line.
    """

    def __init__(self, prefix: str) -> None:
        super().__init__()
        self.prefix = prefix

    def format(self, record: logging.LogRecord) -> str:
        """Format one record.

        Args:
            record: The record.

        Returns:
            The line.
        """
        warning = "warning: " if record.levelno == logging.WARNING else ""
        return f"{self.prefix}{warning}{record.getMessage()}"


@contextmanager
def to_stream(stream: TextIO, prefix: str = "") -> Iterator[None]:
    """Print the log lines of ``formfactory`` on ``stream``, one flushed line each, in the block.

    Only the first process of a ``torchrun`` launch reports. ``FORMFACTORY_DEBUG`` adds the debug
    lines.

    Args:
        stream: Where the lines go.
        prefix: Written before each line.

    Yields:
        Nothing.
    """
    if os.environ.get("RANK", "0") != "0":
        yield
        return
    logger = logging.getLogger("formfactory")
    handler = logging.StreamHandler(stream)
    handler.setFormatter(_Line(prefix))
    level = logger.level
    logger.addHandler(handler)
    logger.setLevel(logging.DEBUG if os.environ.get("FORMFACTORY_DEBUG") else logging.INFO)
    try:
        yield
    finally:
        logger.removeHandler(handler)
        logger.setLevel(level)


@contextmanager
def reported(prefix: str, interrupted: str = "", stream: TextIO | None = None) -> Iterator[None]:
    """End a command that fails in the block with one line and a non-zero exit status.

    The line is ``prefix`` and the message of a :class:`FormfactoryError` (status 1), or
    ``interrupted`` after ``interrupted`` for Ctrl-C (status 130). Any other error gives its type
    and the first line of its message with the hint ``FORMFACTORY_DEBUG=1``, under which it goes
    on with its traceback instead; a GPU out of memory error gives the advice to use the CPU.

    Args:
        prefix: Written before the line, the name of the command.
        interrupted: What Ctrl-C leaves on disk, after ``interrupted``.
        stream: Where the line goes; ``None`` for standard error, where a failure with status 1
            is the message of the ``SystemExit``.

    Yields:
        Nothing.

    Raises:
        SystemExit: The block fails.
        Exception: Any error other than a :class:`FormfactoryError`, with ``FORMFACTORY_DEBUG``
            set.
    """
    try:
        yield
    except FormfactoryError as err:
        line, status = str(err), 1
    except KeyboardInterrupt:
        line, status = f"interrupted{interrupted}", 130
    except Exception as err:
        if os.environ.get("FORMFACTORY_DEBUG"):
            raise
        status = 1
        if type(err).__name__ == "OutOfMemoryError":
            line = "out of memory on the GPU; use the CPU (--device cpu)"
        else:
            reason = str(err).splitlines()[0] if str(err) else ""
            line = f"{type(err).__name__}: {reason} (FORMFACTORY_DEBUG=1 for the traceback)"
    else:
        return
    if stream is None and status == 1:
        raise SystemExit(prefix + line)
    print(prefix + line, file=stream or sys.stderr, flush=True)
    raise SystemExit(status)
