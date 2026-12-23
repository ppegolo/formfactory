"""The text of a SHELX model, for the routes whose task is text.

The SHELXL route edits ``.ins`` and ``.res`` files byte for byte, and ``write_res`` writes the
refined model by copying the input's tokens. They read the text through a :class:`Source`, which
the reader returns next to the :class:`~formfactory.structure.structure.Structure`; the
structure holds no text.
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import cached_property
from pathlib import Path
from typing import TYPE_CHECKING

from formfactory.core.errors import InputError
from formfactory.core.textfile import read_text
from formfactory.structure import scan as _scan

if TYPE_CHECKING:
    from collections.abc import Callable

    from formfactory.structure.scan import Card


@dataclass(frozen=True, eq=False)
class Source:
    """The text of a SHELX model and the file it was read from.

    ``path`` is where ``+name`` include files are looked up; it is ``""`` for text not read from
    a file of its own (the instructions an Olex2 CIF embeds), whose includes are looked up in the
    working directory.
    """

    text: str
    path: str = ""

    @cached_property
    def resolved(self) -> str:
        """The text with its include files in place.

        Returns:
            The text as :func:`~formfactory.structure.scan.resolve_includes` gives it.
        """
        return _scan.resolve_includes(self.text, self.path or ".")

    @cached_property
    def include_references(self) -> list[tuple[str, str | None]]:
        """Include names and the files they resolve to, relative to the model's directory.

        Includes reached through each other count.

        Returns:
            The requested names paired with their resolved filenames or ``None`` if absent.

        Raises:
            InputError: An include lies outside that directory, or one that
                :func:`~formfactory.structure.scan.expand_includes` refuses.
        """
        found = _scan.includes(self.text, self.path or ".")
        if outside := next(
            (n for n, _ in found if Path(n).is_absolute() or ".." in Path(n).parts), None
        ):
            raise InputError(
                f"{Path(self.path).name} includes {outside}, outside its directory; copy the "
                "file next to the .ins"
            )
        return found

    @cached_property
    def includes(self) -> list[str]:
        """The files included by the model, relative to its directory.

        Returns:
            The resolved filenames from :attr:`include_references`, without duplicates.
        """
        return list(dict.fromkeys(file for _, file in self.include_references if file is not None))

    def rewrite(self, edit: Callable[[Card], list[str] | None]) -> str:
        """The text with the logical lines ``edit`` replaces, includes left as lines.

        Args:
            edit: Called on every card in file order, as by
                :func:`~formfactory.structure.scan.rewrite`.

        Returns:
            The edited text; the lines not replaced are the text's own.
        """
        return _scan.rewrite(self.text, edit)

    def with_disp(self, cards: list[str]) -> Source:
        """The source with ``cards`` inserted after the last ``SFAC`` line (continuations included).

        Args:
            cards: ``DISP`` lines to insert.

        Returns:
            The edited source, at the same path.
        """
        last = max(card.first for card in _scan.instruction_cards(self.text) if card.key == "SFAC")
        text = self.rewrite(lambda card: [*card.raw, *cards] if card.first == last else None)
        return Source(text, self.path)


def read_source(path: str | Path) -> Source:
    """The text of a ``.ins``/``.res`` file.

    Args:
        path: The file.

    Returns:
        Its source.
    """
    return Source(read_text(path), str(path))


def included_files(ins: Path) -> list[str]:
    """Names, relative to the directory of ``ins``, of the files its include lines pull in.

    Includes reached through each other count.

    Args:
        ins: The instruction file.

    Returns:
        The names of the included files (:attr:`Source.includes`, which refuses an include
        outside the directory of ``ins``).
    """
    return read_source(ins).includes
