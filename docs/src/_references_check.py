"""Build-time check of the numbered reference list in ``formulations/references.md``.

Citations are written by hand as ``{ref}`N <ref-label>```, so Sphinx resolves the label but not the
number. The check warns (and fails a ``-W`` build) on an entry that no page cites and on a citation
whose number differs from the one in the list.
"""

import re
from pathlib import Path

from sphinx.application import Sphinx
from sphinx.util import logging

logger = logging.getLogger(__name__)

ENTRY = re.compile(r"^\((ref-[^)]+)\)=\n\*\*\[(\d+)\]\*\*", re.MULTILINE)
CITATION = re.compile(r"\{ref\}`(\d+) <(ref-[^>]+)>`")


def check_references(app: Sphinx) -> None:
    """Warn on uncited entries and on citation numbers that differ from the list."""
    src = Path(app.srcdir)
    listing = src / "formulations" / "references.md"
    numbers = dict(ENTRY.findall(listing.read_text(encoding="utf-8")))
    pages = [p for p in src.rglob("*.md") if p != listing]
    pages += list((src.parent / "examples").glob("*.py"))
    cited = set()
    for page in pages:
        for number, label in CITATION.findall(page.read_text(encoding="utf-8")):
            cited.add(label)
            if label in numbers and numbers[label] != number:
                logger.warning(
                    f"{page.relative_to(src.parent)}: {label} is cited as [{number}], "
                    f"the reference list numbers it [{numbers[label]}]"
                )
    for label in sorted(set(numbers) - cited):
        logger.warning(f"formulations/references.md: {label} [{numbers[label]}] is cited nowhere")
