"""f', f'' for SHELXL: the ``DISP`` cards SHELXL takes from its own tables, or computed ones."""

from __future__ import annotations

import logging
import re
import shutil
import tempfile
from pathlib import Path
from typing import TYPE_CHECKING

from formfactory.core.errors import FormfactoryError
from formfactory.core.settings import ELECTRON_WAVELENGTH
from formfactory.core.textfile import write_text
from formfactory.shelxl.instructions import one_ls_cycle, without_abin
from formfactory.structure.scan import instruction_cards, rewrite
from formfactory.structure.source import Source

if TYPE_CHECKING:
    from formfactory.structure.scan import Card

log = logging.getLogger(__name__)


#: Wavelength windows (Å) in which SHELXL has its own f', f'': In, Ag, Mo, Ga and Cu K-alpha. It
#: reports its Mo values at any other wavelength without a word. The edges of the others were found
#: by running SHELXL. The Mo window has no edge to find and is as wide by choice: inside it SHELXL
#: keeps the Mo values it would use anyway, and outside it the computed values take over.
SHELXL_DISP_WINDOWS = (
    (0.5126, 0.5146),
    (0.5599, 0.5619),
    (0.7097, 0.7117),
    (1.3404, 1.3425),
    (1.5408, 1.5428),
)


def has_shelxl_disp(wavelength: float) -> bool:
    """Whether SHELXL has its own f', f'' at a wavelength, one of ``SHELXL_DISP_WINDOWS``.

    Args:
        wavelength: Å.

    Returns:
        Whether the wavelength is inside one of the windows.
    """
    return any(lo - 5e-6 <= wavelength <= hi + 5e-6 for lo, hi in SHELXL_DISP_WINDOWS)


def computed_disp_cards(text: str) -> list[str]:
    """``DISP`` cards with computed f', f'' for the elements of a model SHELXL has none for.

    SHELXL has values only in the windows of ``SHELXL_DISP_WINDOWS`` and uses its Mo ones
    elsewhere. At any other wavelength the values are computed (Cromer and Liberman,
    ``computed_dispersion``) for every element of the ``SFAC`` card without a ``DISP`` card of
    its own. The third number of a card (``mu``, for the absorption coefficient SHELXL reports)
    is 0: it does not enter the refinement, and SHELXL refuses a card without it.

    Args:
        text: SHELX ``.ins`` text.

    Returns:
        The cards, empty for an electron wavelength (below 0.1 Å, no dispersion), within a window
        of SHELXL or when every element has one.
    """
    from formfactory.formfactors.scattering.iam import computed_dispersion
    from formfactory.structure.shelx import parse_shelx

    structure = parse_shelx(text)
    wavelength = structure.wavelength
    if not wavelength or wavelength < ELECTRON_WAVELENGTH or has_shelxl_disp(wavelength):
        return []
    missing = [el for el in structure.sfac if el.upper() not in structure.dispersion]
    if not missing:
        return []
    log.warning(
        f"DISP cards added to the instructions for {', '.join(missing)}: SHELXL has no "
        "f′, f″ of its own here, so they come from Cromer–Liberman at "
        f"λ = {wavelength:g} Å"
    )
    values = computed_dispersion(missing, wavelength)
    return [
        f"DISP ${el} {values[el.upper()].real:.4f} {values[el.upper()].imag:.4f} 0"
        for el in missing
    ]


def with_computed_disp(text: str) -> str:
    """``text`` with the ``computed_disp_cards`` inserted after its ``SFAC`` card.

    Args:
        text: SHELX ``.ins`` text.

    Returns:
        The text, unchanged when there are no cards to add.
    """
    cards = computed_disp_cards(text)
    return Source(text).with_disp(cards).text if cards else text


def shelxl_disp(text: str, hkl: str | Path) -> list[str]:
    """The f', f'' to use for a model, as DISP cards.

    Without DISP in the input, SHELXL uses International Tables Vol C 4.2.6.8 for the
    wavelength and reports the values only in the CIF that ``ACTA`` writes (one refinement
    cycle is run to obtain it, without an ``ABIN`` card: the scratch directory has no ``.fab``).
    Where it has none for the wavelength (``computed_disp_cards``) the values are computed
    instead and SHELXL is not run.

    Args:
        text: SHELX ``.ins`` text (without DISP cards, or they are overwritten).
        hkl: Matching ``.hkl`` reflection file.

    Returns:
        One ``DISP`` card per element.

    Raises:
        FormfactoryError: SHELXL cannot be run, or reports no dispersion terms.
    """
    from formfactory.shelxl import program

    cards = computed_disp_cards(text)
    if cards:
        return cards
    body = without_abin(one_ls_cycle(text))
    commented = {
        card.first
        for card in instruction_cards(body)
        if card.key == "REM" and card.tokens[1:2] == ["ACTA"]
    }
    needs_acta = not commented and not any(card.key == "ACTA" for card in instruction_cards(body))

    def edit(card: Card) -> list[str] | None:
        nonlocal needs_acta
        if card.first in commented:
            return [" ".join(card.tokens[1:])]
        if card.key == "FVAR" and needs_acta:
            needs_acta = False
            return ["ACTA", *card.raw]
        return None

    with tempfile.TemporaryDirectory() as tmp:
        write_text(Path(tmp) / "d.ins", rewrite(body, edit))
        shutil.copy(hkl, Path(tmp) / "d.hkl")
        output = program._run(
            [program.shelxl_binary(), f"-t{program.shelxl_threads(10000)}", "-b10000", "d"],
            tmp,
            1800,
        )
        cif_path = Path(tmp) / "d.cif"
        cif_text = cif_path.read_text(errors="replace") if cif_path.exists() else ""
    # the third number (mu, for the reported absorption coefficient) does not enter the refinement
    cards = [
        f"DISP ${el} {fp} {fpp} 0"
        for el, fp, fpp in re.findall(
            r"^\s*'(\w+)'\s+'\w+'\s+(-?[\d.]+)\s+(-?[\d.]+)\s*$", cif_text, re.MULTILINE
        )
    ]
    if not cards:
        last = " ".join(output.split()[-30:])
        raise FormfactoryError("SHELXL wrote no dispersion terms" + (f": {last}" if last else ""))
    return cards
