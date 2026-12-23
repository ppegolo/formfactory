"""The input of the commands: a structure with its reflections, from a ``.ins`` or a CIF."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING

from formfactory.core.errors import InputError
from formfactory.core.textfile import read_text
from formfactory.structure import scan as _scan
from formfactory.structure import source as _source
from formfactory.structure.cif import cif_field, refln_reflections
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx, read_hkl
from formfactory.structure.structure import Structure

if TYPE_CHECKING:
    from formfactory.structure.source import Source


@dataclass(frozen=True)
class Experiment:
    """A crystal structure with optional diffraction data.

    Attributes:
        structure: Crystal model.
        data: Input reflections, or ``None`` when loaded without reflection data.
            In that case, ``require_data()`` raises ``InputError``.
        mask: Solvent-mask ``.fab`` text embedded in an Olex2 CIF, if present.
    """

    structure: Structure
    data: Reflections | None
    mask: str | None = None

    def __repr__(self) -> str:
        """One line: the structure and the number of reflections.

        Returns:
            E.g. ``Experiment(Structure(...), 617 reflections)``.
        """
        data = "no reflections" if self.data is None else f"{len(self.data.hkl)} reflections"
        mask = ", solvent mask" if self.mask is not None else ""
        return f"Experiment({self.structure!r}, {data}{mask})"

    def __post_init__(self) -> None:
        """Refuse a model without atoms, on which SHELXL stops too.

        Raises:
            InputError: The structure has no atom.
        """
        if not self.structure.atoms:
            raise InputError("the model has no atoms")

    def require_data(self) -> Reflections:
        """The measured reflections.

        Returns:
            The reflections.

        Raises:
            InputError: The input is a ``.ins`` loaded without an ``.hkl``.
        """
        if self.data is None:
            raise InputError("an .hkl is required with a .ins")
        return self.data


def default_hkl(path: str | Path, hkl: str | Path | None = None) -> str | Path | None:
    """The ``.hkl`` of a structure file, by default ``NAME.hkl`` as SHELXL takes it.

    Args:
        path: The structure file: a ``.ins``/``.res``, or an Olex2 CIF.
        hkl: The ``.hkl`` given with it, if any.

    Returns:
        ``hkl``, or ``NAME.hkl`` when ``hkl`` is ``None`` and that file exists beside a
        ``.ins``/``.res``; ``None`` otherwise.
    """
    beside = Path(path).with_suffix(".hkl")
    if hkl is None and Path(path).suffix.lower() != ".cif" and beside.is_file():
        return beside
    return hkl


def load(path: str | Path, hkl: str | Path | None = None) -> Experiment:
    """Read a SHELX model or an Olex2 CIF.

    Missing or unreadable input files raise ``InputError``.

    Args:
        path: SHELX ``.ins`` or ``.res`` file, or Olex2 CIF with embedded data.
        hkl: Reflection file. By default, look for ``NAME.hkl`` beside ``NAME.ins``
            or ``NAME.res``. Ignored for a CIF.

    Returns:
        The structure and any associated reflections and solvent mask.
    """
    return load_source(path, hkl)[0]


def load_source(path: str | Path, hkl: str | Path | None = None) -> tuple[Experiment, Source]:
    """Load a structure with its reflections, as :func:`load` does, and the text of its model.

    For the routes that edit the instructions: the SHELXL route and the writing of the refined
    ``.res``. The instructions, reflections and mask of a CIF are those of its first data block
    that embeds instructions.

    Args:
        path: An Olex2 CIF with embedded instructions and reflections, or a ``.ins``/``.res``.
        hkl: The ``.hkl`` that goes with a ``.ins``, by default ``NAME.hkl`` beside a
            ``NAME.ins`` when it exists; ignored for a CIF.

    Returns:
        The experiment and the instructions it was read from (a CIF's embedded ones without a
        path).

    Raises:
        InputError: A file is missing, a ``+name`` include of the ``.ins`` is not found next
            to it, the CIF embeds no instructions or no reflection loop, or the instructions are
            not valid.
    """
    path, hkl = Path(path), default_hkl(path, hkl)
    cif = path.suffix.lower() == ".cif"
    for given in (path,) if cif else (path, hkl):
        if given is not None and not Path(given).is_file():
            raise InputError(f"{given} not found")
    if not cif:
        source = _source.read_source(path)
        structure = parse_shelx(source.text, path)
        _scan.check_includes(source.text, path)
        return Experiment(structure, None if hkl is None else read_hkl(hkl)), source
    import gemmi

    document = gemmi.cif.read_string(read_text(path))
    for block in document:
        instructions = cif_field(block, "_iucr_refine_instructions_details") or cif_field(
            block, "_shelx_res_file"
        )
        if instructions is not None:
            break
    else:
        raise InputError("the CIF embeds no refinement instructions")
    mask = cif_field(block, "_shelx_fab_file")  # before hkl_cif_as_refln_block takes the block
    return Experiment(
        parse_shelx(instructions, path),
        refln_reflections(gemmi.hkl_cif_as_refln_block(block)),
        mask,
    ), _source.Source(instructions)
