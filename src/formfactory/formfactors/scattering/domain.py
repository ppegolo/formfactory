"""What the prediction refuses, and warnings for a structure where the density model is weak.

``check_prediction`` refuses settings of the prediction that do not go together, or with
the structure. Two cases are reported as warnings. A cell may hold an element that is often
open-shell (``structure_warnings``). The density model may also have had to correct a density's
electron count by more than its fitting noise: it logs that, and keeps it in
``DensityModel.warnings``.

A command prints each warning as one line. ``formfactory fab`` and ``formfactory-shelxl`` record
them in ``<name>.fab.json`` under ``"warnings"``.
"""

from __future__ import annotations

from collections import Counter

from formfactory.core.errors import InputError
from formfactory.core.settings import (
    FRAGMENT_CELL,
    MOLECULE_PART,
    Settings,
    parse_fragment,
)
from formfactory.formfactors.scattering.fragment import bond_shell, find_atom
from formfactory.formfactors.scattering.iam import sfac_kind_warnings
from formfactory.structure.constants import ELEMENTS
from formfactory.structure.geometry import molecule_components
from formfactory.structure.structure import Structure

#: Atomic numbers of the transition metals, lanthanides and actinides, except the group 12
#: metals (Zn, Cd, Hg), whose usual d10 ions are closed-shell.
OPEN_SHELL_ELEMENTS = frozenset([*range(21, 30), *range(39, 48), *range(57, 80), *range(89, 104)])


def check_prediction(settings: Settings, structure: Structure) -> None:
    """Refuse settings of the prediction that do not go together, or with the structure.

    Args:
        settings: The settings of a run.
        structure: The model the form factors are made for.

    Raises:
        InputError: A ``fragment`` with ``unit="molecule"``, or ``unit="molecule"`` with disorder
            (``PART``).
    """
    if settings.fragment and settings.unit != "cell":
        raise InputError(FRAGMENT_CELL)
    if settings.unit == "molecule" and structure.parts.any():
        raise InputError(MOLECULE_PART)


def structure_warnings(structure: Structure, settings: Settings) -> list[str]:
    """What is known before the prediction about the structure being outside the model's domain.

    With ``unit="cell"`` the whole cell is predicted as one system of charge 0 and the smallest
    spin its electron count allows, so a structure holding a transition metal, a lanthanide or an
    actinide (zinc, cadmium and mercury excepted) gets a warning; ``unit="molecule"`` takes the
    charge and multiplicity of the settings and gets none. ``unit="molecule"`` gives every
    molecule of the asymmetric unit the same charge and multiplicity, so the warning suggests it
    only when all molecules have the same formula, and otherwise points to
    ``fragment``. An atom inside a ``fragment`` is predicted with the charge and multiplicity of
    that fragment and does not count. For electron radiation, an explicit ``SFAC`` card that is of
    X-ray scattering factors (and, for X-rays, one of electron ones) and a net charge of the
    molecules or fragments get a warning too.

    Args:
        structure: The structure the form factors are made for.
        settings: The settings of the run for the structure (``Settings.at``), whose
            ``radiation``, ``unit``, ``charge`` and ``fragment`` apply.

    Returns:
        One sentence per problem, empty when there is none.
    """
    radiation = settings.radiation
    warnings = sfac_kind_warnings(structure, radiation) + _charge_warnings(settings, radiation)
    if settings.unit != "cell":
        return warnings
    fragments = {
        j
        for text in settings.fragment
        for reference, shell in parse_fragment(text).atoms
        for j in bond_shell(structure, find_atom(structure, reference), shell)
    }
    outside = [i for i in range(len(structure.atoms)) if i not in fragments]
    found = sorted({int(z) for z in structure.numbers[outside]} & OPEN_SHELL_ELEMENTS)
    if not found:
        return warnings
    names = ", ".join(ELEMENTS[z] for z in found)
    problem = (
        f"the cell holds {names}; it is predicted as one system of charge 0 and the lowest "
        "spin its electron count allows, which an open-shell or charged centre is not. "
    )
    formulas = {
        tuple(sorted(Counter(structure.numbers[indices].tolist()).items()))
        for indices, _ in molecule_components(structure)
    }
    if len(formulas) == 1:
        return [
            problem + "For such centres set unit=molecule, or fragment= for each centre, with "
            "charge and multiplicity in NAME.formfactory.yaml",
            *warnings,
        ]
    return [
        problem + "For such centres set fragment= with each centre's charge and multiplicity "
        "in NAME.formfactory.yaml",
        *warnings,
    ]


def _charge_warnings(settings: Settings, radiation: str) -> list[str]:
    """A warning when electron form factors are made for a cell with a net charge.

    The Mott--Bethe form factor of a charged cell diverges as 1/s² at low angle, so the charge of
    the molecules (``unit="molecule"``) or of the fragments (``unit="cell"``) must sum to zero.

    Args:
        settings: The settings of the run.
        radiation: ``"xray"`` or ``"electron"``.

    Returns:
        The warning, or an empty list.
    """
    if radiation != "electron":
        return []
    charge = (
        settings.charge
        if settings.unit == "molecule"
        else sum(parse_fragment(text).charge for text in settings.fragment)
    )
    if not charge:
        return []
    return [
        f"the charge of the cell is not zero ({charge:+d} per asymmetric unit); the electron "
        "form factors of a charged cell diverge as 1/s^2 at low angle"
    ]
