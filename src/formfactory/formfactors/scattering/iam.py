"""Spherical-atom (independent atom model) form factors and the Mott--Bethe conversion.

Uses SFAC coefficients or the IT92 X-ray table, with DISP dispersion.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import TYPE_CHECKING

import numpy as np

from formfactory.core.errors import InputError
from formfactory.core.settings import radiation_at
from formfactory.formfactors.scattering.provider import FormFactors, KindProvider
from formfactory.structure.constants import MOTT_BETHE
from formfactory.structure.structure import ATOMIC_NUMBERS, Structure, given_structure

if TYPE_CHECKING:
    import torch


def _it92() -> dict[int, tuple[tuple[float, ...], tuple[float, ...], float]]:
    """``gemmi``'s International Tables coefficients of the neutral atoms H to Cf."""
    import gemmi

    table = {}
    for z in range(1, 99):
        coefficients = gemmi.Element(z).it92
        table[z] = (tuple(coefficients.a), tuple(coefficients.b), float(coefficients.c))
    return table


#: ``Z -> (a, b, c)`` of the four-Gaussian International Tables (1992) fit, ``f(s) = sum_k a_k
#: exp(-b_k s^2) + c`` with ``s = sin(theta)/lambda`` in Angstrom^-1: the all-electron atoms a
#: crystallographic refinement uses, as ``gemmi`` ships them.
IT92 = _it92()


def sfac_kind_warnings(structure: Structure, radiation: str) -> list[str]:
    """One warning per explicit ``SFAC`` card whose f at s = 0.3 Å⁻¹ is of the other radiation.

    The coefficients of a long-form card are compared with the International Tables X-ray factor
    of the element and with its Mott--Bethe conversion, the electron one: a card that is within
    20 % of the one of the other radiation and not of its own is taken for that one's.

    Args:
        structure: Parsed SHELX model.
        radiation: ``"xray"`` or ``"electron"``.

    Returns:
        The warnings, empty when no card is of the other radiation.
    """
    own, other = ("electron", "X-ray") if radiation == "electron" else ("X-ray", "electron")
    out = []
    for element, (a, b, c) in structure.sfac_coefficients.items():
        z = ATOMIC_NUMBERS.get(element)
        if z is None or z not in IT92:
            continue
        s2 = np.array(0.3**2)
        given = float(_four_gaussian(a, b, c, s2))
        ax, bx, cx = IT92[z]
        xray = float(_four_gaussian(np.array(ax), np.array(bx), cx, s2))
        electron = MOTT_BETHE * (z - xray) / float(s2)
        mine, theirs = (electron, xray) if radiation == "electron" else (xray, electron)
        if abs(given - theirs) < 0.2 * abs(theirs) and abs(given - mine) > 0.2 * abs(mine):
            out.append(
                f"the SFAC card of {element} looks like an {other} scattering factor "
                f"(f = {given:.3g} at s = 0.3 Å⁻¹, against {mine:.3g} for an {own} one) "
                f"but the radiation is {radiation}"
            )
    return out


def computed_dispersion(elements: Iterable[str], wavelength: float) -> dict[str, complex]:
    """``f' + i f''`` of elements at a wavelength, from Cromer and Liberman's calculation (gemmi).

    Args:
        elements: Element symbols.
        wavelength: X-ray wavelength, Å.

    Returns:
        ``f' + i f''`` keyed by upper-case element symbol; a symbol gemmi does not know has none.
    """
    import gemmi

    energy = gemmi.hc / wavelength
    out = {}
    for symbol in elements:
        z = gemmi.Element(symbol).atomic_number
        out[symbol.upper()] = complex(*gemmi.cromer_liberman(z=z, energy=energy)) if z else 0j
    return out


def _four_gaussian(a: np.ndarray, b: np.ndarray, c: float, s2: np.ndarray) -> np.ndarray:
    """``sum_k a_k exp(-b_k s²) + c`` at ``s²`` of any shape (``s = sin(theta)/lambda``)."""
    return np.exp(-np.multiply.outer(s2, b)) @ a + c


class _IamFormFactors(FormFactors, KindProvider):
    """Spherical-atom form factors, tabulated once per element.

    Args:
        elements: Upper-case element symbol of every atom, in column order.
        tables: ``(a, b, c)`` of every element, as ``Structure.sfac_coefficients`` holds them.
        disp: ``f' + i f''`` by element.
    """

    def __init__(
        self,
        elements: list[str],
        tables: dict[str, tuple[np.ndarray, np.ndarray, float]],
        disp: Mapping[str, complex],
    ) -> None:
        self._kinds = sorted(set(elements))
        self._tables = tables
        self._disp = disp
        self.atom_types = np.array([self._kinds.index(el) for el in elements])
        super().__init__(lambda q: self.by_type(q)[:, self.atom_types])

    def by_type(self, q: np.ndarray) -> np.ndarray:
        """Form factors of every element at ``q``.

        Args:
            q: Scattering vectors, ``(n, 3)``.

        Returns:
            Complex form factors, ``(n, n_elements)``.
        """
        s2 = (np.linalg.norm(q, axis=1) / (4 * np.pi)) ** 2
        return np.stack(
            [_four_gaussian(*self._tables[el], s2) + self._disp.get(el, 0.0) for el in self._kinds],
            axis=1,
        ).astype(complex)


def check_electron_sfac(structure: Structure) -> None:
    """Refuse an electron model with an element that no ``SFAC`` card gives coefficients for.

    SHELXL's built-in scattering factors are X-ray ones at any wavelength, so electron data take
    theirs from the long-form cards, ``SFAC El a1 b1 a2 b2 a3 b3 a4 b4 c ...``.

    Args:
        structure: Parsed SHELX model.

    Raises:
        InputError: An element of the ``SFAC`` cards or of the atoms has no coefficients.
    """
    named = {el.upper() for el in structure.sfac} | {a.element.upper() for a in structure.atoms}
    missing = sorted(named - set(structure.sfac_coefficients))
    if missing:
        raise InputError(
            f"electron data need the scattering-factor coefficients of {', '.join(missing)} on "
            "the SFAC cards (SFAC El a1 b1 a2 b2 a3 b3 a4 b4 c ...), published in Peng, "
            "Micron 30, 625 (1999), Table 3"
        )


def electron_radiation(structure: Structure, radiation: str | None = None) -> bool:
    """Whether a model is refined against electron scattering.

    Args:
        structure: Parsed SHELX model.
        radiation: ``"xray"`` or ``"electron"``; ``None`` or ``"auto"`` follows the ``CELL``
            wavelength (below 0.1 Å is electrons).

    Returns:
        Whether the radiation is electrons.

    Raises:
        InputError: ``radiation`` is none of these.
    """
    radiation = radiation or "auto"
    if radiation not in ("xray", "electron", "auto"):
        raise InputError(f"radiation {radiation!r} is not 'xray', 'electron' or 'auto'")
    return radiation_at(radiation, structure.wavelength) == "electron"


def iam_form_factors(
    structure: Structure,
    *,
    anomalous: bool = True,
    radiation: str | None = None,
) -> FormFactors:
    """Compute independent-atom form factors.

    Explicit ``SFAC`` coefficients take precedence over the International Tables
    four-Gaussian X-ray fits. For electron diffraction, supply coefficients for
    every element. To match :func:`formfactory.aspherical_term`, omit dispersion
    with ``anomalous=False``.

    Args:
        structure: The structure.
        anomalous: Add the ``f' + i f''`` of the ``DISP`` cards (ignored for electrons).
        radiation: ``"xray"`` or ``"electron"``; ``None`` or ``"auto"`` follows the ``CELL``
            wavelength (below 0.1 Å is electrons).

    Returns:
        A :class:`formfactory.FormFactors` callable with one column per atom.

    Raises:
        InputError: An element has no ``SFAC`` coefficients and no International Tables entry
            (past californium), electron coefficients are missing, or the structure
            or radiation is invalid.
    """
    structure = given_structure(structure)
    electron = electron_radiation(structure, radiation)
    if electron:
        check_electron_sfac(structure)
    disp = structure.dispersion if anomalous and not electron else {}
    elements = [a.element.upper() for a in structure.atoms]
    tables = dict(structure.sfac_coefficients)
    for el in set(elements) - set(tables):
        if ATOMIC_NUMBERS.get(el) not in IT92:
            raise InputError(
                f"no scattering factor for {el}: the International Tables "
                "coefficients cover H to Cf; give its coefficients on an SFAC card "
                "(SFAC El a1 b1 a2 b2 a3 b3 a4 b4 c ...)"
            )
        a, b, c = IT92[ATOMIC_NUMBERS[el]]
        tables[el] = (np.array(a), np.array(b), float(c))
    return _IamFormFactors(elements, tables, disp)


def it92_form_factor(z: int, q_norm: np.ndarray) -> np.ndarray:
    """Tabulated independent-atom form factor, the spherical model a refinement uses.

    Args:
        z: Atomic number.
        q_norm: ``|q|`` in Å⁻¹ (with the ``2π``), any shape; ``s = |q| / 4π``.

    Returns:
        The form factor in electrons, in ``q_norm``'s shape.
    """
    a, b, c = IT92[int(z)]
    s2 = (np.asarray(q_norm, dtype=float) / (4.0 * np.pi)) ** 2
    return _four_gaussian(np.array(a), np.array(b), c, s2)


def mott_bethe[Values: (np.ndarray, torch.Tensor)](
    z: float | Values,
    f_x: float | Values,
    q_norm: Values,
) -> Values:
    """Mott--Bethe conversion of X-ray form factors to the electron (potential) ones, in Å.

    ``f_e = MOTT_BETHE (z - f_x) / s²`` with ``s = |q| / 4π`` (Peng convention). NumPy arrays and
    torch tensors alike, all three arguments on the same backend.

    Args:
        z: Nuclear (or core) charge: a number, or one per column of ``f_x``.
        f_x: X-ray form factors, shape ``(N,)`` or ``(N, n_atoms)``, or a number.
        q_norm: ``|q|`` in Å⁻¹ (with the ``2π``), shape ``(N,)``.

    Returns:
        The electron form factors, in ``f_x``'s shape; ``q = 0`` rows are ``nan``.
    """
    shape = (*q_norm.shape, *(1,) * (np.ndim(f_x) - q_norm.ndim))
    s2 = ((q_norm / (4 * np.pi)) ** 2).reshape(shape)
    with np.errstate(invalid="ignore", divide="ignore"):
        out = MOTT_BETHE * (z - f_x) / s2
    out[q_norm == 0] = float("nan")
    return out
