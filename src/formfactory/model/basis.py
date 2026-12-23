"""The def2-universal-jfit auxiliary basis, without a PySCF dependency.

The RI density models predict coefficients in ``def2-universal-jfit`` as PySCF
builds it (``df.addons.make_auxmol``): atom-major shells in PySCF's own
order, PySCF's primitive and contraction normalisation, and PySCF's real
solid-harmonic convention (standard ``-l..+l`` order, except ``l=1`` which is
``x, y, z``). The basis is exported once from PySCF by
``tools/export_basis.py`` into ``data/def2-universal-jfit.json`` and loaded here with no further
PySCF dependency.

For heavy elements (``Z >= 37``) the basis is built against the def2 effective
core potential, so their electron count is ``Z - n_core(Z)``; positions are
handled in Angstrom everywhere outside this module and converted to Bohr
internally, matching PySCF's atomic-unit convention.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass
from functools import cache, cached_property, lru_cache
from importlib import resources
from itertools import chain
from typing import Any, NamedTuple

import numpy as np

from formfactory.structure.constants import ELEMENTS

_DATA_PATH = "data/def2-universal-jfit.json"


@lru_cache(maxsize=1)
def _data() -> dict[str, Any]:
    with resources.files("formfactory.model").joinpath(_DATA_PATH).open("r") as f:
        return json.load(f)


@lru_cache(maxsize=1)
def _cart2sph() -> dict[int, np.ndarray]:
    """Cartesian-to-real-spherical-harmonic matrices, keyed by angular momentum."""
    return {int(ell): np.asarray(mat, dtype=float) for ell, mat in _data()["cart2sph"].items()}


def n_core(z: int) -> int:
    """Core-electron count under the def2 effective core potential.

    Args:
        z: Atomic number.

    Returns:
        Number of core electrons the ECP replaces; 0 for elements the basis builds all-electron
        (``Z < 37`` and a few heavier ones PySCF has no def2 ECP for).
    """
    return int(_data()["elements"][ELEMENTS[z]]["n_core"])


def effective_charge(z: int) -> int:
    """Nuclear charge seen by the orbital space, ``Z - n_core(Z)``.

    Args:
        z: Atomic number.

    Returns:
        Effective charge under the def2 ECP convention.
    """
    return z - n_core(z)


def cartesian_powers(ell: int) -> list[tuple[int, int, int]]:
    """Exponents ``(i, j, k)`` of the degree-``ell`` monomials ``x^i y^j z^k``.

    Args:
        ell: Angular momentum (monomial degree).

    Returns:
        The ``(ell+1)(ell+2)/2`` exponent triples, in PySCF's cartesian order.
    """
    return [(i, j, ell - i - j) for i in range(ell, -1, -1) for j in range(ell - i, -1, -1)]


@dataclass(frozen=True)
class ElementBasis:
    """The auxiliary shells of one element, in PySCF's order.

    Attributes:
        shell_l: Angular momentum of each shell, shape ``(n_shells,)``.
        shell_exps: Primitive exponents per shell (Bohr⁻²), one array per shell.
        shell_coeffs: Normalised contraction coefficients per shell, aligned
            with ``shell_exps``.
        shell_offset: Function-index offset of each shell within its atom, shape
            ``(n_shells,)``.
        n_fn: Number of auxiliary functions of the atom.
    """

    shell_l: np.ndarray
    shell_exps: tuple[np.ndarray, ...]
    shell_coeffs: tuple[np.ndarray, ...]
    shell_offset: np.ndarray
    n_fn: int

    @property
    def n_shells(self) -> int:
        """Number of shells."""
        return len(self.shell_l)


@cache
def element_basis(z: int) -> ElementBasis:
    """The auxiliary shells of an element, built once.

    Args:
        z: Atomic number.

    Returns:
        The element's shells.
    """
    return _basis_from_shells(_data()["elements"][ELEMENTS[z]]["shells"])


def _basis_from_shells(shells: list[dict[str, Any]]) -> ElementBasis:
    """Decode one element's shells from the basis JSON."""
    ell = np.array([int(shell["l"]) for shell in shells], dtype=int)
    width = 2 * ell + 1
    return ElementBasis(
        shell_l=ell,
        shell_exps=tuple(np.asarray(shell["exps"], dtype=float) for shell in shells),
        shell_coeffs=tuple(np.asarray(shell["coeffs"], dtype=float) for shell in shells),
        shell_offset=np.cumsum(width) - width,
        n_fn=int(width.sum()),
    )


class _Elements(NamedTuple):
    numbers: np.ndarray
    of_atom: np.ndarray
    basis: tuple[ElementBasis, ...]
    shells_per_atom: np.ndarray


class _Shells(NamedTuple):
    atom: np.ndarray
    ell: np.ndarray
    exps: tuple[np.ndarray, ...]
    coeffs: tuple[np.ndarray, ...]
    offset: np.ndarray
    kind: np.ndarray
    kind_first: np.ndarray


@dataclass(frozen=True)
class AuxBasis:
    """Auxiliary basis for a set of atoms, atom-major in PySCF's shell order.

    Atoms of one element share their shells (``ElementBasis``); the per-shell arrays are
    derived from the elements on first use.

    Attributes:
        atomic_numbers: Atomic number per atom, shape ``(n_atoms,)``.
        atom_slices: Function-index offset of each atom, shape ``(n_atoms,)``,
            equal to ``auxmol.aoslice_by_atom()[:, 2]``.
        nao: Total number of auxiliary functions.
    """

    atomic_numbers: np.ndarray
    atom_slices: np.ndarray
    nao: int

    @staticmethod
    def build(atomic_numbers: Any) -> AuxBasis:
        """Build the atom-major auxiliary basis for a set of atoms.

        Args:
            atomic_numbers: Atomic numbers, shape ``(n_atoms,)``.

        Returns:
            The auxiliary basis.
        """
        numbers = np.asarray(atomic_numbers, dtype=int)
        distinct, index = np.unique(numbers, return_inverse=True)
        n_fn = np.array([element_basis(int(z)).n_fn for z in distinct], dtype=int)[index]
        atom_slices = np.cumsum(n_fn) - n_fn
        return AuxBasis(numbers, atom_slices, int(n_fn.sum()))

    @cached_property
    def _elements(self) -> _Elements:
        distinct, index = np.unique(self.atomic_numbers, return_inverse=True)
        basis = tuple(element_basis(int(z)) for z in distinct)
        per_element = np.array([e.n_shells for e in basis], dtype=int)
        return _Elements(distinct, index, basis, per_element[index])

    @cached_property
    def _shells(self) -> _Shells:
        index, basis = self._elements.of_atom, self._elements.basis
        per_atom = self._elements.shells_per_atom
        first_in_kind = np.cumsum([0, *(e.n_shells for e in basis)])
        first_atom = np.unique(self.atomic_numbers, return_index=True)[1]
        first_shell = np.cumsum(per_atom) - per_atom
        return _Shells(
            atom=np.repeat(np.arange(len(self.atomic_numbers)), per_atom),
            ell=self.per_atom([e.shell_l for e in basis]),
            exps=tuple(chain.from_iterable(basis[k].shell_exps for k in index)),
            coeffs=tuple(chain.from_iterable(basis[k].shell_coeffs for k in index)),
            offset=self.per_atom([e.shell_offset for e in basis])
            + np.repeat(self.atom_slices, per_atom),
            kind=self.per_atom(
                [first_in_kind[k] + np.arange(e.n_shells) for k, e in enumerate(basis)]
            ),
            kind_first=np.concatenate(
                [
                    first_shell[a] + np.arange(e.n_shells)
                    for a, e in zip(first_atom, basis, strict=True)
                ]
            ),
        )

    @property
    def element_numbers(self) -> np.ndarray:
        """The distinct atomic numbers, ascending."""
        return self._elements.numbers

    @property
    def element_index(self) -> np.ndarray:
        """Index into ``element_numbers`` of each atom, shape ``(n_atoms,)``."""
        return self._elements.of_atom

    @property
    def elements(self) -> tuple[ElementBasis, ...]:
        """The shells of every distinct element, in ``element_numbers`` order."""
        return self._elements.basis

    def per_atom(self, by_element: Sequence[np.ndarray]) -> np.ndarray:
        """Concatenate one array per distinct element over the atoms, in atom order.

        Args:
            by_element: One array per element, in ``element_numbers`` order.

        Returns:
            The arrays of the atoms' elements, end to end.
        """
        return np.concatenate([by_element[k] for k in self._elements.of_atom])

    @property
    def n_shells(self) -> int:
        """Number of shells."""
        return int(self._elements.shells_per_atom.sum())

    @property
    def shell_atom(self) -> np.ndarray:
        """Atom index of each shell, shape ``(n_shells,)``."""
        return self._shells.atom

    @property
    def shell_l(self) -> np.ndarray:
        """Angular momentum of each shell, shape ``(n_shells,)``."""
        return self._shells.ell

    @property
    def shell_exps(self) -> tuple[np.ndarray, ...]:
        """Primitive exponents per shell (Bohr⁻²), one array per shell."""
        return self._shells.exps

    @property
    def shell_coeffs(self) -> tuple[np.ndarray, ...]:
        """Normalised contraction coefficients per shell, aligned with ``shell_exps``."""
        return self._shells.coeffs

    @property
    def shell_offset(self) -> np.ndarray:
        """Function-index offset of each shell, shape ``(n_shells,)``."""
        return self._shells.offset

    @property
    def shell_kind(self) -> np.ndarray:
        """Kind of each shell, shape ``(n_shells,)``.

        Shells at the same place in the list of one element are alike and share a kind; kinds
        are numbered by atomic number, then by place.
        """
        return self._shells.kind

    @property
    def kind_first(self) -> np.ndarray:
        """One shell of every kind, shape ``(n_kinds,)``, from the first atom of each element."""
        return self._shells.kind_first

    def cart2sph(self, ell: int) -> np.ndarray:
        """Cartesian-to-real-spherical-harmonic matrix for an angular momentum.

        Args:
            ell: Angular momentum.

        Returns:
            Matrix of shape ``((ell+1)(ell+2)/2, 2*ell+1)``.
        """
        return _cart2sph()[ell]
