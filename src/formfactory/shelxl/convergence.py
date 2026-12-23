"""Has the ``ABIN`` loop converged? One line after each update, from the last two instruction files.

``NAME.fab.json`` keeps the instructions the previous aspherical term was computed for. Compared
with the instructions of the current call (the ``.res`` that SHELXL wrote after that term, copied
to ``.ins`` by ShelXle or by ``formfactory-shelxl --rounds``), they give

- the largest atomic shift (``atom_shifts``), in Å, Cartesian,
  over all atoms listed in both, hydrogens included; it is measured before any ``damping``;
- the change of the ML term (``term_change``), without the solvent mask the ``.fab`` may also
  hold;
- the change of R1, when SHELXL wrote ``REM R1 = ...`` into both files
  (``r1_from_instructions``);
- the atoms whose ``AFIX``, ``PART`` or riding ``U_iso`` changed (``edited_atoms``), and those
  listed in only one of the two.

The verdict (:data:`Verdict`) says whether the refinement has converged, or why it cannot be
told. It has converged when the loop is at its fixed point: SHELXL refined the same model with
the previous term, which came from the same density model and settings, and since then the term
changed by less than ``TERM_TOLERANCE`` and R1 by at most ``R1_TOLERANCE``, whatever atoms
moved (waters and hydrogens that hop between positions keep the largest shift of a protein above
any small tolerance). A SHELXL run is told by the time stamp it writes into the ``.res``; a
model edited after that run, by adding or removing atoms or by changing their constraints, is
not the one SHELXL refined, so the R1 and the term of that run say nothing about it.
"""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Literal

import numpy as np

from formfactory.core.provenance import model_change
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.symmetry import hkl_code

if TYPE_CHECKING:
    from formfactory.structure.source import Source
    from formfactory.structure.structure import Atom, Structure

#: relative change of the term, see :func:`term_change`, below which the loop has converged
TERM_TOLERANCE = 0.01

#: change of R1 between two updates below which the loop has converged
R1_TOLERANCE = 0.0001

_R1 = re.compile(r"^REM\s+R1\s*=\s*([0-9.]+)\s+for\s+\d+\s+Fo\s*>\s*4sig", re.MULTILINE)
_STAMP = re.compile(r"^ +created by SHELXL.*$", re.MULTILINE)

#: The verdict of an update: ``not refined`` when the instructions are not a ``.res`` that SHELXL
#: wrote after the previous update; ``edited`` when atoms were added, removed or constrained
#: differently since; ``other run`` when the previous term came from another density model or
#: other settings; ``no term`` and ``no R1`` when the previous term or an R1 is not known;
#: ``changing`` when the term or R1 moved by more than the tolerances; ``converged``.
Verdict = Literal["not refined", "edited", "other run", "no term", "no R1", "changing", "converged"]


@dataclass(frozen=True)
class SinceLast:
    """What changed between the previous update and this one, and the verdict.

    ``shift_A`` and ``atom`` are the largest shift among the ``n_shared`` atoms listed in both
    geometries (``None`` when there are none); ``n_left_out`` atoms are in only one of them.
    ``term_change``, ``r1_before`` and ``r1_after`` are ``None`` when they cannot be told.
    ``other_run`` names what the previous term was computed with differently: ``model``, and the
    settings that differ. ``edited`` names the shared atoms whose ``AFIX``, ``PART`` or riding
    ``U_iso`` changed.
    """

    shift_A: float | None
    atom: str | None
    n_shared: int
    n_left_out: int
    term_change: float | None
    r1_before: float | None
    r1_after: float | None
    verdict: Verdict
    other_run: tuple[str, ...] = ()
    edited: tuple[str, ...] = ()

    @property
    def converged(self) -> bool:
        """Whether the verdict is ``converged``."""
        return self.verdict == "converged"

    def line(self) -> str:
        """The status line: the changes and the verdict, in a few words.

        Instructions that SHELXL has not refined since the last update (``fab`` run twice, or an
        ``.ins`` edited by hand) get no changes, only that they were not compared.

        Returns:
            The text after ``formfactory-shelxl:``.
        """
        if self.verdict == "not refined":
            return "no comparison with the last update: SHELXL has not refined this .ins since"
        parts = []
        if self.shift_A is not None:
            parts.append(f"largest shift {self.shift_A:.4f} Å ({self.atom})")
        if self.term_change is not None:
            percent = 100 * self.term_change
            parts.append(
                f"aspherical term changed by {percent:.1f} %"
                if percent >= 0.1
                else f"aspherical term changed by {percent:.2g} %"
            )
        if self.r1_before is not None and self.r1_after is not None:
            parts.append(f"R1 {self.r1_before:.4f} to {self.r1_after:.4f}")
        text = "since the last update: " + (", ".join(parts) if parts else "no atom in common")
        return f"{text}; {self._reason()}"

    def _reason(self) -> str:
        """The verdict as the end of the status line."""
        if self.verdict == "converged":
            return "converged"
        if self.verdict == "changing":
            return "not converged: " + " and ".join(
                _moved(self.term_change, self.r1_before, self.r1_after)
            )
        if self.verdict == "edited":
            changed = []
            if self.edited:
                names = ", ".join(self.edited[:3]) + (", ..." if len(self.edited) > 3 else "")
                changed.append(f"the AFIX, PART or riding U of {len(self.edited)} atoms ({names})")
            if self.n_left_out:
                changed.append(f"{self.n_left_out} atoms added or removed")
            why = "the model changed since the last update: " + " and ".join(changed)
        elif self.verdict == "other run":
            settings = ", ".join(key for key in self.other_run if key != "model")
            what = ["another density model"] * ("model" in self.other_run)
            what += [f"other settings ({settings})"] * bool(settings)
            why = f"the last term was computed with {' and '.join(what)}"
        elif self.verdict == "no term":
            why = "there is no earlier aspherical term to compare with"
        else:
            why = (
                f"the {'previous' if self.r1_before is None else 'current'} model has no R1 "
                "from SHELXL"
            )
        return f"convergence not judged: {why}"


def _paired(before: Structure, after: Structure) -> list[tuple[Atom, Atom]]:
    """The atoms listed in both models, as ``(before, after)`` in the order of ``after``.

    Atoms are paired by position in the file when the two models list the same labels in the
    same order, which is what a refinement program returns; otherwise by residue, label and PART,
    and an atom listed in only one model is left out.
    """
    labels_before = [(a.residue, a.label) for a in before.atoms]
    labels_after = [(a.residue, a.label) for a in after.atoms]
    if labels_before == labels_after:
        return list(zip(before.atoms, after.atoms, strict=True))
    old = {(a.residue, a.label, a.part): a for a in before.atoms}
    return [(old[key], a) for a in after.atoms if (key := (a.residue, a.label, a.part)) in old]


def _name(atom: Atom) -> str:
    """The atom's label, with its residue (``C12_2``) when it has one."""
    return f"{atom.label}_{atom.residue}" if atom.residue else atom.label


def atom_shifts(before: Structure, after: Structure) -> list[tuple[str, float]]:
    """Displacement (Å) of every atom listed in both models, with the atom's name.

    Atoms are paired as the refinement program returns them (see :func:`edited_atoms`). A label
    alone does not identify an atom in a model with residues, so the name carries the residue
    (``C12_2``) when there is one.

    Args:
        before: Structure before the shift.
        after: Structure after the shift; its cell converts the fractional shift.

    Returns:
        ``(name, displacement)`` for every paired atom, in the order of ``after``.
    """
    shifts = []
    for old_atom, new_atom in _paired(before, after):
        d = new_atom.frac - old_atom.frac
        d -= np.round(d)
        shifts.append((_name(new_atom), float(np.linalg.norm(d @ after.cell.matrix))))
    return shifts


def edited_atoms(before: Structure, after: Structure) -> list[str]:
    """The atoms listed in both models whose ``AFIX``, ``PART`` or riding ``U_iso`` changed.

    Atoms are paired by position in the file when the two models list the same labels in the
    same order, which is what a refinement program returns; otherwise by residue, label and PART,
    and an atom listed in only one model is left out. SHELXL keeps these constraints as they are
    in the instructions, so a change is an edit of the model.

    Args:
        before: The earlier model.
        after: The later model.

    Returns:
        The names of the changed atoms, in the order of ``after``.
    """
    return [
        _name(new) for old, new in _paired(before, after) if _constraints(old) != _constraints(new)
    ]


def _constraints(atom: Atom) -> tuple[int, int, int, float | None]:
    """``AFIX`` m and n, ``PART``, and the riding ``U_iso`` multiplier, if any."""
    riding = atom.uiso if atom.uiso is not None and atom.uiso < 0 else None
    return atom.afix_m, atom.afix_n, atom.part, riding


def r1_from_instructions(text: str) -> float | None:
    """R1 on the reflections above 4 sigma(Fo) that SHELXL wrote into a ``.res`` file.

    Args:
        text: Instruction or ``.res`` text.

    Returns:
        The value of the last ``REM R1 = ... for ... Fo > 4sig(Fo)`` line, or ``None`` if there is
        none.
    """
    found = _R1.findall(text)
    return float(found[-1]) if found else None


def term_change(
    hkl_before: np.ndarray,
    before: np.ndarray,
    hkl_after: np.ndarray,
    after: np.ndarray,
    mask: np.ndarray | None = None,
) -> float | None:
    """Relative change of the ML term of the ``.fab`` between two updates.

    The root mean square of ``after - before`` over the reflections that both terms list, divided
    by the root mean square of ``after`` over the same reflections. A solvent mask that both
    ``.fab`` files hold is ``mask`` and is subtracted from both first, so the ratio is the change
    of the ML term alone.

    Args:
        hkl_before: Indices of the earlier term, ``(n, 3)``.
        before: Its complex values, ``(n,)``.
        hkl_after: Indices of the later term, ``(m, 3)``.
        after: Its complex values, ``(m,)``.
        mask: The solvent mask's part of ``after``, ``(m,)``; ``None`` for none.

    Returns:
        The ratio, or ``None`` when no reflection is shared or either term is zero there (the
        first term after a spherical run has nothing to compare with).
    """
    _, i, j = np.intersect1d(hkl_code(hkl_before), hkl_code(hkl_after), return_indices=True)
    if not len(i):
        return None
    old, new = np.asarray(before)[i], np.asarray(after)[j]
    if mask is not None:
        old, new = old - np.asarray(mask)[j], new - np.asarray(mask)[j]
    norm_old, norm_new = np.sqrt(np.mean(abs(old) ** 2)), np.sqrt(np.mean(abs(new) ** 2))
    if not norm_old or not norm_new:
        return None
    return float(np.sqrt(np.mean(abs(new - old) ** 2)) / norm_new)


def _moved(change: float | None, r1_before: float | None, r1_after: float | None) -> list[str]:
    """What moved by more than its tolerance between two updates, in words; empty for nothing."""
    moved = []
    if change is not None and change >= TERM_TOLERANCE:
        moved.append(f"the term changed by more than {100 * TERM_TOLERANCE:g} %")
    if (
        r1_before is not None
        and r1_after is not None
        and round(abs(r1_after - r1_before), 4) > R1_TOLERANCE
    ):
        moved.append(f"R1 changed by more than {R1_TOLERANCE:g}")
    return moved


def at_fixed_point(change: float | None, r1_before: float | None, r1_after: float | None) -> bool:
    """Whether the term and R1 have stopped changing between two updates.

    Args:
        change: The relative change of the term (:func:`term_change`), ``None`` if not known.
        r1_before: R1 of the earlier model, ``None`` if not known.
        r1_after: R1 of the later model, ``None`` if not known.

    Returns:
        True if ``change`` is below ``TERM_TOLERANCE`` and both R1 are known and differ by at
        most ``R1_TOLERANCE``, at the four decimals SHELXL prints. An unknown R1 (an earlier model
        no SHELXL run has refined, so without a ``REM R1`` line) is not a converged one.
    """
    known = None not in (change, r1_before, r1_after)
    return known and not _moved(change, r1_before, r1_after)


def _shelxl_stamp(text: str) -> str | None:
    """The line with which SHELXL dates a ``.res``; ``None`` in instructions it did not write."""
    found = _STAMP.search(text)
    return found[0].strip() if found else None


def compare(
    before: Source,
    after: Source,
    *,
    term: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray] | None = None,
    mask: np.ndarray | None = None,
    runs: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
) -> SinceLast:
    """Compare the geometry the last term was computed for with the current one.

    Args:
        before: The recorded instructions (those of the previous update).
        after: The current instructions, before any damping.
        term: ``(hkl_before, before, hkl_after, after)`` for ``term_change``; ``None`` skips
            the term.
        mask: The solvent mask's part of the later term, for ``term_change``.
        runs: What computed the earlier and the later term, each with the ``model`` and
            ``settings`` of :func:`formfactory.core.provenance.describe`; ``None`` takes them
            to be the same.

    Returns:
        The changes and the verdict.
    """
    old, new = parse_shelx(before.text, before.path), parse_shelx(after.text, after.path)
    shifts = atom_shifts(old, new)
    edited = tuple(edited_atoms(old, new))
    n_left_out = len(old.atoms) + len(new.atoms) - 2 * len(shifts)
    atom, shift = max(shifts, key=lambda item: item[1]) if shifts else (None, None)
    change = None if term is None else term_change(*term, mask)
    r1_before, r1_after = r1_from_instructions(before.text), r1_from_instructions(after.text)
    other_run: tuple[str, ...] = ()
    if runs is not None:
        earlier, later = runs
        model = model_change(earlier.get("model", {}), later["model"]) is not None
        settings = earlier.get("settings", {})
        other_run = ("model",) * model + tuple(
            key for key, value in later["settings"].items() if settings.get(key) != value
        )
    stamp = _shelxl_stamp(after.text)
    verdict: Verdict
    if stamp is None or stamp == _shelxl_stamp(before.text):
        verdict = "not refined"
    elif edited or n_left_out:
        verdict = "edited"
    elif other_run:
        verdict = "other run"
    elif _moved(change, r1_before, r1_after):
        verdict = "changing"
    elif change is None:
        verdict = "no term"
    elif r1_before is None or r1_after is None:
        verdict = "no R1"
    else:
        verdict = "converged"
    return SinceLast(
        shift_A=shift,
        atom=atom,
        n_shared=len(shifts),
        n_left_out=n_left_out,
        term_change=change,
        r1_before=r1_before,
        r1_after=r1_after,
        verdict=verdict,
        other_run=other_run,
        edited=edited,
    )
