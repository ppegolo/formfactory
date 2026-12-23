"""The restraint cards of a model, their atom names resolved as SHELXL resolves them.

``DFIX``, ``DANG``, ``SADI`` and ``FLAT`` (``parse_restraints``), ``SIMU`` (``parse_simu``), the
``RIGU``, ``DELU`` and ``ISOR`` on every atom or residue (``adp_restraint_cards``) and ``SUMP``
(``shelx_sump``), read into the records of ``formfactory.refine.engine.refinement.restraints``.
"""

from __future__ import annotations

import collections
import logging
from collections.abc import Iterator, Sequence
from typing import TYPE_CHECKING

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.refine.engine.refinement.restraints import (
    ESDS,
    AdpEsds,
    DistanceRestraint,
    EqualDistanceRestraint,
    PlanarityRestraint,
    Restraint,
    SimilarAdpRestraint,
    SumRestraint,
    merged_esd,
    shelxl_esd,
)
from formfactory.structure.cards import is_float

if TYPE_CHECKING:
    from formfactory.structure.structure import Atom, Instruction, Structure

log = logging.getLogger(__name__)


def parse_restraints(structure: Structure) -> list[Restraint]:
    """Parse the ``DFIX``/``DANG``/``SADI``/``FLAT`` restraints of a model.

    A ``SADI`` card with a residue qualifier is one set over every residue it applies to, and
    ``SADI`` cards of the same esd that share a pair are one set, as SHELXL joins them.

    Args:
        structure: The model whose cards hold the restraints and whose atoms the names
            resolve to.

    Returns:
        The restraint objects; names that do not resolve to exactly one atom drop the pair
        they belong to, with a warning for a name absent from some residue of the card's class
        or on a symmetry equivalent (``O1_$1``).

    Raises:
        InputError: A name, other than one on a symmetry equivalent, matches no atom in any
            residue the card applies to, or a residue qualifier matches no residue.
        UnsupportedModel: A ``DFIX`` or ``DANG`` target is a free-variable code (15 or more in
            magnitude), which SHELXL refines.
    """
    atoms = list(structure.atoms)
    order = _restraint_index(atoms)
    residues = _residue_names(atoms)
    restraints: list = []
    equal: list[tuple[float, list[tuple[int, int]]]] = []
    unresolved: set[str] = set()
    for line in structure.undecoded:
        card = line.key
        if card not in ("DFIX", "DANG", "SADI", "FLAT"):
            continue
        rest = line.tokens[1:]
        target = None
        sigma = ESDS[card][0]
        if card in ("DFIX", "DANG"):
            if not rest or not is_float(rest[0]):
                continue
            target, rest = float(rest[0]), rest[1:]
            if abs(target) >= 15:
                raise UnsupportedModel(
                    f"{card} {line.tokens[1]}: a free-variable target is not supported"
                )
        if rest and is_float(rest[0]):
            sigma, rest = float(rest[0]), rest[1:]
        elif card == "FLAT" and rest and is_float(rest[-1]):  # sigma written after the names
            sigma, rest = float(rest[-1]), rest[:-1]
        if card == "SADI":
            equal.append((sigma, []))
        sigma = shelxl_esd(card, sigma)
        # ``DFIX_222`` / ``DFIX_LYS``: the card applies within that residue (each residue of
        # the class, separately), so its bare labels read as ``LABEL_residue``.
        _check_suffixes(line, rest)
        scopes = _scopes(line.tokens[0], atoms, residues)
        missing = [
            name
            for name in rest
            if "$" not in name and not any(_qualify(name, scope) in order for scope in scopes)
        ]
        if missing:
            raise InputError(f"{line.tokens[0]}: no atom named {', '.join(missing)}")
        _warn_low_links(line, rest, scopes, order)
        for scope in scopes:
            labels = [_qualify(name, scope) for name in rest]
            unresolved.update(name for name in labels if name not in order)
            if card == "FLAT":
                restraints += _planes(order, atoms, labels, sigma)
                continue
            pairs = [
                (i, j)
                for a, b in zip(labels[0::2], labels[1::2], strict=False)
                for i, j in _pairs(order, atoms, a, b)
            ]
            if card == "SADI":
                equal[-1][1].extend(pairs)
            else:
                assert target is not None  # DFIX/DANG only reach here past the target parse
                restraints += [DistanceRestraint(i, j, target, sigma) for i, j in pairs]
    if unresolved:
        shown = ", ".join(sorted(unresolved)[:10]) + (" ..." if len(unresolved) > 10 else "")
        log.warning(
            f"{len(unresolved)} atom name(s) in DFIX/DANG/SADI/FLAT cards match no atom: "
            f"{shown}; their restraints are dropped"
        )
    return restraints + _joined(equal)


def parse_simu(structure: Structure) -> list[SimilarAdpRestraint]:
    """Parse the ``SIMU`` cards.

    ``SIMU s[0.04] st[2s] dmax[2.0] atoms``: names are labels (``LABEL_residue`` with a residue
    number or alias), ``first > last`` ranges in file order and ``$El`` elements; a residue
    qualifier on the card (``SIMU_EOH``, ``SIMU_*``) makes one restraint in each residue it
    applies to, on the non-hydrogen atoms of that residue when no atom is named.

    Args:
        structure: Model whose cards hold the ``SIMU`` restraints; its atoms resolve the names;
            a name that matches no atom is logged as a warning.

    Returns:
        The restraint of every card, one for each residue of a qualified card.

    Raises:
        InputError: A label matches no atom in any residue the card applies to, or a residue
            qualifier matches no residue.
    """
    atoms = list(structure.atoms)
    index = _restraint_index(atoms)
    residues = _residue_names(atoms)
    cards: list[SimilarAdpRestraint] = []
    unresolved: set[str] = set()
    for line in structure.undecoded:
        if line.key != "SIMU":
            continue
        rest = list(line.tokens[1:])
        values: list[float] = []
        while rest and len(values) < 3 and is_float(rest[0]):
            values.append(float(rest.pop(0)))
        s = values[0] if values else ESDS["SIMU"][0]
        st = shelxl_esd("SIMU", values[1] if len(values) > 1 else 2 * s)
        s = shelxl_esd("SIMU", s)
        dmax = values[2] if len(values) > 2 else 2.0
        if not rest and not line.scope:
            cards.append(SimilarAdpRestraint(s, st, dmax, None))
            continue
        scopes = _scopes(line.tokens[0], atoms, residues)
        missing = [
            name
            for name in rest
            if name != ">"
            and "$" not in name
            and not any(_qualify(name, scope) in index for scope in scopes)
        ]
        if missing:
            raise InputError(f"{line.tokens[0]}: no atom named {', '.join(missing)}")
        for scope in scopes:
            listed: list[int] = []
            if not rest:
                listed = [
                    k
                    for k, a in enumerate(atoms)
                    if a.residue == scope and a.element.upper() not in ("H", "D")
                ]
            k = 0
            while k < len(rest):
                name = rest[k] if rest[k].startswith("$") else _qualify(rest[k], scope)
                if k + 2 < len(rest) and rest[k + 1] == ">":
                    first, last = index.get(name), index.get(_qualify(rest[k + 2], scope))
                    if first and last:
                        listed += range(first[0], last[0] + 1)
                    k += 3
                    continue
                if name.startswith("$"):
                    element, _, where = name[1:].partition("_")  # $C, $C_*, $O_HOH
                    listed += [
                        i
                        for i, a in enumerate(atoms)
                        if a.element.upper() == element.upper()
                        and (scope is None or a.residue == scope)
                        and (where in ("", "*") or where.upper() in a.residue.upper().split("_"))
                    ]
                elif name in index:
                    listed += index[name]
                else:
                    unresolved.add(name)
                k += 1
            cards.append(SimilarAdpRestraint(s, st, dmax, sorted(set(listed))))
    if unresolved:
        log.warning(
            f"{len(unresolved)} atom name(s) in SIMU cards match no atom: "
            f"{', '.join(sorted(unresolved)[:10])}"
        )
    return cards


def adp_restraint_cards(structure: Structure) -> dict[str, AdpEsds]:
    """The esds of the ``RIGU``, ``DELU`` and ``ISOR`` restraints, SHELXL's for omissions.

    A card applies to every atom or, with a residue qualifier (``ISOR_ALA``, ``RIGU_12``,
    ``DELU_*``), to the atoms of each residue it names (``adp_scopes``). A ``RIGU`` or ``ISOR``
    card on named atoms is skipped: only these forms are restrained. ``s2`` is ``s1`` for
    ``RIGU`` and ``DELU`` and twice ``s1`` for ``ISOR`` when the card leaves it out; every esd is
    then raised as ``shelxl_esd`` raises it, and repeated cards of a kind and qualifier give the
    esds that ``merged_esd`` merges.

    Args:
        structure: The SHELX model.

    Returns:
        The esds by card name with its qualifier (``"ISOR"``, ``"ISOR_ALA"``), for the cards
        present.

    A residue qualifier that matches no residue is an ``InputError``.
    """
    out: dict[str, AdpEsds] = {}
    for card in structure.undecoded:
        key, tokens = card.key, card.tokens
        if key not in ("RIGU", "DELU", "ISOR"):
            continue
        if key != "DELU" and not all(is_float(t) for t in tokens[1:]):
            continue
        adp_scopes(structure, tokens[0])
        name = f"{key}_{card.scope}" if card.scope else key
        values = [float(t) for t in tokens[1:3] if is_float(t)]
        s1 = values[0] if values else ESDS[key][0]
        s2 = values[1] if len(values) > 1 else (2 * s1 if key == "ISOR" else s1)
        esds = AdpEsds(shelxl_esd(key, s1), shelxl_esd(key, s2))
        if name in out:
            esds = AdpEsds(*map(merged_esd, out[name], esds))
        out[name] = esds
    return out


def adp_scopes(structure: Structure, card: str) -> Sequence[str | None]:
    """The residues an ``RIGU``, ``DELU`` or ``ISOR`` card applies to, each on its own.

    Args:
        structure: The SHELX model.
        card: The card name with its residue qualifier, if any (``"ISOR"``, ``"RIGU_ALA"``).

    Returns:
        The residues of the qualifier (every residue but residue 0 for ``*``); ``[None]``,
        every atom, without one.

    A qualifier that matches no residue is an ``InputError``.
    """
    atoms = list(structure.atoms)
    return _scopes(card, atoms, _residue_names(atoms))


def shelx_sump(structure: Structure) -> list[SumRestraint]:
    """Read the ``SUMP c sigma m1 k1 m2 k2 ...`` restraints on the free variables.

    Each restrains ``sum_i m_i FVAR(k_i)`` to ``c`` with standard uncertainty ``sigma``.

    Args:
        structure: Model to read the ``SUMP`` cards from.

    Returns:
        The restraint of every card.

    Raises:
        UnsupportedModel: A ``SUMP`` card that is malformed, uses the overall scale ``FVAR 1`` or
            names a free variable the ``FVAR`` card does not list.
    """
    cards = []
    for card in structure.undecoded:
        if card.key != "SUMP":
            continue
        values = card.tokens[1:]
        if len(values) < 4 or len(values) % 2:
            raise UnsupportedModel("SUMP needs c, sigma and pairs of m, k")
        terms = [(float(m), int(float(k))) for m, k in zip(values[2::2], values[3::2], strict=True)]
        if any(k < 2 for _, k in terms):
            raise UnsupportedModel("SUMP on the overall scale FVAR 1")
        for _, k in terms:
            if k > len(structure.fvar):
                raise UnsupportedModel(
                    f"SUMP names FVAR {k}, the model lists {len(structure.fvar)}"
                )
        cards.append(SumRestraint(float(values[0]), float(values[1]), terms))
    return cards


def _restraint_index(atoms: list[Atom]) -> dict[str, tuple[int, ...]]:
    """Map the atom names a SHELX restraint file uses onto indices into ``atoms``, in upper case.

    A restraint file names atoms ``LABEL_residue``, the residue number or its ``RESI`` alias. A
    name matches several atoms in a disordered residue (``DFIX CA_2 CB_2`` means every ``PART``'s
    copy, as SHELXL reads it); every match is kept and ``PART`` pairs them later.
    """
    index: dict[str, list[int]] = {}
    counts = collections.Counter(a.label.upper() for a in atoms)
    for k, atom in enumerate(atoms):
        label = atom.label.upper()
        if counts[label] == 1:
            index.setdefault(label, []).append(k)
        for token in filter(None, atom.residue.upper().split("_")):
            index.setdefault(f"{label}_{token}", []).append(k)
    return {name: tuple(v) for name, v in index.items()}


def _residue_names(atoms: list[Atom]) -> dict[str, list[str]]:
    """The residue keys each residue number or class of ``atoms`` covers."""
    residues: dict[str, list[str]] = {}
    for a in atoms:
        for token in filter(None, a.residue.split("_")):
            names = residues.setdefault(token.upper(), [])
            if a.residue not in names:
                names.append(a.residue)
    return residues


def _scopes(
    card: str,
    atoms: list[Atom],
    residues: dict[str, list[str]],
) -> Sequence[str | None]:
    """The residues a card named ``card`` (``SIMU_ALA``) applies to (``[None]``: no qualifier).

    Raises:
        InputError: The qualifier matches no residue.
    """
    qualifier = card.upper().partition("_")[2]
    if not qualifier:
        return [None]
    if qualifier == "*":
        found = list(dict.fromkeys(a.residue for a in atoms if a.residue))
    else:
        found = residues.get(qualifier, [])
    if not found:
        raise InputError(
            f"{card}: the model has no residue {qualifier}; qualify the card with the number "
            "or class of a RESI card, or remove the qualifier"
        )
    return found


def _compatible(a: Atom, b: Atom) -> bool:
    """Different non-zero ``PART`` numbers are never present together; ``PART 0`` goes with any."""
    return a.part == b.part or a.part == 0 or b.part == 0


def _pairs(
    index: dict[str, tuple[int, ...]], atoms: list[Atom], first: str, second: str
) -> Iterator[tuple[int, int]]:
    """Every compatible pairing of two restraint names, expanded over disorder components."""
    for i in index.get(first, ()):
        for j in index.get(second, ()):
            if i != j and _compatible(atoms[i], atoms[j]):
                yield i, j


def _planes(
    index: dict[str, tuple[int, ...]], atoms: list[Atom], labels: list[str], sigma: float
) -> list[PlanarityRestraint]:
    """``FLAT`` restraints over named atoms, one plane per disorder component.

    A name that matches several atoms (each ``PART`` has its copy) takes the one of that
    part; ``PART 0`` joins all.
    """
    found = [index.get(name, ()) for name in labels]
    if any(len(f) == 0 for f in found):
        return []
    parts = sorted({atoms[k].part for f in found for k in f} - {0}) or [0]
    planes = []
    for part in parts:
        members = []
        for f in found:
            pick = [k for k in f if atoms[k].part in (0, part)]
            if len(pick) != 1:
                break
            members.append(pick[0])
        else:
            if len(members) >= 4:
                planes.append(PlanarityRestraint(members, sigma))
    return planes


def _joined(sets: list[tuple[float, list[tuple[int, int]]]]) -> list[EqualDistanceRestraint]:
    """SHELXL's ``SADI`` sets from those of the cards, each ``(esd as written, pairs)``.

    A card's pairs are taken once each, whichever their order, and a card left with fewer
    than two is dropped. Cards of the same esd that share a pair form one set, transitively.
    """
    groups: list[tuple[float, dict[frozenset[int], tuple[int, int]]]] = []
    for esd, pairs in sets:
        own: dict[frozenset[int], tuple[int, int]] = {}
        for pair in pairs:
            own.setdefault(frozenset(pair), pair)
        if len(own) < 2:
            continue
        joined = [g for g in groups if g[0] == esd and g[1].keys() & own.keys()]
        union: dict[frozenset[int], tuple[int, int]] = {}
        for group in joined:
            groups.remove(group)
            union.update(group[1])
        for key, pair in own.items():
            union.setdefault(key, pair)
        groups.append((esd, union))
    return [
        EqualDistanceRestraint(list(pairs.values()), shelxl_esd("SADI", esd))
        for esd, pairs in groups
    ]


def _qualify(name: str, residue: str | None) -> str:
    """The index key of a label on a residue-qualified card (``residue`` like ``LYS_222``).

    A bare label means the atom of that residue; ``_+``/``_-`` the next or previous residue
    number; an explicit ``_n`` is kept. The key is in upper case, as SHELXL reads names.
    """
    name = name.upper()
    if residue is None:
        return name
    tokens = [t for t in residue.upper().split("_") if t]
    number = next((t for t in tokens if is_float(t)), tokens[-1])
    base, _, suffix = name.partition("_")
    if not suffix:
        return f"{name}_{number}"
    if suffix in ("+", "-") and is_float(number):
        return f"{base}_{int(number) + (1 if suffix == '+' else -1)}"
    return name


def _suffixed(names: Sequence[str]) -> list[str]:
    """The names of ``names`` with a ``_+``/``_-`` residue suffix."""
    return [name for name in names if name.partition("_")[2] in ("+", "-")]


def _check_suffixes(line: Instruction, names: Sequence[str]) -> None:
    """Refuse ``_+``/``_-`` names on a card qualified by a residue number, as SHELXL does.

    SHELXL 2025/1 stops on ``DFIX_11 CA N_+`` and makes nothing of ``DFIX_11 CA_- N``.
    """
    suffixed = _suffixed(names)
    if suffixed and is_float(line.scope):
        raise InputError(
            f"{line.tokens[0]}: a residue suffix ({', '.join(suffixed)}) on a card "
            "qualified by a residue number is not read by SHELXL; name the atoms "
            "with explicit residue labels (C_9 N_10)"
        )


def _warn_low_links(
    line: Instruction,
    names: Sequence[str],
    scopes: Sequence[str | None],
    index: dict[str, tuple[int, ...]],
) -> None:
    """Warn once for a card whose ``_+``/``_-`` names reach a residue numbered below 10.

    The restraint is made, as the SHELXL manual describes; SHELXL 2025/1 makes none.
    """
    low = sorted(
        {
            label
            for scope in scopes
            if scope is not None
            for name in _suffixed(names)
            if (label := _qualify(name, scope)) in index and int(label.rpartition("_")[2]) < 10
        }
    )
    if low:
        log.warning(
            f"{line.tokens[0]}: SHELXL 2025/1 makes no restraint for a _+/_- reference "
            f"to a residue numbered below 10 ({', '.join(low)}); formfactory makes it, "
            "as the SHELXL manual describes"
        )
