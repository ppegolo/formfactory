"""Which features of a run go together: the compatibility table of each ``refine`` command.

A feature is a property of a run that changes what is computed: an option (``--exact``, a free
set), a card of the model (``TWIN``, ``EXTI``) or either (``SWAT``, or ``--solvent swat``). Each
is one test of the :class:`~formfactory.refine.options.EngineSpec` and the model
(:data:`FEATURES`).

:data:`TABLES` gives, for each command, its features and its refusals. A refusal names one
feature (the command does not take it), two (they do not go together) or three (two that do
not go together with the third).

:func:`check` applies the table once per run, after the run is resolved and the model read and
before form factors, merged data or SHELXL runs. The rules that need the data, the launch or the
form factors are applied where those first exist; the documentation page
``reference/combinations.md`` lists them, with the options and the message of each.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.core.settings import FRAGMENT_CELL, MOLECULE_PART, radiation_at
from formfactory.refine.options import D, EngineSpec, K, default
from formfactory.shelxl.instructions import EXTI_SWAT

if TYPE_CHECKING:
    from formfactory.structure.structure import Structure


@dataclass(frozen=True)
class Feature:
    """A feature of a run.

    Attributes:
        text: What it is, as the documentation names it.
        holds: Whether a run has it: ``holds(spec, model, mask)``, ``mask`` whether a solvent
            mask comes with the input (``NAME.mask.fab`` beside it, or the one an Olex2 CIF
            embeds).
    """

    text: str
    holds: Callable[[EngineSpec, Structure, bool], bool]


def _value(spec: EngineSpec, name: str) -> Any:
    """The value of an option of ``spec``, ``None`` if its command has no such option."""
    try:
        return spec[name]
    except KeyError:
        return None


def _card(model: Structure, key: str) -> bool:
    """Whether the model has a card of this name among those the reader leaves undecoded."""
    return any(card.key == key for card in model.undecoded)


def _rounds(spec: EngineSpec) -> bool:
    """Whether a run asks for more than one HAR round.

    ``--har-iterations`` above 1, or not given with ``--ff ml`` in ``refine kinematical``, whose
    loop then runs until converged. With ``--ff iam`` or ``table`` the run has one round, which
    is converged.
    """
    rounds = spec["har_iterations"]
    return rounds > 1 if rounds is not None else spec["ff"] == "ml"


def _external(spec: EngineSpec, mask: bool) -> bool:
    """Whether a ``.fab`` is added to F_c: ``--fab``, or a solvent mask with the input."""
    return _value(spec, "fab") is not None or mask


def _ml_term(spec: EngineSpec) -> bool:
    """Whether ``--fab`` is a ``.fab`` that ``formfactory fab`` wrote with its ML term.

    The record that command writes beside it (``NAME.fab.json``) names a density model and the
    file's SHA-256.
    """
    fab = _value(spec, "fab")
    if fab is None or not Path(fab).is_file() or not Path(f"{fab}.json").is_file():
        return False
    try:
        written = json.loads(Path(f"{fab}.json").read_text())
    except (OSError, ValueError):
        return False
    return (
        isinstance(written, dict)
        and "model" in written
        and written.get("sha256") == hashlib.sha256(Path(fab).read_bytes()).hexdigest()
    )


#: Every feature, by the name the tables use.
FEATURES: dict[str, Feature] = {
    # form factors
    "iam": Feature("spherical atoms (--ff iam)", lambda s, m, k: s["ff"] == "iam"),
    "ml": Feature("ML form factors (--ff ml)", lambda s, m, k: s["ff"] == "ml"),
    "table": Feature("an external table (--ff table)", lambda s, m, k: s["ff"] == "table"),
    "no_ff": Feature("no --ff", lambda s, m, k: s["ff"] is None),
    "no_table": Feature(
        "--ff table without --table", lambda s, m, k: s["ff"] == "table" and not s["table"]
    ),
    "exact": Feature("the exact density response (--exact)", lambda s, m, k: s["exact"]),
    "fragment": Feature(
        "a fragment predicted on its own (--fragment)", lambda s, m, k: bool(s["fragment"])
    ),
    "molecule": Feature(
        "molecules predicted in isolation (--unit molecule)",
        lambda s, m, k: s["unit"] == "molecule",
    ),
    "electron": Feature(
        "electron radiation",
        lambda s, m, k: radiation_at(s["radiation"], m.wavelength) == "electron",
    ),
    # the protocol
    "rounds": Feature(
        "several Hirshfeld atom refinement (HAR) rounds (--har-iterations)",
        lambda s, m, k: _rounds(s),
    ),
    "disorder_steps": Feature(
        "dense steps on the disorder subspace (--disorder-steps on a model with PART)",
        lambda s, m, k: s["disorder_steps"] > 0 and bool(m.parts.any()),
    ),
    "released": Feature(
        "restraints of well-ordered atoms released (--release-ordered)",
        lambda s, m, k: s["release_ordered"] is not None,
    ),
    "free_h_ordered": Feature(
        "free hydrogens of ordered atoms (--free-h ordered)",
        lambda s, m, k: s["free_h"] == "ordered",
    ),
    "free_h_all": Feature("free hydrogens (--free-h all)", lambda s, m, k: s["free_h"] == "all"),
    # the data
    "free_fraction": Feature(
        "a random free set (--free-fraction)", lambda s, m, k: s["free_fraction"] > 0
    ),
    "free_file": Feature(
        "a deposited free set (--free-file)", lambda s, m, k: s["free_file"] is not None
    ),
    "folds": Feature("K-fold cross-validation (--folds)", lambda s, m, k: s["folds"] >= 2),
    "shelxl_merge": Feature(
        "SHELXL's merge (--merge shelxl)", lambda s, m, k: s["merge"] == "shelxl"
    ),
    "jana_m90_alone": Feature(
        "--jana-m90 without --jana-m42", lambda s, m, k: bool(s["jana_m90"]) and not s["jana_m42"]
    ),
    "jana_blocks_alone": Feature(
        "--jana-blocks without --jana-m42",
        lambda s, m, k: bool(s["jana_blocks"]) and not s["jana_m42"],
    ),
    # the machine
    "distributed": Feature("several processes (--distributed)", lambda s, m, k: s["distributed"]),
    # the model, and what is added to it
    "twin": Feature("a twin (TWIN)", lambda s, m, k: bool(m.twin)),
    "swat": Feature(
        "diffuse solvent (SWAT, or --solvent swat)",
        lambda s, m, k: _card(m, "SWAT") or _value(s, "solvent") == "swat",
    ),
    "extinction": Feature("extinction (EXTI)", lambda s, m, k: _card(m, "EXTI")),
    "fab": Feature(
        "an external .fab added to F_c (--fab, or a solvent mask with the input)",
        lambda s, m, k: _external(s, k),
    ),
    "ml_fab": Feature(
        "a .fab with formfactory's ML term (--fab, its .fab.json beside it)",
        lambda s, m, k: _ml_term(s),
    ),
    "abin": Feature("an ABIN card", lambda s, m, k: _card(m, "ABIN")),
    "abin_alone": Feature(
        "an ABIN card without a .fab", lambda s, m, k: _card(m, "ABIN") and not _external(s, k)
    ),
    "disorder": Feature("disorder (PART)", lambda s, m, k: bool(m.parts.any())),
    "rigid": Feature(
        "rigid groups (AFIX m6, m9)", lambda s, m, k: any(a.group is not None for a in m.atoms)
    ),
}

#: The settings of the ML form factors, which have no effect with other form factors.
ML_SETTINGS = ("partition", "unit", "charge", "multiplicity", "fragment")


@dataclass(frozen=True)
class Rule:
    """A refusal: a run with every one of ``features`` is refused with ``error(message)``.

    Attributes:
        features: One, two or three names of :data:`FEATURES`.
        message: The refusal.
        error: The exception raised.
    """

    features: tuple[str, ...]
    message: str
    error: type[InputError] = InputError


@dataclass(frozen=True)
class Table:
    """The compatibility table of one command.

    Attributes:
        features: The features the command has; the refusals may name others, which the
            command refuses alone.
        rules: The refusals, in the order they are tested.
    """

    features: tuple[str, ...]
    rules: tuple[Rule, ...]


_NEEDS_ML = "needs --ff ml"
_ML_FAB = (
    "--fab names a .fab with formfactory's ML term (a .fab.json beside it), which ML or "
    "tabulated form factors would count twice; refine with --ff iam, or give the solvent "
    "mask alone"
)
_KINEMATICAL = Table(
    features=(
        "iam",
        "ml",
        "table",
        "exact",
        "fragment",
        "molecule",
        "electron",
        "rounds",
        "disorder_steps",
        "released",
        "free_h_ordered",
        "free_h_all",
        "free_fraction",
        "free_file",
        "shelxl_merge",
        "distributed",
        "twin",
        "swat",
        "extinction",
        "fab",
        "ml_fab",
        "abin",
        "disorder",
        "rigid",
    ),
    rules=(
        Rule(("exact", "iam"), f"--exact {_NEEDS_ML}"),
        Rule(("exact", "table"), f"--exact {_NEEDS_ML}"),
        Rule(("exact", "fragment"), "--exact does not support --fragment"),
        Rule(("fragment", "iam"), f"--fragment {_NEEDS_ML}"),
        Rule(("fragment", "table"), f"--fragment {_NEEDS_ML}"),
        Rule(("fragment", "molecule"), "--fragment needs --unit cell"),
        Rule(("no_table",), "--ff table needs --table"),
        Rule(("molecule", "iam"), f"--unit molecule {_NEEDS_ML}"),
        Rule(("molecule", "table"), f"--unit molecule {_NEEDS_ML}"),
        Rule(("distributed", "exact"), "--distributed does not support --exact"),
        Rule(("distributed", "molecule"), "--distributed does not support --unit molecule"),
        Rule(("distributed", "free_fraction"), "--distributed does not support --free-fraction"),
        Rule(("distributed", "free_file"), "--distributed does not support --free-file"),
        Rule(("ml_fab", "ml"), _ML_FAB),
        Rule(("ml_fab", "table"), _ML_FAB),
        Rule(
            ("abin_alone",),
            "the input has an ABIN card: pass --fab FILE with its .fab, or remove the card",
        ),
        Rule(("swat", "extinction"), EXTI_SWAT, UnsupportedModel),
        Rule(("twin", "extinction"), "EXTI with TWIN is not implemented", UnsupportedModel),
        Rule(("molecule", "disorder"), MOLECULE_PART),
        Rule(("exact", "twin"), "the exact density response with TWIN", UnsupportedModel),
    ),
)

_DYNAMICAL = Table(
    features=(
        "iam",
        "ml",
        "table",
        "fragment",
        "molecule",
        "rounds",
        "folds",
        "distributed",
        "disorder",
    ),
    rules=(
        Rule(
            ("no_ff",),
            "--ff is required: iam (spherical atoms), ml (ML Hirshfeld, --model) or "
            "table (an electron .tsc, --table)",
        ),
        Rule(("no_table",), "--ff table needs --table"),
        Rule(("jana_m90_alone",), "--jana-m90 needs --jana-m42"),
        Rule(("jana_blocks_alone",), "--jana-blocks needs --jana-m42"),
        Rule(("ml", "fragment", "molecule"), FRAGMENT_CELL),
        Rule(("ml", "molecule", "disorder"), MOLECULE_PART),
    ),
)

#: The table of each command.
TABLES: dict[str, Table] = {K: _KINEMATICAL, D: _DYNAMICAL}


def check(spec: EngineSpec, model: Structure, *, mask: bool = False) -> None:
    """Refuse a run whose settings are not accepted or whose features do not go together.

    The settings are checked first (:attr:`~formfactory.refine.options.EngineSpec.settings`),
    then the refusals of the command's table in their order. With ``--ff iam`` or ``table``, a
    setting of ``ML_SETTINGS`` that the structure's ``NAME.formfactory.yaml`` gives has no effect
    and is left out of the features; given as a flag, it counts.

    Args:
        spec: The run.
        model: The model it refines or tabulates, as read.
        mask: A solvent mask comes with the input: ``NAME.mask.fab`` beside it, or the ``.fab``
            an Olex2 CIF embeds (``refine kinematical`` takes ``--fab`` instead, when given).

    Raises:
        UnsupportedModel: The run has the features of a refusal the table gives as one.
        InputError: A setting is refused, or the run has the features of another refusal.
    """
    settings = spec.settings
    if spec["ff"] in ("iam", "table"):
        spec = spec.with_values(
            **{
                name: default(name, spec.command)
                for name in ML_SETTINGS
                if settings.origins[name] == "yaml"
            }
        )
    table = TABLES[spec.command]
    held = {
        name
        for rule in table.rules
        for name in rule.features
        if FEATURES[name].holds(spec, model, mask)
    }
    for rule in table.rules:
        if held.issuperset(rule.features):
            if rule.error is UnsupportedModel:
                raise UnsupportedModel(rule.message)
            raise InputError(rule.message)
