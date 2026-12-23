"""The compatibility table: each refusal raised as written, the features each command counts,
and the table on the documentation page."""

from pathlib import Path

import pytest
from _pairs import ml_record, model_text, point_fab
from helpers import DATA

from formfactory.core.errors import InputError
from formfactory.refine.compatibility import FEATURES, TABLES, check
from formfactory.refine.options import D, K, resolve
from formfactory.structure.shelx import parse_shelx, read_hkl

TESTS = Path(__file__).parents[1]
PAGE = TESTS.parent / "docs" / "src" / "reference" / "combinations.md"

#: The flags of each feature that options alone give.
OPTIONS = {
    "iam": {"ff": "iam"},
    "ml": {"ff": "ml"},
    "table": {"ff": "table", "table": "t.tsc"},
    "no_ff": {"ff": None},
    "no_table": {"ff": "table"},
    "exact": {"exact": True},
    "fragment": {"fragment": ["C7:0:1"]},
    "molecule": {"unit": "molecule"},
    "rounds": {"har_iterations": 2},
    "disorder_steps": {"disorder_steps": 1},
    "released": {"release_ordered": 1.0},
    "free_h_ordered": {"free_h": "ordered"},
    "free_h_all": {"free_h": "all"},
    "free_fraction": {"free_fraction": 0.2},
    "free_file": {"free_file": "free.npy"},
    "folds": {"folds": 2},
    "shelxl_merge": {"merge": "shelxl"},
    "jana_m90_alone": {"jana_m90": "j.m90"},
    "jana_blocks_alone": {"jana_blocks": "B1"},
    "distributed": {"distributed": True},
}


def _run(command, names, tmp_path):
    """The run of ``command`` with the features ``names``, and its model."""
    text, hkl = model_text(frozenset(names))
    structure = parse_shelx(text)
    given = {"disorder_steps": 0} if command == K and "disorder_steps" not in names else {}
    if command == D:
        given["ff"] = "iam"
    for name in sorted(names):
        given |= OPTIONS.get(name, {})
    if set(names) & {"fab", "ml_fab", "abin"} and command == K:
        point_fab(structure, read_hkl(hkl).hkl, tmp_path / "mask.fab")
        given["fab"] = str(tmp_path / "mask.fab")
        if "ml_fab" in names:
            ml_record(tmp_path / "mask.fab")
            given.setdefault("ff", "iam")
    return resolve(command, given), structure


def _rules():
    return [(c, r) for c, t in TABLES.items() for r in t.rules]


@pytest.mark.parametrize(
    ("command", "rule"), _rules(), ids=[f"{c}-{'+'.join(r.features)}" for c, r in _rules()]
)
def test_each_refusal_is_raised_with_its_message(command, rule, tmp_path):
    spec, model = _run(command, rule.features, tmp_path)
    assert all(FEATURES[f].holds(spec, model, False) for f in rule.features)
    with pytest.raises(rule.error) as raised:
        check(spec, model)
    assert type(raised.value) is rule.error
    assert str(raised.value) == rule.message


def test_a_file_setting_of_the_ml_form_factors_counts_only_with_them(tmp_path):
    model = parse_shelx((DATA / "m.ins").read_text())
    (tmp_path / "m.formfactory.yaml").write_text(
        "unit: molecule\nfragment:\n  - {atoms: [C7], charge: 0, multiplicity: 1}\n"
    )
    structure = tmp_path / "m.ins"
    for given in ({"ff": "iam"}, {"ff": "table", "table": "t.tsc"}):
        check(resolve(K, given, structure=structure), model)
        with pytest.raises(InputError, match="^--unit molecule needs --ff ml$"):
            check(resolve(K, {**given, "unit": "molecule"}, structure=structure), model)
    with pytest.raises(InputError, match="^--fragment needs --unit cell$"):
        check(resolve(K, {"ff": "ml"}, structure=structure), model)


def test_a_mask_without_the_ml_record_is_a_plain_fab(tmp_path):
    fab = tmp_path / "m.fab"
    fab.write_text((DATA / "mask.fab").read_text())
    spec = resolve(K, {"fab": str(fab)})
    model = parse_shelx((DATA / "m.ins").read_text())
    assert not FEATURES["ml_fab"].holds(spec, model, False)
    ml_record(fab)
    assert FEATURES["ml_fab"].holds(spec, model, False)
    fab.write_text(fab.read_text() + "0 0 1 0.1 0.0\n")
    assert not FEATURES["ml_fab"].holds(spec, model, False)


def test_the_documentation_page_gives_every_refusal_and_feature():
    page = PAGE.read_text()
    for table in TABLES.values():
        for rule in table.rules:
            assert rule.message.split("{")[0] in page, rule.message
    for name in {f for t in TABLES.values() for f in t.features}:
        assert FEATURES[name].text in page, name
