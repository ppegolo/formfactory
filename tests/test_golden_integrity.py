"""The sha256 of every data file the tests read is pinned in ``tests/data/golden.sha256``.

Every file under ``tests/data`` except the ``README`` files is listed, together with the Jana2020
deposit in ``docs/tutorials_data/glycine-dynamical`` that ``test_glycine_forward.py`` reads. The
stored files must match these hashes, so that a reference cannot appear or change unnoticed.
When a reference legitimately changes, regenerate it with the tool that builds it, update its hash
in ``golden.sha256`` in the same commit and say so in the pull request.
"""

import hashlib

from helpers import DATA

HASHES_FILE = DATA.parent / "golden.sha256"


def _parse_hashes(text: str) -> dict[str, str]:
    out = {}
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        digest, name = line.split(maxsplit=1)
        out[name.strip()] = digest
    return out


def test_golden_hashes_match_the_pinned_list() -> None:
    """Every listed golden file exists and its sha256 matches ``golden.sha256``."""
    expected = _parse_hashes(HASHES_FILE.read_text())
    assert expected, "golden.sha256 is empty"
    mismatches = []
    for name, digest in expected.items():
        path = HASHES_FILE.parent / name
        if not path.is_file():
            mismatches.append(f"{name}: missing")
            continue
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        if actual != digest:
            mismatches.append(f"{name}: expected {digest}, got {actual}")
    assert not mismatches, (
        "golden data under tests/data/ changed or went missing: "
        + "; ".join(mismatches)
        + ". If a reference legitimately changed, regenerate it and update golden.sha256 in the "
        "same commit."
    )


def test_every_data_file_is_pinned() -> None:
    """Every file under ``tests/data`` other than a ``README`` is listed in ``golden.sha256``."""
    listed = set(_parse_hashes(HASHES_FILE.read_text()))
    root = HASHES_FILE.parent
    unlisted = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and path != HASHES_FILE
        and not path.name.startswith("README")
        and path.relative_to(root).as_posix() not in listed
    )
    assert not unlisted, f"data files missing from golden.sha256: {unlisted}"
