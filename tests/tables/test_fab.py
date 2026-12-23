"""SHELXL's ``ABIN``: a ``.fab`` term added to F_c before the diffuse-solvent factor, per index."""

import re
import shutil
from dataclasses import replace

import numpy as np
import pytest
from _workspace import shelxl_gated
from helpers import DATA, StoredDensity, iam_engine, read_fcf

from formfactory.core.errors import InputError, UnsupportedModel
from formfactory.core.settings import Settings
from formfactory.refine.engine.refinement.specs import SolventSpec
from formfactory.refine.parameters import Constraints
from formfactory.shelxl.program import read_fcf_list, run_shelxl
from formfactory.structure.reflections import Reflections
from formfactory.structure.shelx import parse_shelx, write_hkl
from formfactory.tables.fab import read_fab


def _engine(ins, hkl, fo2, sig, fab):
    # SHELXL's SWAT 0.5 0.3 of the fixtures, below the U bound
    return iam_engine(
        ins, Reflections(hkl, fo2, sig), swat=True, solvent=SolventSpec(bounds=False, fab=fab)
    )


def test_fab_enters_before_the_swat_factor():
    """``abin.fcf``: SHELXL-2025/1 ``LIST 6`` of ``abin.ins`` (``swat.ins`` with ``ABIN``,
    ``L.S. 0``) with ``mask.fab``, a symmetric complex term (0.7 F of the glycine atoms
    displaced by (0.03, -0.02, 0.04))."""
    hkl, (fo2, sig, amp, phase) = read_fcf(DATA / "abin.fcf", "_refln_phase_calc")
    eng = _engine(DATA / "abin.ins", hkl, fo2, sig, read_fab(DATA / "mask.fab"))
    assert np.abs(np.abs(eng.fc()) - amp).max() < 0.02
    plain = _engine(DATA / "abin.ins", hkl, fo2, sig, None)
    assert np.abs(np.abs(plain.fc()) - amp).max() > 10  # the term matters here


def test_each_twin_component_takes_the_fab_of_its_own_index():
    """``abin_twin.fcf``: SHELXL ``LIST 4`` of ``abin_twin.ins`` (``twin.ins`` with ``ABIN``) with
    ``mask.fab``, which holds both the observed indices and their twin partners."""
    hkl, (fc2, fo2, sig) = read_fcf(DATA / "abin_twin.fcf", "_refln_observed_status")
    eng = _engine(DATA / "abin_twin.ins", hkl, fo2, sig, read_fab(DATA / "mask.fab"))
    mine = eng.fc2()
    assert np.abs(mine - fc2).sum() / fc2.sum() < 2e-4


def test_an_index_missing_from_the_fab_is_refused():
    hkl, (fo2, sig, *_) = read_fcf(DATA / "abin.fcf", "_refln_phase_calc")
    fab_hkl, fab = read_fab(DATA / "mask.fab")
    message = "1 reflections are not in the .fab, e.g. (0, 0, 2)"
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        _engine(DATA / "abin.ins", hkl, fo2, sig, (fab_hkl[1:], fab[1:]))


def test_a_symmetry_mate_of_a_listed_index_takes_its_value():
    """The same reflections written as their Friedel and screw-axis mates (``mask.fab`` lists only
    the SHELXL representatives) give the amplitudes SHELXL printed."""
    hkl, (fo2, sig, amp, _) = read_fcf(DATA / "abin.fcf", "_refln_phase_calc")
    mates = hkl * np.array([-1, 1, -1])
    mates[::2] *= -1
    eng = _engine(DATA / "abin.ins", mates, fo2, sig, read_fab(DATA / "mask.fab"))
    assert np.abs(np.abs(eng.fc()) - amp).max() < 0.02


def _the_loop_over_the_indices(structure, hkl, fab):
    known = {tuple(h): v for h, v in zip(np.asarray(fab[0]).tolist(), fab[1], strict=True)}
    out = np.empty(len(hkl), dtype=complex)
    for n, h in enumerate(hkl.tolist()):
        if tuple(h) in known:
            out[n] = known[tuple(h)]
            continue
        for rot, trans in structure.operations:
            mate = np.rint(np.array(h) @ rot).astype(int)
            phase = np.exp(2j * np.pi * np.dot(h, trans))
            if tuple(mate) in known:
                out[n] = phase * known[tuple(mate)]
                break
            if tuple(-mate) in known:
                out[n] = phase * np.conj(known[tuple(-mate)])
                break
        else:
            raise AssertionError(h)
    return out


def test_the_lookup_of_every_index_agrees_with_a_loop_over_the_indices():
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import fab_lookup

    structure = read_shelx(DATA / "abin.ins")
    rng = np.random.default_rng(3)
    hkl = np.unique(read_hkl(DATA / "m08.hkl").hkl, axis=0)
    route = rng.integers(0, 3, len(hkl))
    rot, _ = list(structure.operations)[1]
    listed = np.vstack(
        [
            hkl[route == 0],
            np.rint(hkl[route == 1] @ rot).astype(int),
            -np.rint(hkl[route == 2] @ rot).astype(int),
        ]
    )
    values = rng.normal(size=len(listed)) + 1j * rng.normal(size=len(listed))
    np.testing.assert_array_equal(
        fab_lookup(structure, hkl, (listed, values)),
        _the_loop_over_the_indices(structure, hkl, (listed, values)),
    )


@pytest.mark.full
def test_a_twin_without_basf_gets_the_fab_index_set_of_the_same_twin_with_basf(
    tmp_path, tiny_model
):
    from formfactory.shelxl.abin import make_fab

    for name, basf in (("with", True), ("without", False)):
        (tmp_path / name).mkdir()
        text = (DATA / "twin.ins").read_text()
        (tmp_path / name / "g.ins").write_text(text if basf else text.replace("BASF 0.3\n", ""))
        shutil.copy(DATA / "m08.hkl", tmp_path / name / "g.hkl")
        make_fab(tmp_path / name / "g.ins", Settings.resolve(model=str(tiny_model), device="cpu"))
    indices = [np.loadtxt(tmp_path / name / "g.fab")[:, :3] for name in ("with", "without")]
    np.testing.assert_array_equal(indices[0], indices[1])


#: the density model of a term whose ML half ``_without_ml`` makes zero
NO_MODEL = StoredDensity()


def _without_ml(monkeypatch):
    """Make the ML half of ``aspherical_term`` zero: the term is then minus the spherical F."""
    import torch

    from formfactory.formfactors.scattering import ml

    monkeypatch.setattr(ml, "expansion_parts", lambda *args, **kwargs: [])
    monkeypatch.setattr(
        ml,
        "parts_form_factors",
        lambda parts, n, radiation, device, dtype: (
            lambda q: torch.zeros(len(q), n, dtype=dtype, device=device)
        ),
    )


def test_the_abin_term_puts_an_atom_off_a_special_position_where_shelxl_does(monkeypatch):
    import gemmi

    from formfactory.tables.fab import aspherical_term

    symm = [f"SYMM {op.triplet()}" for op in list(gemmi.SpaceGroup("P 3 1 m").operations())[1:]]

    def structure(xyz):
        return parse_shelx(
            "\n".join(
                [
                    "TITL s",
                    "CELL 0.71073 5 5 7 90 90 120",
                    "ZERR 1 0 0 0 0 0 0",
                    "LATT -1",
                    *symm,
                    "SFAC C",
                    "UNIT 1",
                    "FVAR 1",
                    "C1 1 " + " ".join(map(str, xyz)) + " 11.0 0.05",
                    "HKLF 4",
                    "END",
                ]
            )
        )

    _without_ml(monkeypatch)
    hkl = np.array([[1, 0, 1], [1, 1, 2], [2, 1, 3], [3, 1, 0]])
    off, on = structure((0.21, 0.19, 0.3)), structure((0.21, 0.21, 0.3))  # SHELXL: y = x
    settings = Settings.resolve(device="cpu")
    term = aspherical_term(off, hkl, NO_MODEL, settings=settings)
    np.testing.assert_allclose(
        term, aspherical_term(on, hkl, NO_MODEL, settings=settings), atol=1e-10
    )


#: zero-cycle SHELXL input of a model without dispersion, ``{symm}`` and ``{atoms}`` to fill
ZERO_CYCLE = """TITL m
CELL 0.71073 6.1 7.2 8.3 90 103 90
ZERR 1 0 0 0 0 0 0
LATT -1
{symm}SFAC C H O
DISP $C 0 0 0
DISP $H 0 0 0
DISP $O 0 0 0
UNIT 4 4 4
L.S. 0
LIST 4
{atoms}HKLF 4
END
"""


@shelxl_gated
@pytest.mark.parametrize(
    ("symm", "atoms", "refusal"),
    [
        (
            "",
            "FVAR 1 0.4 0.5\n"
            "C1 1 20.75 0.31 0.12 11.0 0.03\n"
            "C2 1 10.6 0.45 0.33 11.0 20.15\n"
            "O1 3 0.71 0.12 0.58 11.0 0.03 10.025 0.035 0.002 -0.003 0.004\n"
            "O2 3 0.12 0.82 0.47 11.0 0.03 0.025 0.035 0.002 -0.003 30.02\n",
            "a free-variable code on the coordinates of C1",
        ),
        (
            "SYMM -X, Y, -Z\n",
            "FVAR 1\n"
            "C1 1 0.0 0.2 0.0 11.0 0.03\n"
            "AFIX 3\nH1 2 0.0 0.35 0.0 11.0 -1.5\nAFIX 0\n"
            "O1 3 0.21 0.12 0.33 11.0 0.035 0.03 0.04 0.002 -0.003 0.004\n",
            "a riding atom on a special position",
        ),
        (
            "SYMM -X, Y, -Z\n",
            "FVAR 1\n"
            "AFIX 6\nC1 1 0.0 0.2 0.0 11.0 0.03 0.035 0.025 0.0 0.004 0.0\n"
            "C2 1 0.18 0.26 0.11 11.0 0.03\nO1 3 0.25 0.39 0.06 11.0 0.04\nAFIX 0\n"
            "O2 3 0.21 0.82 0.33 11.0 0.035\n",
            "an atom of a rigid group on a special position",
        ),
    ],
    ids=["codes", "rider_on_site", "group_on_site"],
)
def test_the_abin_term_is_that_of_shelxl_for_models_the_engine_does_not_refine(
    monkeypatch, tmp_path, symm, atoms, refusal
):
    """Free-variable codes and holds on part of an atom's coordinates or ``U``, a rider on a
    special position and a rigid group on one: SHELXL's ``F_c^2`` at zero cycles is that of the
    term's model (with the occupancy 11 of an atom on the two-fold axis the share 0.5)."""
    from formfactory.tables.fab import aspherical_term

    text = ZERO_CYCLE.format(symm=symm, atoms=atoms)
    structure = parse_shelx(text)
    with pytest.raises(UnsupportedModel, match=re.escape(refusal)):
        Constraints.of(structure, riding="translate")
    (tmp_path / "m.ins").write_text(text)
    hkl = np.array([i for i in np.ndindex(9, 9, 9) if i != (4, 4, 4)]) - 4
    write_hkl(tmp_path / "m.hkl", hkl, np.ones(len(hkl)), np.ones(len(hkl)))
    run_shelxl(tmp_path / "m.ins", tmp_path / "m.log", threads=1)
    rows = read_fcf_list(tmp_path / "m.fcf")
    _without_ml(monkeypatch)
    term = aspherical_term(
        structure, rows[:, :3].astype(int), NO_MODEL, settings=Settings.resolve(device="cpu")
    )
    assert np.abs(np.abs(term) ** 2 - rows[:, 3]).sum() / rows[:, 3].sum() < 2e-4


def test_the_abin_term_places_a_rider_whose_pivot_rides_after_its_pivot(monkeypatch):
    """A rider on a pivot that rides itself (which the SHELX reader never produces) keeps its
    offset from the pivot after the pivot is moved to its ``AFIX`` distance."""
    from formfactory.tables.fab import aspherical_term

    text = ZERO_CYCLE.format(
        symm="",
        atoms="FVAR 1\nC1 1 0.1 0.2 0.3 11.0 0.03\n"
        "AFIX 13 1.2\nO1 3 0.2 0.2 0.3 11.0 0.03\nAFIX 3\n"
        "H1 2 0.25 0.3 0.3 11.0 0.04\nAFIX 0\n",
    )
    written = parse_shelx(text)
    chain = replace(written, atoms=(*written.atoms[:2], replace(written.atoms[2], pivot=1)))
    with pytest.raises(UnsupportedModel, match="^a riding atom's pivot rides itself"):
        Constraints.of(chain, riding="translate")
    # O1 moves to 1.2 / 0.61 times its offset along a from C1, and H1 by as much
    shift = (1.2 / 0.61 - 1) * 0.1
    placed = parse_shelx(
        text.replace("O1 3 0.2", f"O1 3 {0.2 + shift!r}")
        .replace("H1 2 0.25", f"H1 2 {0.25 + shift!r}")
        .replace("AFIX 3\n", "AFIX 0\n")
    )
    _without_ml(monkeypatch)
    hkl = np.array([[1, 0, 1], [1, 1, 2], [2, 1, 3], [3, 1, 0], [0, 2, 1]])
    settings = Settings.resolve(device="cpu")
    np.testing.assert_allclose(
        aspherical_term(chain, hkl, NO_MODEL, settings=settings),
        aspherical_term(placed, hkl, NO_MODEL, settings=settings),
        atol=1e-10,
    )
