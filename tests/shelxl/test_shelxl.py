"""The SHELXL/ABIN route: running SHELXL, reading its output, and instruction handling."""

import os
import re
import shutil
import subprocess

import numpy as np
import pytest
from _workspace import shelxl_gated
from helpers import DATA

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.core.settings import Settings
from formfactory.structure.shelx import parse_shelx
from formfactory.structure.source import Source


def test_damp_coordinates_under_relaxes_only_matched_atoms(tmp_path):
    from formfactory.shelxl.instructions import damp_coordinates
    from formfactory.structure.shelx import read_shelx

    head = "TITL t\nCELL 0.71073 5 6 20 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT -1\nSFAC C H\nUNIT 1 1\n"
    before = (
        head + "C1 1 0.100000 0.200000 0.300000 11.00000 0.02000 0.02000 =\n 0.02000 0 0 0\n"
        "H1 2 0.500000 0.500000 0.500000 11.00000 -1.20000\nHKLF 4\nEND\n"
    )
    after = (
        head + "C1 1 0.100000 0.200000 0.300000 11.00000 0.02000 0.02000 =\n 0.02000 0 0 0\n"
        "H1 2 0.700000 0.500000 0.900000 11.00000 -1.20000\n"
        "Q1 1 0.9 0.9 0.9 11.0 0.05 1.0\nHKLF 4\nEND\n"
    )
    (tmp_path / "b.res").write_text(before)
    mixed = damp_coordinates(after, read_shelx(tmp_path / "b.res"), 0.5)
    assert "H1 2 0.600000 0.500000 0.700000 11.00000 -1.20000" in mixed
    assert "C1 1 0.100000 0.200000 0.300000" in mixed
    assert " 0.02000 0 0 0\n" in mixed  # continuation line untouched
    assert "Q1 1 0.9 0.9 0.9" in mixed  # unmatched peak passes through
    assert damp_coordinates(after, read_shelx(tmp_path / "b.res"), 1.0) == after


def test_damp_coordinates_pairs_alternate_conformers_by_part(tmp_path):
    from formfactory.shelxl.instructions import damp_coordinates
    from formfactory.structure.shelx import read_shelx

    head = (
        "TITL t\nCELL 0.71073 5 6 20 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT -1\nSFAC C\nUNIT 1\n"
        "FVAR 1.0 0.5\n"
    )

    def model(x1, x2):
        return (
            head
            + "PART 1 21.\n"
            + f"C1 1 {x1:.6f} 0.200000 0.300000 21.00000 0.02000\n"
            + "PART 2 -21.\n"
            + f"C1 1 {x2:.6f} 0.200000 0.300000 -21.00000 0.02000\n"
            + "PART 0\nHKLF 4\nEND\n"
        )

    (tmp_path / "b.res").write_text(model(0.1, 0.6))
    damped = damp_coordinates(model(0.3, 0.8), read_shelx(tmp_path / "b.res"), 0.5)
    (tmp_path / "d.res").write_text(damped)
    x = {a.part: a.frac[0] for a in read_shelx(tmp_path / "d.res").atoms}
    assert x == {1: pytest.approx(0.2), 2: pytest.approx(0.7)}


def test_damp_coordinates_keeps_fixed_and_free_variable_coordinates(tmp_path):
    from formfactory.shelxl.instructions import damp_coordinates
    from formfactory.structure.shelx import read_shelx

    head = (
        "TITL t\nCELL 0.71073 5 6 20 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT -1\nSFAC C\nUNIT 1\n"
        "FVAR 1.0 0.5\n"
    )

    def model(x, z):
        return head + f"C1 1 {x} 0.200000 {z} 11.00000 0.02000\nHKLF 4\nEND\n"

    (tmp_path / "b.res").write_text(model("0.100000", "10.500000"))
    for code in ("10.500000", "21.500000"):
        after = model("0.300000", code)
        damped = damp_coordinates(after, read_shelx(tmp_path / "b.res"), 0.5)
        assert damped == model("0.200000", code)
        assert damp_coordinates(after, read_shelx(tmp_path / "b.res"), 1.0) == after


def test_damp_coordinates_damps_atoms_under_a_negative_part(tmp_path):
    from formfactory.shelxl.instructions import damp_coordinates
    from formfactory.structure.shelx import parse_shelx

    head = (
        "TITL t\nCELL 0.71073 5 6 20 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT -1\nSFAC C\nUNIT 1\n"
        "FVAR 1.0\n"
    )

    def model(x):
        return (
            head + f"PART -1\nC1 1 {x:.6f} 0.200000 0.300000 11.00000 0.02000\n"
            "PART 0\nHKLF 4\nEND\n"
        )

    damped = damp_coordinates(model(0.3), parse_shelx(model(0.1)), 0.5)
    assert parse_shelx(damped).atoms[0].frac[0] == pytest.approx(0.2)


def test_damp_coordinates_damps_coordinates_on_a_continuation_line(tmp_path):
    from formfactory.shelxl.instructions import damp_coordinates
    from formfactory.structure.shelx import parse_shelx

    head = "TITL t\nCELL 0.71073 5 6 20 90 90 90\nZERR 4 0 0 0 0 0 0\nLATT -1\nSFAC C\nUNIT 1\n"

    def model(x, z):
        return head + f"C1 1 {x} =   ! split\n  0.200000  {z}= \n 11.00000 0.02000\nHKLF 4\nEND\n"

    damped = damp_coordinates(
        model("0.300000", "0.500000"), parse_shelx(model("0.100000", "0.300000")), 0.5
    )
    assert damped == model("0.200000", "0.400000")


PROTEIN_INS = """TITL protein
CELL 0.71073 5.9279 12.2597 5.7939 90 90 90
LATT -1
SYMM 0.5+X,0.5-Y,-Z
SFAC C H N O S
UNIT 12 28 4 8 1
MERG 2
CGLS 20
BLOC 1
SWAT 0.5 100
DELU C1 > C10
SIMU 0.04 0.08 1.7 C1 > C10
RIGU C1 > C10
ISOR_EOH C1 C2 O
DFIX 1.54 C1 C2
DANG 2.5 C1 C3
SADI C1 C2 C3 C4
FLAT C1 C2 C3 C4
CHIV 2.5 C1
FREE C1 C2
PART 1
FVAR 1.0 0.5
ANIS
O1    4     0.726744  0.083786  0.624365  11.00000  0.00668  0.00708 =
 0.00579  0.00049 -0.00066  0.00248
HKLF 4
END
"""


def test_with_disp_inserts_the_cards_after_the_last_sfac_line_and_its_continuation():
    text = "TITL t\nSFAC C H O =\n  N\nUNIT 1 1\nFVAR 1\n"
    assert Source(text).with_disp(["DISP $C 0.1 0.2 0", "DISP $H 0 0 0"]).text == (
        "TITL t\nSFAC C H O =\n  N\nDISP $C 0.1 0.2 0\nDISP $H 0 0 0\nUNIT 1 1\nFVAR 1\n"
    )


def test_one_ls_cycle_sets_the_refinement_card_or_adds_it_after_unit():
    from formfactory.shelxl.instructions import one_ls_cycle
    from formfactory.structure.scan import instruction_cards

    assert one_ls_cycle(PROTEIN_INS) == PROTEIN_INS.replace("CGLS 20", "L.S. 1")
    with_acta = PROTEIN_INS.replace("CGLS 20\n", "L.S. 4\nACTA\n")
    assert one_ls_cycle(with_acta) == with_acta.replace("L.S. 4", "L.S. 1")
    added = one_ls_cycle(PROTEIN_INS.replace("CGLS 20\n", ""))
    assert [" ".join(c.tokens) for c in instruction_cards(added) if c.key in ("L.S.", "CGLS")] == [
        "L.S. 1"
    ]
    assert one_ls_cycle(added) == added


def test_hklf5_twinned_data_raises_with_abin():
    from formfactory.shelxl.abin import check_instructions

    instructions = PROTEIN_INS.replace("HKLF 4", "HKLF 5")
    message = (
        "this is HKLF 5 (twinned) data, which an ABIN term cannot refine; refine it with plain "
        "SHELXL (set the SHELXL path in ShelXle back to the real shelxl)"
    )
    with pytest.raises(InputError, match=f"^{re.escape(message)}$"):
        check_instructions(parse_shelx(instructions))


@pytest.mark.parametrize(
    ("card", "refused"),
    [
        ("HKLF 4", False),
        ("HKLF 4 1 1 0 0 0 1 0 0 0 1", False),
        ("HKLF 4 1 1.0 0 0 0 1.0 0 0 0 1 1 0", False),
        ("HKLF 4 1 0 1 0 1 0 0 0 0 -1", True),
        ("HKLF 4 1 -1 0 0 0 1 0 0 0 1", True),
    ],
)
def test_an_hklf_transformation_matrix_is_refused_with_abin(card, refused):
    from formfactory.shelxl.abin import check_instructions
    from formfactory.structure.shelx import parse_shelx

    structure = parse_shelx(PROTEIN_INS.replace("HKLF 4", card))
    if refused:
        with pytest.raises(InputError, match="transformation matrix"):
            check_instructions(structure)
    else:
        check_instructions(structure)


def test_a_model_without_a_checkpoint_file_is_refused_by_make_fab(tmp_path, tiny_model):
    from metatomic.torch import load_atomistic_model

    from formfactory.model.model import DensityModel
    from formfactory.shelxl.abin import make_fab

    shutil.copy(DATA / "m.ins", tmp_path / "g.ins")
    shutil.copy(DATA / "m08.hkl", tmp_path / "g.hkl")
    model = DensityModel(load_atomistic_model(str(tiny_model)), device="cpu")
    with pytest.raises(InputError, match="^the density model given has no checkpoint file"):
        make_fab(tmp_path / "g.ins", Settings.resolve(device="cpu"), model=model)
    assert not (tmp_path / "g.fab").exists()


def test_the_listing_parsers_read_a_real_shelxl_run():
    """``cycles.res`` and ``.fcf``: SHELXL-2025/1 on ``cycles.ins`` (``m.ins`` with ``LIST 4``,
    ``L.S. 4`` and one ``DFIX``) and ``m08.hkl``, written by ``tools/make_glycine_synthetic.py``
    (``shelxl s``). The expected values are those the listing of that run prints."""
    from formfactory.shelxl.convergence import r1_from_instructions
    from formfactory.shelxl.program import read_fcf_list

    assert r1_from_instructions((DATA / "cycles.res").read_text()) == 0.0367
    rows = read_fcf_list(DATA / "cycles.fcf")
    assert rows.shape == (616, 6)
    np.testing.assert_array_equal(rows[0], [2, 0, 0, 731.04, 717.04, 19.83])
    np.testing.assert_array_equal(rows[-1], [-2, 7, 6, 0.00, 0.29, 0.31])


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_run_shelxl_retries_with_the_parameter_count_when_arrays_are_too_small(
    tmp_path, monkeypatch
):
    import formfactory.shelxl.program as shelxl_run
    from formfactory.shelxl.program import run_shelxl

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text(
        "#!/bin/bash\n"
        'echo "$@" >> calls.txt\n'
        'for a in "$@"; do case $a in -b*) b=${a#-b};; esac; done\n'
        'if [ "${b:-0}" -lt 11100 ]; then\n'
        '  printf "\\n 11081 l.s. parameters for cycle    1\\n\\n"\n'
        '  printf " ** ARRAYS TOO SMALL - INCREASE -b **\\n"\n'
        "fi\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    run_shelxl(tmp_path / "s.ins", tmp_path / "s.log", threads=4, max_atoms=6000)
    calls = (tmp_path / "calls.txt").read_text().splitlines()
    assert calls[0].split()[:2] == ["-t4", "-b6000"]
    assert calls[1].split()[:2] == ["-t4", "-b12190"]
    assert "ARRAYS" not in (tmp_path / "s.log").read_text()


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
@pytest.mark.parametrize(
    "parameters, calls, message",
    [
        (11081, 2, "11081 least-squares parameters, again with -b12190"),
        (70000, 1, "70000 least-squares parameters, more than its largest -b (65000) holds"),
    ],
)
def test_run_shelxl_that_runs_out_of_arrays_after_the_retry_is_an_error(
    tmp_path, monkeypatch, parameters, calls, message
):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text(
        "#!/bin/bash\n"
        'echo "$@" >> calls.txt\n'
        f'printf "\\n {parameters} l.s. parameters for cycle    1\\n\\n"\n'
        'printf " ** ARRAYS TOO SMALL - INCREASE -b **\\n"\n'
    )
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    with pytest.raises(FormfactoryError) as raised:
        shelxl_run.run_shelxl(tmp_path / "s.ins", tmp_path / "s.log", max_atoms=6000)
    assert str(raised.value) == (
        f"SHELXL ran out of arrays (ARRAYS TOO SMALL) in {tmp_path} at " + message
    )
    assert len((tmp_path / "calls.txt").read_text().splitlines()) == calls


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_run_shelxl_limits_the_threads_for_a_given_b(tmp_path, monkeypatch):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text('#!/bin/bash\necho "$@" > calls.txt\n')
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    shelxl_run.run_shelxl(tmp_path / "s.ins", tmp_path / "s.log", max_atoms=20000)
    assert (tmp_path / "calls.txt").read_text().split()[:2] == [
        f"-t{shelxl_run.shelxl_threads(20000)}",
        "-b20000",
    ]


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_run_shelxl_removes_the_earlier_outputs_and_refuses_a_non_zero_exit(tmp_path, monkeypatch):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text('#!/bin/bash\necho "launcher failed" >&2\nexit 1\n')
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    (tmp_path / "s.ins").write_text("TITL s\nACTA\nHKLF 4\nEND\n")
    for suffix in ("res", "lst", "fcf", "cif"):
        (tmp_path / f"s.{suffix}").write_text("earlier run")
    with pytest.raises(
        FormfactoryError, match=f"^SHELXL exited with status 1 in {tmp_path}: launcher failed$"
    ):
        shelxl_run.run_shelxl(tmp_path / "s.ins", tmp_path / "s.log")
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fake_shelxl.sh", "s.ins", "s.log"]
    assert (tmp_path / "s.log").read_text() == "launcher failed\n"


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_run_shelxl_keeps_the_bytes_of_an_error_line_that_are_not_utf8(tmp_path, monkeypatch):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_bytes(
        b"#!/bin/bash\necho $'TITL at 25\\xb0C'\necho ' ** UNKNOWN INSTRUCTION **'\nexit 1\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    with pytest.raises(FormfactoryError, match=r"UNKNOWN INSTRUCTION \*\*$"):
        shelxl_run.run_shelxl(tmp_path / "s.ins", tmp_path / "s.log")
    assert (tmp_path / "s.log").read_bytes() == b"TITL at 25\xb0C\n ** UNKNOWN INSTRUCTION **\n"


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script and SIGTERM")
def test_a_terminated_parent_ends_its_shelxl_child(tmp_path, monkeypatch):
    import signal
    import threading

    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text("#!/bin/bash\necho $$ > pid\nexec sleep 30\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    pid, before = tmp_path / "pid", signal.getsignal(signal.SIGTERM)

    def terminate():
        while not (pid.exists() and pid.read_text().strip()):
            threading.Event().wait(0.05)
        os.kill(os.getpid(), signal.SIGTERM)

    threading.Thread(target=terminate, daemon=True).start()
    with pytest.raises(KeyboardInterrupt):
        shelxl_run.shelxl_child(tmp_path / "s.ins", [])
    with pytest.raises(ProcessLookupError):
        os.kill(int(pid.read_text()), 0)
    assert signal.getsignal(signal.SIGTERM) == before


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
@pytest.mark.parametrize("acta, left", [("", ["s.cif", "s.ins"]), ("acta\n", ["s.ins"])])
def test_shelxl_child_removes_a_cif_only_when_shelxl_writes_one(tmp_path, monkeypatch, acta, left):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text("#!/bin/bash\n")
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    (tmp_path / "s.ins").write_text(f"TITL s\n{acta}HKLF 4\nEND\n")
    for suffix in ("res", "lst", "fcf", "cif"):
        (tmp_path / f"s.{suffix}").write_text("earlier run")
    assert shelxl_run.shelxl_child(tmp_path / "s.ins", []) == 0
    assert sorted(p.name for p in tmp_path.iterdir()) == ["fake_shelxl.sh", *left]


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_run_shelxl_without_b_limits_the_threads_to_the_usable_cpus(tmp_path, monkeypatch):
    import formfactory.shelxl.program as shelxl_run

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text('#!/bin/bash\necho "$@" > calls.txt\n')
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    monkeypatch.setattr(shelxl_run, "_usable_cpus", lambda: 3)
    shelxl_run.run_shelxl(tmp_path / "s.ins", tmp_path / "s.log")
    assert (tmp_path / "calls.txt").read_text().split()[:2] == ["-t3", "s"]


def test_the_thread_count_keeps_b_times_the_root_of_t_within_shelxls_limit():
    from formfactory.shelxl.program import shelxl_threads

    assert shelxl_threads(6000, limit=64) == 64
    assert shelxl_threads(20000, limit=64) == 10
    assert shelxl_threads(200000, limit=64) == 1


def test_the_thread_count_needs_no_affinity_mask(monkeypatch):
    import os

    from formfactory.shelxl.program import shelxl_threads

    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 6)
    assert shelxl_threads(100) == 6


@pytest.mark.parametrize(
    "setting, message",
    [
        (
            None,
            "SHELXL not found; run formfactory configure --shelxl PATH, or put shelxl on the path",
        ),
        ("nope", "SHELXL nope does not exist; run formfactory configure --shelxl PATH"),
        ("text", "SHELXL text is not executable; run formfactory configure --shelxl PATH"),
    ],
)
def test_a_missing_shelxl_ends_the_command_with_one_line(
    tmp_path, monkeypatch, capsys, setting, message
):
    from formfactory._cli.dropin import main

    monkeypatch.chdir(tmp_path)
    (tmp_path / "text").write_text("not a program\n")
    monkeypatch.setenv("PATH", str(tmp_path / "empty"))
    monkeypatch.delenv("FORMFACTORY_SHELXL", raising=False)
    if setting:
        monkeypatch.setenv("FORMFACTORY_SHELXL", setting)
    with pytest.raises(SystemExit):
        main(["m"])
    assert capsys.readouterr().out == f"formfactory-shelxl: {message}\n"


@shelxl_gated
def test_shelxl_takes_the_term_of_a_merged_reflection_from_its_measured_mates(tmp_path, tiny_model):
    """Every reflection of the acentric fixture written as two symmetry mates that are not the
    index SHELXL merges them to (in the centric zones one of them is the Friedel opposite):
    SHELXL's ``LIST 4`` F_c^2 with the ``.fab`` of the measured indices is the engine's."""
    from helpers import iam_engine, read_fcf

    from formfactory.refine.engine.refinement.specs import SolventSpec
    from formfactory.shelxl.abin import make_fab
    from formfactory.shelxl.program import run_shelxl
    from formfactory.structure.reflections import Reflections
    from formfactory.structure.shelx import read_hkl, read_shelx
    from formfactory.tables.fab import read_fab

    acentric = DATA.parent / "acentric"
    merged = {
        tuple(h)
        for h in read_fcf(acentric / "acentric_list4.fcf", "_refln_observed_status")[0].tolist()
    }
    operations = list(read_shelx(acentric / "acentric.ins").operations)
    data = read_hkl(acentric / "acentric.hkl")
    lines = [
        f"{m[0]:4d}{m[1]:4d}{m[2]:4d}{fo2:8.2f}{sigma:8.2f}"
        for h, fo2, sigma in zip(data.hkl, data.fo2, data.sigma, strict=True)
        for m in sorted({tuple(np.rint(h @ rot).astype(int)) for rot, _ in operations} - merged)[:2]
    ]
    (tmp_path / "a.hkl").write_text("\n".join(lines) + "\n   0   0   0    0.00    0.00\n")
    (tmp_path / "a.ins").write_text(
        (acentric / "acentric.ins").read_text().replace("LIST 6", "LIST 4")
    )
    make_fab(tmp_path / "a.ins", Settings.resolve(model=str(tiny_model), device="cpu"))
    run_shelxl(tmp_path / "a.ins", tmp_path / "a.log")
    hkl, (fc2, fo2, sigma) = read_fcf(tmp_path / "a.fcf", "_refln_observed_status")
    measured = {tuple(h) for h in read_hkl(tmp_path / "a.hkl").hkl.tolist()}
    assert len(hkl) == 436 and not measured & {tuple(h) for h in hkl.tolist()}
    data = Reflections(hkl, fo2, sigma)
    term = iam_engine(
        tmp_path / "a.ins",
        data,
        precision="double",
        solvent=SolventSpec(fab=read_fab(tmp_path / "a.fab")),
    ).fc2()
    plain = iam_engine(tmp_path / "a.ins", data, precision="double", solvent=None).fc2()
    assert np.abs(fc2 - term).sum() / fc2.sum() < 1e-4
    assert np.abs(fc2 - plain).sum() / fc2.sum() > 1e-2  # the term matters here


@pytest.mark.skipif(os.name == "nt", reason="the fake SHELXL is a bash script")
def test_the_dispersion_run_carries_a_thread_count(tmp_path, monkeypatch):
    import formfactory.shelxl.program as shelxl_run
    from formfactory.shelxl.dispersion import shelxl_disp

    fake = tmp_path / "fake_shelxl.sh"
    fake.write_text(
        '#!/bin/bash\necho "$@" > ' + str(tmp_path / "calls.txt") + "\n"
        "printf \"  'O'  'O'  0.0106  0.0060\\n\" > d.cif\n"
    )
    fake.chmod(0o755)
    monkeypatch.setattr(shelxl_run, "shelxl_binary", lambda: str(fake))
    monkeypatch.delattr(os, "sched_getaffinity", raising=False)
    monkeypatch.setattr(os, "cpu_count", lambda: 128)
    text = "TITL t\nCELL 1 5 5 5 90 90 90\nL.S. 4\nFVAR 1\nHKLF 4\nEND\n"
    (tmp_path / "d.hkl").write_text("")
    shelxl_disp(text, tmp_path / "d.hkl")
    args = (tmp_path / "calls.txt").read_text().split()
    assert f"-t{shelxl_run.shelxl_threads(10000)}" in args


@pytest.mark.parametrize(
    ("error", "message"),
    [
        (subprocess.TimeoutExpired("shelxl", 5), "SHELXL ran for more than 5 s"),
        (PermissionError(13, "Permission denied"), "cannot be run: Permission denied"),
    ],
)
def test_a_shelxl_that_does_not_finish_or_start_is_one_message(
    tmp_path, monkeypatch, fake_shelxl, error, message
):
    import formfactory.shelxl.program as program

    def fail(*args, **kwargs):
        raise error

    monkeypatch.setenv("FORMFACTORY_SHELXL", fake_shelxl)
    monkeypatch.setenv("FORMFACTORY_SHELXL_TIMEOUT", "5")
    monkeypatch.setattr(program.subprocess, "Popen", fail)
    (tmp_path / "m.ins").write_text((DATA / "m.ins").read_text())
    with pytest.raises(FormfactoryError, match=message):
        program.run_shelxl(tmp_path / "m.ins", tmp_path / "m.log")
