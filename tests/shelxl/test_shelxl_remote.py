"""``shelxl_remote.py``: ShelXle on one machine runs ``formfactory fab`` on another.

The host is faked: a ``ssh`` on the path runs the remote command locally under a separate
``$HOME``, so a whole click (upload, run, download) goes through the real wrapper process.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import pytest
from _workspace import SHELXL_BIN, shelxl_gated
from helpers import DATA, load_tool, parse_lst

from formfactory.structure.source import included_files

shelxl_remote = load_tool("shelxl_remote")
Fail, Remote, config_path, includes, read_config = (
    shelxl_remote.Fail,
    shelxl_remote.Remote,
    shelxl_remote.config_path,
    shelxl_remote.includes,
    shelxl_remote.read_config,
)

SCRIPT = Path(shelxl_remote.__file__)

FAKE_SSH = textwrap.dedent("""\
    import os, sys
    args = sys.argv[1:]
    i = 0
    while args[i].startswith("-"):
        i += 2 if args[i] in ("-o", "-J", "-p", "-i", "-l", "-F") else 1
    mode = os.environ.get("FAKE_SSH_FAIL")
    if mode == "auth":
        sys.exit(print("host: Permission denied (publickey).", file=sys.stderr) or 255)
    if mode == "down":
        sys.exit(print("ssh: connect to host h port 22: Connection timed out", file=sys.stderr)
                 or 255)
    os.environ["HOME"] = os.environ["FAKE_REMOTE_HOME"]
    os.environ["FORMFACTORY_CONFIG"] = os.path.join(os.environ["FAKE_REMOTE_HOME"], "config.toml")
    os.execvp("sh", ["sh", "-c", " ".join(args[i + 1:])])
    """)


@pytest.fixture
def host(tmp_path, monkeypatch):
    """A fake ssh, a local structure directory ``work`` and a settings file naming the host."""
    if os.name == "nt":
        pytest.skip("the fake ssh is a script run through its #! line and sh")
    (tmp_path / "bin").mkdir()
    ssh = tmp_path / "bin" / "ssh"
    ssh.write_text(f"#!{sys.executable}\n{FAKE_SSH}")
    ssh.chmod(0o755)
    (tmp_path / "remote_home").mkdir()
    work = tmp_path / "work"
    work.mkdir()
    (work / "g.ins").write_text("TITL g\nCELL 0.71 5 6 7 90 90 90\nUNIT 4\nHKLF 4\nEND\n")
    (work / "g.hkl").write_text("   1   0   0  10.0   1.0\n")
    monkeypatch.setenv("PATH", f"{tmp_path / 'bin'}{os.pathsep}{os.environ['PATH']}")
    monkeypatch.setenv("FAKE_REMOTE_HOME", str(tmp_path / "remote_home"))
    monkeypatch.setenv("FORMFACTORY_CONFIG", str(tmp_path / "config.toml"))
    monkeypatch.delenv("FAKE_SSH_FAIL", raising=False)
    config_path().write_text('remote_host = "fake"\n')
    return tmp_path


def click(host, *args, name="g", cwd=None, **env):
    """One call of the wrapper, as ShelXle makes it."""
    return subprocess.run(
        [sys.executable, str(SCRIPT), name, *args],
        cwd=cwd or host / "work",
        env={**os.environ, **env},
        capture_output=True,
        text=True,
        timeout=120,
    )


def remote_dir(host):
    (found,) = (host / "remote_home" / ".cache" / "formfactory-remote").iterdir()
    return found


def test_configure_keeps_earlier_settings_and_tests_the_connection(fab_host, capsys):
    shelxl_remote.main(
        [
            "--configure",
            "--remote-dir",
            "/data/formfactory",
            "--ssh-options",
            "-o ServerAliveCountMax=3",
        ]
    )
    config = read_config()
    assert config["remote_host"] == "fake" and config["remote_dir"] == "/data/formfactory"
    assert config["remote_ssh_options"] == ["-o", "ServerAliveCountMax=3"]
    out = capsys.readouterr().out
    assert "connection ok" in out and "usage: fab NAME" in out
    assert out.splitlines()[-1].startswith("Set the SHELXL path in ShelXle to: ")


def test_remote_directory_is_stable_per_local_directory(tmp_path):
    remote = Remote("h")
    one, two = tmp_path / "a" / "ala", tmp_path / "b" / "ala"
    assert remote.path(one) == remote.path(one)
    assert remote.path(one) != remote.path(two)
    assert remote.path(one).startswith('"$HOME"')
    assert Remote("h", dir="/data/x/").path(one).startswith("/data/x/ala-")


def test_the_remote_takes_the_settings_and_defaults_what_they_omit():
    remote = Remote.from_config({"remote_host": "h", "remote_ssh_options": ["-J", "x"]})
    assert (remote.dir, remote.command, remote.ssh_options) == (
        "~/.cache/formfactory-remote",
        "formfactory fab",
        ["-J", "x"],
    )
    with pytest.raises(Fail, match="^no host; run shelxl_remote.py --configure --host HOST$"):
        Remote.from_config({})


def test_includes_follow_plus_lines_and_refuse_outside_files(tmp_path):
    (tmp_path / "a.ins").write_text("TITL\n+one.inc\n +ignored\n")
    (tmp_path / "one.inc").write_text("+two.inc extra\n")
    (tmp_path / "two.inc").write_text("REM\n")
    assert includes(tmp_path / "a.ins") == ["one.inc", "two.inc"]
    (tmp_path / "a.ins").write_text("+../up.inc\n")
    with pytest.raises(Fail):
        includes(tmp_path / "a.ins")


@pytest.mark.parametrize(
    "lines",
    [
        "+x",
        "++x.rests",
        "+x.rests",
        "++x",
        "+both",
        "+nest\n+x.rests",
        " +x\n+both extra words",
    ],
)
def test_includes_are_the_files_the_package_reads(tmp_path, lines):
    (tmp_path / "a.ins").write_text(f"TITL\n{lines}\nHKLF 4\nEND\n")
    (tmp_path / "x.rests").write_text("DFIX 1.5 C1 C2\n")
    (tmp_path / "both").write_text("REM\n")
    (tmp_path / "both.rests").write_text("REM\n")
    (tmp_path / "nest.rests").write_text("+both\n")
    assert includes(tmp_path / "a.ins") == included_files(tmp_path / "a.ins")


def test_a_missing_include_stops_the_call_before_any_transfer(fab_host):
    (fab_host / "work" / "g.ins").write_text("TITL g\n+restraints\nHKLF 4\nEND\n")
    result = click(fab_host)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"shelxl_remote.py: g.ins includes restraints, which is not in "
        f"{(fab_host / 'work').resolve()}; copy it there"
    ]
    assert not (fab_host / "remote_home" / ".cache").exists()


@pytest.mark.parametrize(
    "mode, advice",
    [
        (
            "auth",
            "ssh to fake needs a password; set up a key (ssh-keygen, then ssh-copy-id fake) so "
            "that 'ssh -o BatchMode=yes fake true' works",
        ),
        (
            "down",
            "cannot reach fake over ssh (ssh: connect to host h port 22: Connection timed out); "
            "check 'ssh fake true' in a terminal",
        ),
    ],
)
def test_ssh_failures_are_one_line_with_advice(fab_host, mode, advice):
    result = click(fab_host, FAKE_SSH_FAIL=mode)
    assert result.returncode == 1
    assert result.stdout.splitlines() == [f"shelxl_remote.py: {advice}"]
    assert result.stderr == ""


def test_other_errors_are_one_line_too(fab_host):
    def one_line(result, text):
        assert result.returncode == 1
        assert result.stdout.splitlines()[-1] == f"shelxl_remote.py: {text}"
        assert "Traceback" not in result.stderr

    one_line(
        click(fab_host, PATH=str(fab_host / "empty")),
        "no ssh client found; install OpenSSH (Windows 10: Settings > Apps > Optional "
        "features > OpenSSH Client)",
    )
    config_path().write_text(
        config_path()
        .read_text()
        .replace(f"{sys.executable} {fab_host / 'fab_stub.py'}", "/nonexistent/formfactory-shelxl")
    )
    one_line(
        click(fab_host),
        "/nonexistent/formfactory-shelxl not found on fake; give the full path "
        "(shelxl_remote.py --configure --remote-command PATH)",
    )
    (fab_host / "work" / "g.hkl").unlink()
    one_line(click(fab_host), f"g.hkl not found in {(fab_host / 'work').resolve()}")
    config_path().write_text("")
    one_line(click(fab_host), "no host; run shelxl_remote.py --configure --host HOST")


FAB_STUB = textwrap.dedent("""\
    import os, sys
    if sys.argv[1] == "--help":
        sys.exit(print("usage: fab NAME") or 0)
    name = sys.argv[1]
    print("fab stub", sys.argv[2:], flush=True)
    text = open(name + ".ins").read()
    open(name + ".ins", "w").write(text.replace("UNIT 4\\n", "UNIT 4\\nABIN\\n"))
    previous = open(name + ".fab").read() if os.path.exists(name + ".fab") else ""
    record = name + ".fab.json"
    open("previous.fab.json", "w").write(open(record).read() if os.path.exists(record) else "")
    open(name + ".fab", "w").write("1 0 0 0.5 0.0\\n")
    open(name + ".fab.json", "w").write("{}\\n")
    open(name + ".res", "w").write("written on the host\\n")
    open("previous.fab", "w").write(previous)
    if os.environ.get("FAB_STUB_EDIT"):
        open(os.environ["FAB_STUB_EDIT"], "a").write("REM edited\\n")
    if os.environ.get("FAB_STUB_FAIL"):
        sys.exit(print("fab stub failed", flush=True) or 3)
    """)

LOCAL_SHELXL = textwrap.dedent("""\
    import sys
    name, args = sys.argv[1], sys.argv[2:]
    abin = "ABIN" in open(name + ".ins").read().split()
    fab = open(name + ".fab").read().strip()
    open(name + ".res", "w").write(f"local {args} abin={abin} fab={fab}\\n")
    print("local shelxl", args)
    """)


@pytest.fixture
def fab_host(host, monkeypatch):
    """``host`` with a stub ``formfactory fab`` on the host and a stub SHELXL here."""
    (host / "fab_stub.py").write_text(FAB_STUB)
    shelxl = host / "bin" / "local_shelxl"
    shelxl.write_text(f"#!{sys.executable}\n{LOCAL_SHELXL}")
    shelxl.chmod(0o755)
    monkeypatch.delenv("FORMFACTORY_SHELXL", raising=False)
    shelxl_remote.main(
        [
            "--configure",
            "--remote-command",
            f"{sys.executable} {host / 'fab_stub.py'}",
            "--shelxl",
            str(shelxl),
        ]
    )
    return host


def test_fab_mode_brings_back_the_fab_and_runs_shelxl_here(fab_host):
    result = click(fab_host, "-b900")
    assert result.returncode == 0, result.stdout + result.stderr
    assert "fab stub []" in result.stdout and "got 3 files" in result.stdout
    assert "local shelxl ['-b900']" in result.stdout
    work = fab_host / "work"
    assert (work / "g.res").read_text() == "local ['-b900'] abin=True fab=1 0 0 0.5 0.0\n"
    assert (work / "g.fab.json").exists() and "ABIN" in (work / "g.ins").read_text().split()
    assert {p.name for p in work.iterdir()} == {"g.ins", "g.hkl", "g.fab", "g.fab.json", "g.res"}


def test_fab_mode_sends_a_local_mask_and_stops_without_shelxl(fab_host):
    (fab_host / "work" / "g.fab").write_text("2 0 0 1.0 0.0\n")
    result = click(fab_host)
    assert "sent g.ins, g.hkl, g.fab" in result.stdout
    assert (remote_dir(fab_host) / "previous.fab").read_text() == "2 0 0 1.0 0.0\n"
    assert "sent g.ins to" in click(fab_host).stdout
    result = click(fab_host, FORMFACTORY_SHELXL=str(fab_host / "absent"))
    assert result.returncode == 1
    assert result.stdout.splitlines() == [
        f"shelxl_remote.py: SHELXL {fab_host / 'absent'} not found here; run "
        "shelxl_remote.py --configure --shelxl PATH"
    ]


def test_fab_mode_mirrors_the_settings_and_the_mask(fab_host):
    work = fab_host / "work"
    (work / "g.formfactory.yaml").write_text("radiation: electron\n")
    (work / "g.mask.fab").write_text("2 0 0 1.0 0.0\n")
    assert "sent g.ins, g.hkl, g.mask.fab, g.formfactory.yaml" in click(fab_host).stdout
    there = remote_dir(fab_host)
    assert (there / "g.formfactory.yaml").read_text() == "radiation: electron\n"
    assert (there / "g.mask.fab").is_file()
    (work / "g.formfactory.yaml").unlink()
    (work / "g.mask.fab").unlink()
    click(fab_host)
    assert not (there / "g.formfactory.yaml").exists() and not (there / "g.mask.fab").exists()


def test_fab_mode_mirrors_the_record_of_the_correction(fab_host):
    work = fab_host / "work"
    click(fab_host)
    there = remote_dir(fab_host)
    (work / "g.fab.json").write_text('{"here": 1}\n')
    shutil.rmtree(there)
    assert "sent g.ins, g.hkl, g.fab, g.fab.json" in click(fab_host).stdout
    assert (there / "previous.fab.json").read_text() == '{"here": 1}\n'
    (work / "g.fab").unlink()
    (work / "g.fab.json").unlink()
    click(fab_host)
    assert (there / "previous.fab.json").read_text() == ""


def test_fab_mode_mirrors_a_settings_extension_change(fab_host):
    work = fab_host / "work"
    (work / "g.formfactory.yml").write_text("radiation: electron\n")
    click(fab_host)
    there = remote_dir(fab_host)
    assert (there / "g.formfactory.yml").read_text() == "radiation: electron\n"

    (work / "g.formfactory.yml").rename(work / "g.formfactory.yaml")
    click(fab_host)
    assert not (there / "g.formfactory.yml").exists()
    assert (there / "g.formfactory.yaml").read_text() == "radiation: electron\n"


def test_a_failed_remote_command_installs_nothing_and_keeps_its_output_apart(fab_host):
    work = fab_host / "work"
    before = {p.name: p.read_bytes() for p in work.iterdir()}
    result = click(fab_host, FAB_STUB_FAIL="1")
    assert result.returncode == 3, result.stdout + result.stderr
    assert result.stdout.splitlines()[-1] == (
        "shelxl_remote.py: the command on fake exited with status 3; its output and files are "
        "in g.remote-failed"
    )
    assert {p.name: p.read_bytes() for p in work.iterdir() if p.is_file()} == before
    kept = work / "g.remote-failed"
    assert sorted(p.name for p in kept.iterdir()) == ["g.fab", "g.fab.json", "g.ins", "output.log"]
    assert (kept / "output.log").read_text() == "fab stub []\nfab stub failed\n"
    assert "ABIN" in (kept / "g.ins").read_text().split()


def test_an_input_changed_here_during_the_remote_run_is_not_overwritten(fab_host):
    work = fab_host / "work"
    result = click(fab_host, FAB_STUB_EDIT=str(work / "g.hkl"))
    assert result.returncode == 1
    assert result.stdout.splitlines()[-1] == (
        "shelxl_remote.py: g.hkl changed here during the run on fake; nothing was installed, "
        "run again"
    )
    assert "ABIN" not in (work / "g.ins").read_text().split()
    assert {p.name for p in work.iterdir()} == {"g.ins", "g.hkl"}


@shelxl_gated
def test_fab_mode_through_the_wrapper_gives_the_local_result(host, tiny_model):
    """The drop-in here and fab mode (``formfactory fab`` there, SHELXL here) end at one .lst."""
    text = (DATA / "m.ins").read_text().replace("L.S. 0", "L.S. 3")
    env = {
        **os.environ,
        "FORMFACTORY_MODEL": str(tiny_model),
        "FORMFACTORY_SHELXL": SHELXL_BIN,
        "FORMFACTORY_CONFIG": str(host / "none.toml"),
        "CUDA_VISIBLE_DEVICES": "",
    }
    for sub in ("direct", "work"):
        (host / sub).mkdir(exist_ok=True)
        (host / sub / "g.ins").write_text(text)
        shutil.copy(DATA / "m08.hkl", host / sub / "g.hkl")
    subprocess.run(
        [sys.executable, "-m", "formfactory._cli.dropin", "g"],
        cwd=host / "direct",
        env=env,
        check=True,
        capture_output=True,
    )
    config_path().write_text(
        f'remote_host = "fake"\nremote_command = "{sys.executable} -m formfactory._cli.cli fab"\n'
    )
    result = click(
        host,
        FORMFACTORY_MODEL=str(tiny_model),
        FORMFACTORY_SHELXL=SHELXL_BIN,
        CUDA_VISIBLE_DEVICES="",
    )
    assert result.returncode == 0, result.stdout
    assert "formfactory fab: aspherical term" in result.stdout
    local, remote = (parse_lst(host / d / "g.lst") for d in ("direct", "work"))
    assert remote["R1"] == local["R1"] and remote["wR2"] == local["wR2"]
    assert (host / "work" / "g.fab").read_bytes() == (host / "direct" / "g.fab").read_bytes()
