#!/usr/bin/env python3
"""``shelxl_remote.py``: ShelXle and SHELXL on one machine, the aspherical term on another.

This file is stand-alone (Python 3.9 or later, standard library, and the OpenSSH client): copy it
to a laptop without installing formfactory, torch or a model. Set it as the SHELXL executable of
ShelXle (or of any program that runs ``<shelxl> <name> [options]`` in the directory of
``<name>.ins``). Each call

1. uploads ``<name>.ins``, the ``+file`` includes of the instructions and, if the copy on the host
   differs, ``<name>.hkl``, ``<name>.fab`` with its record ``<name>.fab.json``,
   ``<name>.mask.fab`` and ``<name>.formfactory.yaml`` (or ``.yml``) to
   ``<remote_dir>/<directory name>-<hash of its path>/`` on the host. It removes remote
   corrections, their records, masks and structure settings absent locally, and any stale
   file that would shadow a local ``.rests`` include. A missing include stops the call before
   anything is sent.
2. runs ``<remote_command> <name>`` there (``formfactory fab``: the ``.fab`` and the ``ABIN``
   card) and shows its output as it appears;
3. if the command succeeded and the inputs here are as they were sent, downloads ``<name>.fab``,
   ``<name>.ins`` and ``<name>.fab.json``, each through a temporary name so that a reader never
   sees a half file; if it failed, puts its output and any returned files in a new
   ``<name>.remote-failed/`` directory (with a suffix if that name is taken) and exits with
   the command's status;
4. runs the local SHELXL with the same arguments, which takes over this process (as
   ``formfactory-shelxl`` does), so ShelXle's Stop and Finish buttons act on it directly.

The host needs no SHELXL.

Settings are in formfactory's settings file, ``formfactory/config.toml`` in the user configuration
directory (``FORMFACTORY_CONFIG`` names another file), written by ``shelxl_remote.py --configure``:

* ``remote_host``: The ssh destination (a ``user@host`` or an alias of ``~/.ssh/config``).
* ``remote_dir``: The directory on the host that holds one subdirectory per local directory
  (default ``~/.cache/formfactory-remote``).
* ``remote_command``: The command run there (default ``formfactory fab``; ``ssh`` starts it
  without the login environment, so a full path is safer).
* ``remote_ssh_options``: Extra arguments of ``ssh``, a list.
* ``shelxl``: The local SHELXL (default ``$FORMFACTORY_SHELXL``, else ``shelxl`` on the path).

Every failure prints one ``shelxl_remote.py: ...`` line on standard output and exits with
status 1; ``FORMFACTORY_DEBUG=1`` shows the traceback instead.
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import logging
import os
import re
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType

tomllib: ModuleType | None
try:
    import tomllib
except ImportError:  # Python < 3.11
    tomllib = None

DEFAULTS = {"remote_dir": "~/.cache/formfactory-remote", "remote_command": "formfactory fab"}
SSH_DEFAULTS = ["-o", "BatchMode=yes", "-o", "ConnectTimeout=15", "-o", "ServerAliveInterval=30"]
NOT_FOUND, NO_DIR = 96, 97  # exit statuses of the remote script itself

PROG = Path(__file__).name
log = logging.getLogger(PROG)


def config_path() -> Path:
    """The settings file: ``$FORMFACTORY_CONFIG``, else ``formfactory/config.toml`` there.

    Returns:
        The path (the file need not exist).
    """
    if os.environ.get("FORMFACTORY_CONFIG"):
        return Path(os.environ["FORMFACTORY_CONFIG"])
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "formfactory" / "config.toml"


def read_config() -> dict:
    """The settings in the file (an empty dictionary if there is none).

    The file holds one ``key = json value`` per line, which Python before 3.11 (no ``tomllib``)
    reads here too.

    Returns:
        ``{key: value}``.
    """
    path = config_path()
    if not path.is_file():
        return {}
    text = path.read_text()
    if tomllib is not None:
        return tomllib.loads(text)
    found = {}
    for line in text.splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            found[key.strip()] = json.loads(value)
    return found


def write_config(given: dict) -> dict:
    """Merge ``given`` into the settings file and print where it is and what it holds.

    Args:
        given: The settings to set.

    Returns:
        All settings now in the file.
    """
    path = config_path()
    config = {**read_config(), **given}
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(f"{k} = {json.dumps(v)}\n" for k, v in config.items()))
    print(f"settings in {path}: " + ", ".join(f"{k} = {v}" for k, v in config.items()))
    return config


class Fail(Exception):
    """A step failed; the message says what went wrong and what to do about it."""


@dataclass
class Remote:
    """The host that runs ``formfactory fab``, and the ways to reach it.

    Attributes:
        host: The ssh destination.
        dir: The directory on the host that holds one subdirectory per local directory.
        command: The command run there, followed by the file name stem.
        ssh_options: Extra arguments of ``ssh``.
    """

    host: str
    dir: str = DEFAULTS["remote_dir"]
    command: str = DEFAULTS["remote_command"]
    ssh_options: list[str] = field(default_factory=list)

    @classmethod
    def from_config(cls, config: dict) -> Remote:
        """The host the settings name.

        Args:
            config: The settings.

        Returns:
            The remote.

        Raises:
            Fail: The settings name no host.
        """
        if "remote_host" not in config:
            raise Fail(f"no host; run {PROG} --configure --host HOST")
        return cls(
            config["remote_host"],
            config.get("remote_dir", DEFAULTS["remote_dir"]),
            config.get("remote_command") or DEFAULTS["remote_command"],
            config.get("remote_ssh_options", []),
        )

    def ssh(self) -> list[str]:
        """The ``ssh`` argument list up to the host; a remote command string is appended to it.

        Returns:
            The argument list.

        Raises:
            Fail: No ``ssh`` client is installed.
        """
        ssh = shutil.which("ssh")
        if ssh is None:
            raise Fail(
                "no ssh client found; install OpenSSH (Windows 10: Settings > Apps > "
                "Optional features > OpenSSH Client)"
            )
        return [ssh, *SSH_DEFAULTS, *self.ssh_options, self.host]

    def problem(self, stderr: str) -> str:
        """A one-line message on what a failed ``ssh`` (status 255) means and what to do about it.

        Args:
            stderr: What ``ssh`` printed.

        Returns:
            The message.
        """
        if "Permission denied" in stderr:
            return (
                f"ssh to {self.host} needs a password; set up a key (ssh-keygen, then "
                f"ssh-copy-id {self.host}) so that 'ssh -o BatchMode=yes {self.host} true' "
                "works"
            )
        if "Host key verification failed" in stderr or "REMOTE HOST IDENTIFICATION" in stderr:
            return (
                f"ssh does not know the host key of {self.host}; run 'ssh {self.host}' once "
                "and accept it"
            )
        last = stderr.strip().splitlines()[-1] if stderr.strip() else "no message"
        return (
            f"cannot reach {self.host} over ssh ({last}); check 'ssh {self.host} true' in a "
            "terminal"
        )

    def run_ssh(self, script: str, data: bytes | None = None) -> subprocess.CompletedProcess:
        """Run ``script`` on the host with ``data`` on its standard input; ``stdout`` is bytes.

        Args:
            script: POSIX shell code.
            data: Standard input of the script.

        Returns:
            The finished process.

        Raises:
            Fail: ``ssh`` itself fails.
        """
        done = subprocess.run(
            [*self.ssh(), _sh(script)], input=data or b"", capture_output=True, check=False
        )
        if done.returncode == 255:
            raise Fail(self.problem(done.stderr.decode(errors="replace")))
        return done

    def path(self, local_dir: Path) -> str:
        """The host's directory of the absolute ``local_dir``: ``<dir>/<name>-<hash>``.

        Shell code, quoted for ``sh``; ``$HOME`` is expanded there.

        Args:
            local_dir: The absolute local directory.

        Returns:
            The remote directory.
        """
        stem = re.sub(r"[^\w.-]", "_", local_dir.name)[:20]
        leaf = f"{stem}-{hashlib.sha256(str(local_dir).encode()).hexdigest()[:10]}"
        base = self.dir.rstrip("/")
        if base == "~" or base.startswith("~/"):
            return '"$HOME"' + shlex.quote(f"{base[1:]}/{leaf}")
        return shlex.quote(f"{base}/{leaf}")

    def upload(self, directory: Path, name: str) -> tuple[list[str], dict[str, str | None], float]:
        """Make the remote directory and send the inputs that it does not have yet.

        Args:
            directory: The local directory.
            name: File name stem.

        Returns:
            The names sent, the ``digests`` of the inputs and the time taken in seconds.

        Raises:
            Fail: An input or an include is missing, or the remote directory cannot be made.
        """
        start = time.perf_counter()
        ins = directory / f"{name}.ins"
        if not ins.is_file():
            raise Fail(f"{ins.name} not found in {directory}")
        if not (directory / f"{name}.hkl").is_file():
            raise Fail(f"{name}.hkl not found in {directory}")
        remote = self.path(directory)
        optional = [
            f"{name}.fab",
            f"{name}.fab.json",
            f"{name}.mask.fab",
            f"{name}.formfactory.yaml",
            f"{name}.formfactory.yml",
        ]
        resolved = include_resolution(ins)
        shadowing = [spelling for spelling, file in resolved.items() if spelling != file]
        local = digests(
            directory, [f"{name}.ins", f"{name}.hkl", *resolved.values(), *optional, *shadowing]
        )
        big = [f for f, digest in local.items() if digest and f != f"{name}.ins"]
        absent = " ".join(shlex.quote(f) for f in optional if local[f] is None)
        absent_preferred = " ".join(shlex.quote(f) for f in shadowing if local[f] is None)
        hashes = "; ".join(
            f"(sha256sum -- {shlex.quote(f)} 2>/dev/null || "
            f"shasum -a 256 -- {shlex.quote(f)} 2>/dev/null)"
            for f in big
        )
        done = self.run_ssh(
            f"mkdir -p {remote} && cd {remote} && rm -f -- {absent} || exit; "
            f'for file in {absent_preferred}; do [ ! -f "$file" ] || rm -f -- "$file" || exit; '
            f"done; {{ {hashes}; true; }}"
        )
        if done.returncode:
            raise Fail(
                f"cannot create {self.dir} on {self.host}: "
                f"{done.stderr.decode(errors='replace').strip()}"
            )
        there = {}
        for line in done.stdout.decode(errors="replace").splitlines():
            digest, _, file = line.partition(" ")
            there[file.strip().lstrip("*")] = digest
        send = [f"{name}.ins"] + [f for f in big if there.get(f) != local[f]]
        proc = subprocess.Popen(
            [*self.ssh(), _sh(f"cd {remote} && tar xf -")],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        assert proc.stdin is not None and proc.stderr is not None  # both are pipes
        with tarfile.open(fileobj=proc.stdin, mode="w|", dereference=True) as tar:
            for file in send:
                info = tar.gettarinfo(str(directory / file), arcname=file)
                info.uid = info.gid = 0
                info.uname = info.gname = ""
                with open(directory / file, "rb") as handle:
                    tar.addfile(info, handle)
        proc.stdin.close()
        stderr = proc.stderr.read().decode(errors="replace")
        if proc.wait():
            raise Fail(
                self.problem(stderr)
                if proc.returncode == 255
                else f"upload to {self.host} failed: {stderr.strip()}"
            )
        return send, local, time.perf_counter() - start

    def run(self, directory: Path, name: str) -> tuple[int, bytes]:
        """Run the command on the host, showing its output as it comes.

        Args:
            directory: The local directory.
            name: File name stem.

        Returns:
            The exit status of the remote command and its output.

        Raises:
            Fail: ``ssh`` fails, the command is not found or the remote directory is gone.
        """
        remote = self.path(directory)
        words = shlex.split(self.command)
        script = f"""cd {remote} || exit {NO_DIR}
command -v {shlex.quote(words[0])} >/dev/null 2>&1 || exit {NOT_FOUND}
exec {self.command} {shlex.quote(name)} </dev/null 2>&1"""
        proc = subprocess.Popen(
            [*self.ssh(), _sh(script)],
            stdin=subprocess.DEVNULL,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
        )
        assert proc.stdout is not None  # a pipe
        output = b""
        out = sys.stdout.buffer
        while chunk := os.read(proc.stdout.fileno(), 65536):
            out.write(chunk)
            out.flush()
            output += chunk
        status = proc.wait()
        if status == 255:
            raise Fail(self.problem(output[-2000:].decode(errors="replace")))
        if status == NOT_FOUND:
            raise Fail(
                f"{self.command} not found on {self.host}; give the full path "
                f"({PROG} --configure --remote-command PATH)"
            )
        if status == NO_DIR:
            raise Fail(f"the directory on {self.host} disappeared during the run")
        return status, output

    def download(self, directory: Path, name: str, target: Path) -> tuple[list[str], float]:
        """Fetch ``<name>.fab``, ``<name>.ins`` and ``<name>.fab.json``, each in place once whole.

        Args:
            directory: The local directory.
            name: File name stem.
            target: The directory the files go to.

        Returns:
            The names fetched and the time taken in seconds.

        Raises:
            Fail: The download fails.
        """
        start = time.perf_counter()
        stem = re.sub(r"([*?\[\\])", r"\\\1", name)
        select = (
            "\\( "
            + " -o ".join(
                f"-name {shlex.quote(f'{stem}.{ext}')}" for ext in ("fab", "ins", "fab.json")
            )
            + " \\)"
        )
        done = self.run_ssh(
            f"cd {self.path(directory)} && find . -maxdepth 1 -type f {select} "
            "-print0 | tar --null -T - -cf -"
        )
        if done.returncode:
            raise Fail(
                f"download from {self.host} failed: {done.stderr.decode(errors='replace').strip()}"
            )
        staged: dict[str, Path] = {}
        try:
            with tarfile.open(fileobj=io.BytesIO(done.stdout)) as tar:
                for member in tar:
                    file = os.path.basename(member.name)
                    if not member.isfile() or not file.startswith(f"{name}."):
                        continue
                    tmp = target / f".{file}.formfactory-tmp"
                    source = tar.extractfile(member)
                    assert source is not None  # a regular file
                    with open(tmp, "wb") as handle:
                        shutil.copyfileobj(source, handle)
                    staged[file] = tmp
            for file, tmp in staged.items():
                os.replace(tmp, target / file)
        finally:
            for tmp in staged.values():
                tmp.unlink(missing_ok=True)
        return sorted(staged), time.perf_counter() - start


def _sh(script: str) -> str:
    """``script`` (POSIX shell code) as one remote command that any login shell passes to ``sh``."""
    return "sh -c " + shlex.quote(script)


def includes(ins: Path) -> list[str]:
    """Names of the files selected by :func:`include_resolution`, without repeats.

    Args:
        ins: The instruction file.

    Returns:
        The names relative to the instruction file's directory.
    """
    return list(dict.fromkeys(include_resolution(ins).values()))


def include_resolution(ins: Path) -> dict[str, str]:
    """The spellings in the include lines of ``ins`` and the files they select.

    As SHELXL and formfactory read them: an include line starts with ``+name`` or ``++name`` in
    the first column, an include file may include further files with ``+name`` only, and
    ``name`` is looked up next to ``ins``, then ``name.rests``. Includes reached through each
    other count.

    Args:
        ins: The instruction file.

    Returns:
        The spelling of each include mapped to its file name, in traversal order.

    Raises:
        Fail: An include lies outside the directory of ``ins``, is not found there, includes
            itself, or uses ``++name`` in an include file.
    """
    found: dict[str, str] = {}

    def follow(path: Path, within: tuple[str, ...]) -> None:
        for line in path.read_text(errors="replace").splitlines():
            double = line.startswith("++")
            tokens = line[2 if double else 1 :].split() if line.startswith("+") else []
            if not tokens:
                continue
            name = tokens[0]
            if os.path.isabs(name) or ".." in Path(name).parts:
                raise Fail(
                    f"{ins.name} includes {name}, outside its directory; "
                    "copy the file next to the .ins"
                )
            if double and within:
                raise Fail(
                    f"{within[-1]} includes ++{name}, which SHELXL refuses in an include file"
                )
            file = next((f for f in (name, f"{name}.rests") if (ins.parent / f).is_file()), None)
            if file is None:
                raise Fail(
                    f"{ins.name} includes {name}, which is not in {ins.parent}; copy it there"
                )
            if file in within:
                raise Fail(f"{file} includes itself")
            found[name] = file
            follow(ins.parent / file, (*within, file))

    follow(ins, ())
    return found


def digests(directory: Path, names: list[str]) -> dict[str, str | None]:
    """The ``sha256`` of each named file in ``directory``.

    Args:
        directory: The directory.
        names: File names.

    Returns:
        ``{name: hex digest}``, ``None`` for a file that is absent.
    """
    return {n: sha256(directory / n) if (directory / n).is_file() else None for n in names}


def sha256(path: Path) -> str:
    """Hex SHA-256 of a file.

    Args:
        path: The file.

    Returns:
        The hex digest.
    """
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def local_shelxl(config: dict) -> str:
    """The local SHELXL: ``$FORMFACTORY_SHELXL``, else the ``shelxl`` setting, else ``shelxl``.

    Args:
        config: The settings.

    Returns:
        The executable's path.

    Raises:
        Fail: It is not found, or is this wrapper itself.
    """
    setting = os.environ.get("FORMFACTORY_SHELXL") or config.get("shelxl")
    binary = shutil.which(setting or "shelxl")
    if binary is None:
        raise Fail(
            f"SHELXL {setting or 'shelxl'} not found here; run {PROG} --configure --shelxl PATH"
        )
    if Path(binary).resolve() == Path(sys.argv[0]).resolve():
        raise Fail(
            "the SHELXL setting points at this wrapper itself; set it to the real SHELXL "
            f"({PROG} --configure --shelxl PATH)"
        )
    return binary


def run_shelxl(binary: str, argv: list[str]) -> None:
    """Run SHELXL with ``argv``, replacing this process where the platform allows.

    Replacing keeps the process id that ShelXle's Stop button signals.

    Args:
        binary: The SHELXL executable.
        argv: SHELXL's own arguments.
    """
    if os.name == "nt":
        sys.exit(subprocess.run([binary, *argv], check=False).returncode)
    os.execv(binary, [binary, *argv])


def configure(argv: list[str]) -> None:
    """Update the settings file from the ``--configure`` options, test the connection.

    Args:
        argv: The arguments after ``--configure``.

    Raises:
        Fail: A setting is invalid or the host cannot run the command.
    """
    parser = argparse.ArgumentParser(prog=f"{PROG} --configure")
    parser.add_argument("--host", dest="remote_host")
    parser.add_argument("--remote-dir")
    parser.add_argument("--remote-command")
    parser.add_argument(
        "--ssh-options",
        dest="remote_ssh_options",
        help="extra ssh arguments, one string, e.g. '-J jump'",
    )
    parser.add_argument("--shelxl", help="the local SHELXL")
    given = {k: v for k, v in vars(parser.parse_args(argv)).items() if v}
    if "remote_ssh_options" in given:
        given["remote_ssh_options"] = shlex.split(given["remote_ssh_options"])
    if "shelxl" in given:
        found = shutil.which(given["shelxl"])
        if found is None:
            raise Fail(f"--shelxl {given['shelxl']}: no such file")
        given["shelxl"] = str(Path(found).resolve())
    Remote.from_config({**read_config(), **given})
    config = write_config(given)
    remote = Remote.from_config(config)
    if remote.run_ssh("true").returncode:
        raise Fail(f"{remote.host} runs no commands over ssh")
    helped = remote.run_ssh(
        f"command -v {shlex.quote(shlex.split(remote.command)[0])} "
        f">/dev/null && {remote.command} --help"
    )
    if helped.returncode:
        raise Fail(
            f"'{remote.command} --help' failed on {remote.host}; set --remote-command to "
            "the full path there"
        )
    print(
        f"connection ok; {remote.command}: "
        + helped.stdout.decode(errors="replace").splitlines()[0]
    )
    print(f"local SHELXL: {local_shelxl(config)}")
    script = os.path.abspath(sys.argv[0])
    if os.name == "nt":  # ShelXle starts one executable, no arguments: a batch file is the launcher
        script = str(config_path().with_name(Path(PROG).with_suffix(".bat").name))
        Path(script).write_text(
            f'@echo off\r\n"{sys.executable}" "{os.path.abspath(__file__)}" %*\r\n'
        )
    print(f"Set the SHELXL path in ShelXle to: {script}")


@contextmanager
def _reporting() -> Iterator[None]:
    """Print the log lines of this wrapper on standard output, after its name."""
    handler = logging.StreamHandler(sys.stdout)
    handler.setFormatter(logging.Formatter(f"{PROG}: %(message)s"))
    log.addHandler(handler)
    log.setLevel(logging.INFO)
    try:
        yield
    finally:
        log.removeHandler(handler)


def main(argv: list[str] | None = None) -> None:
    """Upload, run on the host, download, then run the local SHELXL.

    Args:
        argv: SHELXL's own arguments, the first the file name stem (default ``sys.argv[1:]``).

    Raises:
        SystemExit: A step fails, or the remote command exits non-zero.
        Exception: Any other error, with ``FORMFACTORY_DEBUG`` set.
    """
    argv = sys.argv[1:] if argv is None else argv
    if not argv or argv[0] in ("-h", "--help"):
        print(
            f"usage: {PROG} NAME [SHELXL options]\n"
            f"       {PROG} --configure --host HOST [--remote-dir DIR] "
            "[--remote-command CMD] [--ssh-options OPTS] [--shelxl PATH]"
        )
        return
    with _reporting():
        try:
            if argv[0] == "--configure":
                configure(argv[1:])
                return
            config = read_config()
            remote = Remote.from_config(config)
            binary = local_shelxl(config)
            directory = Path.cwd().resolve()
            name = argv[0]
            sent, local, up = remote.upload(directory, name)
            log.info(f"sent {', '.join(sent)} to {remote.host} in {up:.1f} s")
            status, output = remote.run(directory, name)
            if status:
                kept = directory / f"{name}.remote-failed"
                try:
                    kept.mkdir()
                except FileExistsError:
                    kept = Path(tempfile.mkdtemp(prefix=f"{kept.name}-", dir=directory))
                (kept / "output.log").write_bytes(output)
                message = f"the command on {remote.host} exited with status {status}"
                try:
                    remote.download(directory, name, kept)
                except Fail as exc:
                    log.error(f"{message}; its output is in {kept.name}. {exc}")
                else:
                    log.info(f"{message}; its output and files are in {kept.name}")
                sys.exit(status)
            now = digests(directory, list(local))
            if changed := [f for f in local if now[f] != local[f]]:
                raise Fail(
                    f"{', '.join(changed)} changed here during the run on {remote.host}; "
                    "nothing was installed, run again"
                )
            got, down = remote.download(directory, name, directory)
            log.info(f"got {len(got)} files back in {down:.1f} s")
        except SystemExit:
            raise
        except Fail as exc:
            log.error(str(exc))
            raise SystemExit(1) from None
        except Exception as exc:
            if os.environ.get("FORMFACTORY_DEBUG"):
                raise
            reason = str(exc).splitlines()[0] if str(exc) else ""
            log.error(f"{type(exc).__name__}: {reason} (FORMFACTORY_DEBUG=1 for the traceback)")
            raise SystemExit(1) from None
    run_shelxl(binary, argv)


if __name__ == "__main__":
    main()
