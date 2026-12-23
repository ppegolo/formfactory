"""Running SHELXL: the binary, one run, its error lines and its ``.fcf`` reflection list."""

from __future__ import annotations

import os
import re
import shutil
import signal
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path

import numpy as np

from formfactory.core.errors import FormfactoryError, InputError
from formfactory.core.textfile import write_text
from formfactory.structure.scan import instruction_cards
from formfactory.structure.source import read_source


def shelxl_binary() -> str:
    """The ``shelxl`` setting (``$FORMFACTORY_SHELXL``, else the settings file), else ``shelxl``.

    Returns:
        The executable to run.

    Raises:
        InputError: There is none, it does not exist or is not executable, or it is the running
            program itself (the drop-in set as its own SHELXL).
    """
    from formfactory.core.settings import machine_settings

    setting = machine_settings({})["shelxl"][0]
    binary = shutil.which(setting or "shelxl")
    if setting and binary is None:
        state = "is not executable" if Path(setting).is_file() else "does not exist"
        raise InputError(f"SHELXL {setting} {state}; run formfactory configure --shelxl PATH")
    if binary is None:
        raise InputError(
            "SHELXL not found; run formfactory configure --shelxl PATH, or put shelxl on the path"
        )
    if Path(binary).resolve() == Path(sys.argv[0]).resolve():
        raise InputError(
            "the SHELXL setting points at formfactory-shelxl itself; set it "
            "to the real SHELXL (formfactory configure --shelxl PATH)"
        )
    return os.path.abspath(binary)


#: SHELXL's limit on ``-b`` times the square root of ``-t`` (32-bit arrays), with some margin
_MAX_B = 65000


def _usable_cpus() -> int:
    """The CPUs this process may run on (the affinity mask where the platform has one)."""
    if hasattr(os, "sched_getaffinity"):
        return len(os.sched_getaffinity(0))
    return os.cpu_count() or 1


def shelxl_threads(max_atoms: int, limit: int | None = None) -> int:
    """SHELXL's ``-t`` for ``-b max_atoms``, keeping ``-b`` times the root of ``-t`` within limits.

    Without ``-t`` SHELXL starts one thread per CPU of the node, not of the job.

    Args:
        max_atoms: SHELXL's ``-b``.
        limit: The most threads wanted; default the CPUs this process may use.

    Returns:
        The thread count.
    """
    return max(1, min(limit or _usable_cpus(), int((_MAX_B / max_atoms) ** 2)))


def run_shelxl(
    ins: str | Path,
    log: str | Path | None = None,
    *,
    args: list[str] | None = None,
    threads: int | None = None,
    deterministic: bool = False,
    max_atoms: int | None = None,
    replace: bool = False,
) -> None:
    """Run SHELXL on ``<name>.ins`` in its directory; the output goes to ``log``.

    With ``replace`` SHELXL takes over this process (on Windows, which cannot, this process
    waits and exits with SHELXL's status): its output reaches the caller's terminal, and the
    process id that ShelXle's Stop button signals stays the same.

    ``max_atoms`` becomes SHELXL's ``-b``. Its default sizing is meant for small molecules and a
    protein overruns it (``** ARRAYS TOO SMALL - INCREASE -b **`` on a later cycle, after the
    first has already written a plausible-looking ``.res``). A run that stops this way is
    repeated once with ``-b`` 10 % above the least-squares parameter count SHELXL reports just
    before the message (and ``-t`` lowered to keep ``-b * sqrt(-t)`` within SHELXL's limit).

    The outputs of an earlier run that this one writes again (:func:`shelxl_child`) are removed
    first (not with ``replace``), so that those in the directory afterwards are this run's.

    Args:
        ins: The ``.ins`` file to refine (its directory becomes SHELXL's working directory,
            and its stem the project name).
        log: Where SHELXL's stdout/stderr is written; ``None`` for nowhere (and with
            ``replace``, where it reaches the terminal).
        args: Further SHELXL arguments, after the project name.
        threads: SHELXL's ``-t``; default the count :func:`shelxl_threads` allows for
            ``max_atoms``, or the CPUs this process may use without it (not with ``replace``,
            which leaves SHELXL's own default to the calling program).
        deterministic: Run SHELXL on one thread (``-t1``, in place of ``threads``), since its
            output on more threads varies from run to run in the last digit.
        max_atoms: SHELXL's ``-b``.
        replace: Replace this process by SHELXL (the drop-in), with no retry.

    SHELXL that cannot be started, runs too long, exits with a non-zero status (the message
    gives its error lines), or runs out of arrays (``ARRAYS TOO SMALL``) again after the retry,
    beyond the largest ``-b`` or without saying how many parameters it refines, is a
    ``FormfactoryError``.
    """
    ins = Path(ins)
    if deterministic:
        threads = 1
    if not threads and (max_atoms or not replace):
        threads = shelxl_threads(max_atoms) if max_atoms else _usable_cpus()
    if replace:
        command = [shelxl_binary(), *_size(threads, max_atoms), ins.stem, *(args or [])]
        if os.name == "nt":
            sys.exit(_child(command, ins.parent).returncode)
        os.chdir(ins.parent)
        os.execv(command[0], command)

    def run(command: list[str]) -> tuple[int, str]:
        return 0, _run(command, ins.parent, _timeout(), log)

    _within_arrays(ins, args or [], threads, max_atoms, run)


def shelxl_child(ins: str | Path, args: list[str]) -> int:
    """Run SHELXL on ``<name>.ins`` as the drop-in does between updates: a child process.

    SHELXL gets ``<name>`` and ``args`` and nothing else, in the directory of ``ins``, and its
    output reaches this process's standard output as it prints it. A run that stops with
    ``** ARRAYS TOO SMALL - INCREASE -b **`` is repeated once as :func:`run_shelxl` repeats it,
    with the ``-b`` and ``-t`` of ``args`` replaced (``-t`` at most that of ``args``).

    SHELXL writes ``<name>.res``, ``.lst`` and ``.fcf`` on every run and ``<name>.cif`` when
    the instructions hold ``ACTA``. Those of an earlier run are removed first, so that those in
    the directory afterwards are this run's; a ``<name>.cif`` that SHELXL would not write, such
    as a CIF the structure came from, is left in place.

    Args:
        ins: The ``.ins`` file to refine.
        args: SHELXL's options, in their order.

    Returns:
        SHELXL's exit status.

    SHELXL that cannot be started, or runs out of arrays again after the retry, beyond the
    largest ``-b`` or without saying how many parameters it refines, is a ``FormfactoryError``.
    """
    ins = Path(ins)

    def run(command: list[str]) -> tuple[int, str]:
        result = _child(command, ins.parent, echo=True)
        return result.returncode, result.stdout

    return _within_arrays(ins, args, None, None, run)


def _size(threads: int | None, max_atoms: int | None) -> list[str]:
    """SHELXL's ``-t`` and ``-b`` options, those given."""
    return ([f"-t{threads}"] if threads else []) + ([f"-b{max_atoms}"] if max_atoms else [])


def _within_arrays(
    ins: Path,
    args: list[str],
    threads: int | None,
    max_atoms: int | None,
    run: Callable[[list[str]], tuple[int, str]],
) -> int:
    """Run SHELXL on ``ins`` with ``run``, and once more with a larger ``-b`` if it runs out.

    ``run`` takes the command and returns SHELXL's exit status and what it printed. The retry
    takes ``-b`` 10 % above the least-squares parameter count SHELXL prints before
    ``ARRAYS TOO SMALL``, in place of any ``-b`` and ``-t`` of ``args``, and ``-t`` lowered from
    ``threads`` (else the ``-t`` of ``args``) to keep ``-b * sqrt(-t)`` within SHELXL's limit.

    Returns:
        SHELXL's exit status; a run that exits with another than 0 is not retried.

    Raises:
        FormfactoryError: SHELXL runs out of arrays again after the retry, beyond the largest
            ``-b``, or without the parameter count.
    """
    retry = False
    while True:
        _remove_outputs(ins)
        status, output = run([shelxl_binary(), *_size(threads, max_atoms), ins.stem, *args])
        if status or "** ARRAYS TOO SMALL" not in output:
            return status
        needed = re.search(
            r"(\d+) l\.s\. parameters for cycle\s+\d+\s+\*\* ARRAYS TOO SMALL", output
        )
        stopped = f"SHELXL ran out of arrays (ARRAYS TOO SMALL) in {ins.parent}"
        if needed is None:
            raise FormfactoryError(stopped)
        parameters = int(needed.group(1))
        if retry or -(-parameters * 11 // 10) > _MAX_B:
            raise FormfactoryError(
                f"{stopped} at {parameters} least-squares parameters"
                + (
                    f", again with -b{max_atoms}"
                    if retry
                    else f", more than its largest -b ({_MAX_B}) holds"
                )
            )
        given = [int(a[2:]) for a in args if re.fullmatch(r"-t\d+", a)]
        max_atoms = -(-parameters * 11 // 10)
        threads = shelxl_threads(max_atoms, threads or (given[-1] if given else None))
        args = [a for a in args if not re.fullmatch(r"-[bt]\d+", a)]
        retry = True


def _remove_outputs(ins: Path) -> None:
    """Remove the ``.res``, ``.lst``, ``.fcf`` beside ``ins``, and its ``.cif`` with ``ACTA``."""
    acta = ins.is_file() and any(
        card.key == "ACTA" for card in instruction_cards(read_source(ins).resolved)
    )
    for suffix in ("res", "lst", "fcf", *(["cif"] if acta else [])):
        ins.with_suffix(f".{suffix}").unlink(missing_ok=True)


def _child(
    command: list[str],
    cwd: str | Path,
    timeout: float | None = None,
    capture: bool = False,
    echo: bool = False,
) -> subprocess.CompletedProcess[str]:
    """Run SHELXL as a child process that does not outlive this one.

    Ctrl-C, and a SIGTERM to this process (raised as ``KeyboardInterrupt`` while SHELXL runs),
    stop SHELXL before the interruption goes on. With ``capture`` its output is returned, each
    byte that is not UTF-8 kept as a lone surrogate; with ``echo`` its output, stderr merged
    into stdout, is also written to this process's standard output line by line as it comes
    (``timeout`` is then not applied).

    Raises:
        FormfactoryError: SHELXL cannot be started.
        subprocess.TimeoutExpired: It runs longer than ``timeout`` seconds, and was stopped.
    """
    pipe = subprocess.PIPE if capture or echo else None
    previous = signal.signal(signal.SIGTERM, signal.default_int_handler)
    try:
        with subprocess.Popen(
            command,
            cwd=cwd,
            stdout=pipe,
            stderr=subprocess.STDOUT if echo else pipe,
            encoding="utf-8",
            errors="surrogateescape",
        ) as process:
            try:
                if echo:
                    assert process.stdout is not None
                    stdout, stderr = "".join(_echoed(process.stdout)), ""
                    process.wait()
                else:
                    stdout, stderr = process.communicate(timeout=timeout)
            except BaseException:
                process.kill()
                process.wait()
                raise
    except OSError as err:
        raise FormfactoryError(f"SHELXL {command[0]} cannot be run: {err.strerror}") from None
    finally:
        signal.signal(signal.SIGTERM, previous)
    return subprocess.CompletedProcess(command, process.returncode, stdout or "", stderr or "")


def _echoed(lines: Iterable[str]) -> Iterator[str]:
    """``lines``, each also written to this process's standard output as it comes."""
    sys.stdout.flush()
    for line in lines:
        sys.stdout.buffer.write(line.encode("utf-8", "surrogateescape"))
        sys.stdout.buffer.flush()
        yield line


def _timeout() -> float:
    """Seconds one SHELXL run may take: ``$FORMFACTORY_SHELXL_TIMEOUT``, else two hours."""
    return float(os.environ.get("FORMFACTORY_SHELXL_TIMEOUT") or 7200)


def _run(
    command: list[str],
    cwd: str | Path,
    timeout: float,
    log: str | Path | None = None,
) -> str:
    """Run SHELXL and return what it printed, which is also written to ``log`` if given.

    Raises:
        FormfactoryError: SHELXL cannot be started, runs longer than ``timeout`` seconds, is
            stopped by a signal, or exits with a non-zero status.
    """
    try:
        result = _child(command, cwd, timeout, capture=True)
    except subprocess.TimeoutExpired:
        raise FormfactoryError(
            f"SHELXL ran for more than {timeout:g} s in {cwd} and was stopped; set "
            "FORMFACTORY_SHELXL_TIMEOUT (seconds) to allow more"
        ) from None
    output = result.stdout + result.stderr
    if log is not None:
        write_text(log, output)
    if result.returncode < 0:
        raise FormfactoryError(f"SHELXL was stopped by signal {-result.returncode} in {cwd}")
    if result.returncode:
        printed = shelxl_complaint(output)
        raise FormfactoryError(
            f"SHELXL exited with status {result.returncode} in {cwd}"
            + (f": {printed}" if printed else "")
        )
    return output


def shelxl_errors(text: str) -> list[str]:
    """The error lines (``**``) of SHELXL's listing or printed output.

    Args:
        text: The listing or output.

    Returns:
        The lines, stripped.
    """
    return [line.strip() for line in text.splitlines() if "** " in line]


def shelxl_complaint(text: str) -> str:
    """What a failed SHELXL run printed: its error lines, else its last three lines.

    Args:
        text: SHELXL's printed output.

    Returns:
        The lines, stripped and joined by ``; ``; empty when it printed nothing.
    """
    printed = (
        shelxl_errors(text) or [line.strip() for line in text.splitlines() if line.strip()][-3:]
    )
    return "; ".join(printed)


def read_fcf_list(path: str | Path) -> np.ndarray:
    """The reflection list of a SHELXL ``LIST 4`` ``.fcf``, with the status column.

    The indices are ``3I4``, so a negative index can touch the one before it.

    Args:
        path: A SHELXL ``.fcf`` file.

    Returns:
        ``(n, 6)`` array of ``h k l F_c^2 F_o^2 sigma``; no rows when the file has no list.

    Raises:
        InputError: The file holds another list than ``LIST 4``.
        FormfactoryError: A row of the list cannot be read.
    """
    rows, listed = [], False
    for line in Path(path).read_text(errors="replace").splitlines():
        if not listed:
            code = re.match(r"_shelx_refln_list_code\s+(\S+)", line)
            if code and code.group(1) != "4":
                raise InputError(
                    f"{Path(path).name} holds a LIST {code.group(1)} reflection list; "
                    "only LIST 4 is read"
                )
            listed = "_refln_observed_status" in line
            continue
        if not line.strip():
            continue
        tokens = line[12:].split()
        try:
            row = [
                int(line[0:4]),
                int(line[4:8]),
                int(line[8:12]),
                *(float(token) for token in tokens[:3]),
            ]
        except ValueError:
            row = []
        if len(tokens) != 4 or not row:
            raise FormfactoryError(
                f"{Path(path).name}: cannot read the reflection row {line.strip()!r}"
            )
        rows.append(row)
    return np.array(rows).reshape(-1, 6)
