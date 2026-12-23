"""What the refinement routes share: the ``result.json`` record and a run directory."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import re
import shutil
import sys
import time
from collections.abc import Mapping, Sequence
from contextlib import suppress
from dataclasses import dataclass, field, fields
from pathlib import Path
from tempfile import mkdtemp
from types import TracebackType
from typing import IO, Any

from formfactory.core.device import ranks
from formfactory.core.errors import InputError
from formfactory.core.provenance import provenance
from formfactory.core.settings import Settings
from formfactory.core.textfile import replacing, write_text

log = logging.getLogger(__name__)


#: the prefix of the names a run reserves inside its run directory: its staging directory, which
#: it writes into until it has written ``result.json``, the backup of the earlier run while it
#: moves its files in, and the lock file
STAGING = ".formfactory-run-"

#: the prefix of the directory that holds the files of the earlier run while a run moves its own
#: files into the run directory
BACKUP = f"{STAGING}backup-"

#: the file a run holds locked while it is open, so that one run at a time writes into a run
#: directory
LOCK = f"{STAGING}lock"

#: the files the engine and the dynamical route write into a run directory
RUN_FILES = (
    "result.json",
    "refined.res",
    "refined.npz",
    "reflections.npz",
    "refined.cif",
    "refined.fcf",
    "geometry.json",
    "coefficients.npz",
    "peaks.json",
    "residual.cube",
    "fo.cube",
    "holdout.npz",
    "iteration_*.res",
    "input.ins",
    "input.hkl",
    "input.fab",
    "table.tsc",
    "table_*.tsc",
)


def _sha256(path: Path) -> str:
    """Read the current SHA-256 digest of a file without caching it."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def _legacy_outputs(out: Path, summary: Mapping[str, Any]) -> list[Path]:
    """Recognize the conventional outputs of runs written before file digests."""
    names = ["refined.res"]
    radiation = summary.get("radiation")
    if radiation != "electron-dynamical":
        names += ["refined.npz", "reflections.npz", "refined.cif", "refined.fcf", "geometry.json"]
    if radiation is None:
        names += ["table.tsc", "input.ins", "input.hkl", "input.fab", "holdout.npz"]
        names += sorted(
            p.name
            for p in out.iterdir()
            if re.fullmatch(r"table_[0-9]+\.tsc|iteration_[0-9]+\.res", p.name)
        )
    elif radiation == "electron-dynamical":
        if "folds" in summary:
            names.append("holdout.npz")
        if summary.get("ff") == "ml" and (summary.get("options") or {}).get("save_table"):
            names.append("table.tsc")
            names += [f"table_{i}.tsc" for i in range(1, len(summary.get("har_iterations") or []))]
    else:
        if summary.get("maps"):
            names += ["coefficients.npz", "peaks.json", "residual.cube", "fo.cube"]
        names += [f"iteration_{i}.res" for i in range(len(summary.get("har_iterations") or []) - 1)]
    return [out / name for name in names]


def earlier_outputs(
    out: str | Path,
    keep: Sequence[str | Path] = (),
    *,
    patterns: Sequence[str] = RUN_FILES,
    marker: str = "result.json",
) -> list[Path]:
    """The files of a finished run eligible for removal or replacement.

    Use the relative paths and digests in ``result.json``. Legacy results have only the
    conventional outputs of their route. Workflows with a different completion marker, such as
    the SHELXL loop example, identify their outputs using their own glob patterns.

    Args:
        out: The run directory.
        keep: Files to leave out, such as the inputs of the next run.
        patterns: Output glob patterns for a workflow with a custom marker.
        marker: The file that marks a completed run.

    Returns:
        The files, with ``result.json`` first for standard refinement runs.
    """
    out = Path(out)
    result = out / marker
    if result.is_symlink() or not result.is_file():
        return []
    kept = {Path(p).resolve() for p in keep}
    if marker != "result.json":
        return [
            p
            for pattern in patterns
            for p in sorted(out.glob(pattern))
            if p.is_file() and p.resolve() not in kept
        ]
    try:
        summary = json.loads(result.read_text())
    except ValueError:
        summary = {}
    owned = [] if result.resolve() in kept else [result]
    if not isinstance(summary, dict) or "outputs" not in summary:
        legacy = _legacy_outputs(out, summary if isinstance(summary, dict) else {})
        return owned + [
            p for p in legacy if not p.is_symlink() and p.is_file() and p.resolve() not in kept
        ]
    recorded = summary["outputs"]
    if not isinstance(recorded, dict):
        return owned
    root = out.resolve()
    for name, digest in sorted(recorded.items()):
        relative = Path(name)
        if not relative.parts or relative.anchor or ".." in relative.parts:
            continue
        if relative.parts[0].startswith(STAGING) or relative == Path("result.json"):
            continue
        path = out / relative
        if (
            not path.is_symlink()
            and path.is_file()
            and path.resolve() == root / relative
            and path.resolve() not in kept
            and _sha256(path) == digest
        ):
            owned.append(path)
    return owned


def json_text(value: Any, indent: int | None = None) -> str:
    """``value`` as strict JSON, with ``null`` for a number that is not finite.

    Args:
        value: Dictionaries, lists, tuples, strings, numbers, booleans and ``None``.
        indent: Indent of nested values, as :func:`json.dumps` takes it.

    Returns:
        The JSON text.
    """

    def finite(v: Any) -> Any:
        if isinstance(v, float) and not math.isfinite(v):
            return None
        if isinstance(v, dict):
            return {k: finite(x) for k, x in v.items()}
        if isinstance(v, list | tuple):
            return [finite(x) for x in v]
        return v

    return json.dumps(finite(value), indent=indent, allow_nan=False)


def _lock(path: Path) -> IO[bytes] | None:
    """``path``, opened and locked by this process, or ``None`` if another holds it locked.

    The operating system releases the lock when the file is closed or the process ends.

    Args:
        path: The lock file, created if missing.

    Returns:
        The open file, for :func:`_unlock`.
    """
    handle = path.open("a+b")
    handle.seek(0)
    try:
        if sys.platform == "win32":
            import msvcrt

            msvcrt.locking(handle.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        handle.close()
        return None
    return handle


def _unlock(handle: IO[bytes]) -> None:
    """Release a lock of :func:`_lock` and close its file.

    Args:
        handle: The open lock file.
    """
    if sys.platform == "win32":
        import msvcrt

        handle.seek(0)
        msvcrt.locking(handle.fileno(), msvcrt.LK_UNLCK, 1)
    handle.close()


def _restore(out: Path, backup: Path) -> None:
    """Put the earlier run that ``backup`` holds back into ``out`` and remove ``backup``.

    Once the files of the earlier run are all in ``backup``, its file ``published`` names the
    files and directories that the new run moves into ``out``; those are removed first. The
    earlier ``result.json`` goes back last, so that ``out`` holds a complete result only once
    the earlier run is whole again.

    Args:
        out: The run directory.
        backup: The backup directory (``BACKUP``) of the run that was moving its files in.
    """
    record = backup / "published"
    if record.is_file():
        published = json.loads(record.read_text())
        for name in published["files"]:
            (out / name).unlink(missing_ok=True)
        for name in reversed(published["directories"]):
            with suppress(OSError):
                (out / name).rmdir()
        record.unlink()
    earlier = backup / "earlier"
    files = sorted(p for p in earlier.rglob("*") if p.is_file())
    for p in sorted(files, key=lambda p: p == earlier / "result.json"):
        target = out / p.relative_to(earlier)
        target.parent.mkdir(parents=True, exist_ok=True)
        p.replace(target)
    shutil.rmtree(backup)


@dataclass
class RunSummary:
    """What every run directory's ``result.json`` says, whichever route made it.

    The agreement statistics are ``None`` where a route has none: a dynamical run has no ``wR2``
    or GooF, and its ``R1`` and ``R1_all`` are ``R(obs)`` (``I > 3 sigma``) and ``R(all)`` of the
    intensities; for the others ``R1`` is on ``F_o > 4 sigma``. Whatever else a route records is
    in ``details``, which is written at the top level of the file, beside the entries below.

    Attributes:
        ins: The instruction file of the run.
        ff: The form factors: ``iam``, ``ml`` or ``table``.
        radiation: ``xray``, ``electron`` or ``electron-dynamical``.
        R1: R1 of the refinement.
        R1_all: R1 over all reflections.
        wR2: wR2 on ``F_o^2``.
        goof: Goodness of fit.
        R1_free: R1 of the held-out reflections.
        wR2_free: wR2 of the held-out reflections.
        n_refl: Number of reflections in the refinement.
        argv: The command line.
        inputs: SHA-256 of the input files by path, as the ``formfactory refine`` commands
            record them.
        options: The options of the run, with its settings.
        seconds: Time by stage, with ``total``.
        provenance: What made the result (:func:`formfactory.core.provenance.provenance`).
        details: The entries of the route that has them.
    """

    ins: str | None = None
    ff: str | None = None
    radiation: str | None = None
    R1: float | None = None
    R1_all: float | None = None
    wR2: float | None = None
    goof: float | None = None
    R1_free: float | None = None
    wR2_free: float | None = None
    n_refl: int | None = None
    argv: list[str] | None = None
    inputs: dict[str, str] | None = None
    options: dict[str, Any] = field(default_factory=dict)
    seconds: dict[str, float] = field(default_factory=dict)
    provenance: dict[str, Any] = field(default_factory=dict)
    details: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        """The record as it is written: the entries, then the details.

        Returns:
            The JSON object.
        """
        out = {f.name: getattr(self, f.name) for f in fields(self) if f.name != "details"}
        return out | self.details

    def write(self, path: str | Path) -> None:
        """Write the record as JSON (:func:`json_text`), through a temporary file (``replacing``).

        Args:
            path: The ``result.json`` file.
        """
        with replacing(path) as part:
            part.write_text(json_text(self.to_dict(), indent=1))

    @classmethod
    def read(cls, path: str | Path) -> RunSummary:
        """The record of a ``result.json``; keys that are no entry go to ``details``.

        Args:
            path: The ``result.json`` file.

        Returns:
            The record.
        """
        data = json.loads(Path(path).read_text())
        known = {f.name for f in fields(cls)} - {"details"}
        return cls(
            **{k: v for k, v in data.items() if k in known},
            details={k: v for k, v in data.items() if k not in known},
        )

    def brief(self, *extra: str) -> dict[str, Any]:
        """The statistics, the form factors and the named details, as ``--json`` prints them.

        Args:
            *extra: Names of details of the route to add.

        Returns:
            The entries by name.
        """
        keys = ("R1", "R1_all", "wR2", "goof", "R1_free", "wR2_free", "n_refl", "ff")
        return {k: getattr(self, k) for k in keys} | {k: self.details.get(k) for k in extra}


class Run:
    """A refinement's run directory and the ranks that share it.

    A run opened with ``with`` holds ``out`` locked (``LOCK``, on rank 0), so that no other run
    writes into it at the same time; it writes into a new staging directory inside ``out``
    (``dir``), and :meth:`save` moves its files into ``out``. Until then ``out`` is left as it
    was: when the block raises, the staging directory is removed. A run opened on ``out`` first
    removes what a killed run left there: its staging directory, and the backup of the earlier
    run if it was killed while it moved its files in (:meth:`save`), which goes back into
    ``out`` unless the new run had moved in its ``result.json``.

    Args:
        out: Run directory, created if missing.
        device: Torch device, ``"auto"`` for a GPU if there is one.
        distributed: Join the process group of a ``torchrun`` launch; the device is then this
            rank's own.
        deterministic: Make torch use deterministic algorithms (``make_deterministic``).

    Attributes:
        out: The run directory.
        dir: The directory the run writes into: its staging directory while the run is open,
            ``out`` otherwise.
        device: The device this process computes on.
        comm: This process's place among the ranks.
        started: ``time.perf_counter()`` when the run began.

    Raises:
        InputError: ``out`` is a file.
    """

    def __init__(
        self,
        out: str | Path,
        device: str,
        distributed: bool,
        deterministic: bool = False,
    ) -> None:
        self.out = self.dir = Path(out)
        self.comm, self.device = ranks(device, distributed, deterministic)
        try:
            self.out.mkdir(parents=True, exist_ok=True)
        except FileExistsError:
            raise InputError(f"{self.out} is a file, not a run directory") from None
        self.started = time.perf_counter()
        self._borrowed: set[Path] = set()
        self._include_shadows: dict[Path, str] = {}
        self._lock: IO[bytes] | None = None

    @property
    def seconds(self) -> float:
        """The time since the run began, seconds."""
        return time.perf_counter() - self.started

    def __enter__(self) -> Run:
        """Open the run: lock ``out``, clear what a killed run left there, make a staging folder.

        Returns:
            The run.

        Raises:
            InputError: Another run holds ``out`` locked.
        """
        staging = refusal = None
        if self.comm.is_root:
            self._lock = _lock(self.out / LOCK)
            if self._lock is None:
                refusal = (
                    f"another run is writing into {self.out}; wait for it to finish or choose "
                    "another run directory"
                )
            else:
                for backup in sorted(self.out.glob(f"{BACKUP}*")):
                    if (self.out / "result.json").is_file():
                        shutil.rmtree(backup)
                    else:
                        _restore(self.out, backup)
                for p in self.out.glob(f"{STAGING}*"):
                    if p.is_dir():
                        shutil.rmtree(p)
                staging = mkdtemp(prefix=STAGING, dir=self.out)
        staging, refusal = self.comm.from_root((staging, refusal))
        if refusal is not None:
            raise InputError(refusal)
        self._borrowed.clear()
        self._include_shadows.clear()
        self.dir = Path(staging)
        return self

    def __exit__(
        self,
        kind: type[BaseException] | None,
        error: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Close the run: remove its staging directory if :meth:`save` has not, release ``out``.

        Args:
            kind: The type of the exception the block raised, if any.
            error: That exception.
            traceback: Its traceback.
        """
        if self.comm.is_root and self.dir != self.out:
            shutil.rmtree(self.dir)
        self.dir = self.out
        if self._lock is not None:
            _unlock(self._lock)
            self._lock = None

    def claim(
        self,
        copies: Mapping[str, Path],
        keep: Sequence[str | Path] = (),
        shadows: Mapping[str, str] | None = None,
    ) -> list[str]:
        """Check where the run will copy its includes and select the files it must copy.

        An include already at its destination can be borrowed if it has the required bytes.
        An unchanged copy of an earlier run stays eligible for replacement. Check the two
        required outputs here and check all actual destinations again in :meth:`save`. An
        obstructed path raises ``InputError``.

        Args:
            copies: The files the run copies into ``out``, by name relative to ``out``, each with
                the file it copies.
            keep: Other inputs of the run.
            shadows: Destination paths that would change the resolution of the given include names.

        Returns:
            The names of the includes to copy into the staging directory.
        """
        self._borrowed.update(Path(p).resolve() for p in keep)
        earlier = set(earlier_outputs(self.out, list(self._borrowed)))
        self._include_shadows = {self.out / path: name for path, name in (shadows or {}).items()}
        self._check_shadows(earlier, set())
        for name in ("result.json", "refined.res"):
            self._check_target(self.out / name, earlier)
        needed = []
        for name, source in copies.items():
            target = self.out / name
            if target.is_file() and (
                target.resolve() == source.resolve()
                or (target not in earlier and _sha256(target) == _sha256(source))
            ):
                self._borrowed.add(target.resolve())
                continue
            self._check_target(target, earlier, copy=True)
            needed.append(name)
        return needed

    def _check_shadows(self, earlier: set[Path], staged: set[Path]) -> None:
        """Ensure the output directory gives each include line its original resolution."""
        for path, name in self._include_shadows.items():
            if path in staged or (path.is_file() and path not in earlier):
                raise InputError(
                    f"{path} would change the resolution of +{name}; "
                    "move it or choose another run directory"
                )

    def _check_target(self, target: Path, earlier: set[Path], *, copy: bool = False) -> None:
        """Check that publication can create or replace ``target`` without touching other files."""
        what = "; move it or choose another run directory"
        for parent in reversed(target.relative_to(self.out).parents):
            if parent == Path("."):
                continue
            folder = self.out / parent
            if folder.is_symlink():
                raise InputError(f"{folder} is a link where the run writes a directory{what}")
            if folder.exists() and not folder.is_dir():
                raise InputError(f"{folder} is a file where the run writes a directory{what}")
        if target.is_symlink():
            raise InputError(f"{target} is a link where the run writes a file{what}")
        if target.is_dir():
            raise InputError(f"{target} is a directory where the run writes a file{what}")
        if target.exists() and target not in earlier:
            raise InputError(
                f"{target} is not a file of an earlier run"
                + (" and differs from the file the run copies there" if copy else "")
                + what
            )

    def write(self, name: str, text: str) -> None:
        """Write ``text`` to a file of the run on rank 0.

        Args:
            name: File name, relative to ``dir``.
            text: Its content.
        """
        if self.comm.is_root:
            write_text(self.dir / name, text)

    def published(self, path: str | Path) -> Path:
        """Where a file of the run is once :meth:`save` has moved it into ``out``.

        Args:
            path: A file, of ``dir`` or not.

        Returns:
            The file of ``out`` for a file of ``dir``, ``path`` for any other.
        """
        path = Path(path)
        return self.out / path.relative_to(self.dir) if path.is_relative_to(self.dir) else path

    def provenance(self, checkpoint: str | None, settings: Settings) -> dict[str, Any]:
        """What makes the result of this run.

        Args:
            checkpoint: The density model's checkpoint, ``None`` for a run without one.
            settings: The settings of the run.

        Returns:
            :func:`~formfactory.core.provenance.provenance` on the device of this process, with
            the number of ranks (``world_size``); it refuses a ``checkpoint`` that is not a
            file.
        """
        return {
            **provenance(model=checkpoint, settings=settings, device=self.device),
            "world_size": self.comm.world,
        }

    def save(self, summary: RunSummary) -> None:
        """Write ``result.json`` on rank 0, which finishes the run, and move its files into ``out``.

        Record the staged files, including copied inputs, by relative path and SHA-256 digest.
        Move the replaceable files of the earlier run into a backup with ``result.json`` first.
        Move in the new files with ``result.json`` last, then remove the backup. If a move fails,
        remove the files moved in and restore the earlier run.

        Args:
            summary: The result of the run.

        Raises:
            BaseException: What a failed move raised, once the earlier run is back in ``out``.
        """
        if not self.comm.is_root:
            return
        result = self.dir / "result.json"
        if self.dir == self.out:
            summary.write(result)
            return
        files = sorted(p for p in self.dir.rglob("*") if p.is_file() and p != result)
        summary.details["outputs"] = {p.relative_to(self.dir).as_posix(): _sha256(p) for p in files}
        files.append(result)
        names = [p.relative_to(self.dir) for p in files]
        keep = [*self._borrowed, *(Path(p).resolve() for p in (summary.inputs or ()))]
        earlier = earlier_outputs(self.out, keep)
        replaceable = set(earlier)
        self._check_shadows(replaceable, {self.out / name for name in names})
        for name in names:
            self._check_target(self.out / name, replaceable)
        summary.write(result)
        directories = sorted(
            {d.as_posix() for n in names for d in n.parents if not (self.out / d).exists()},
            key=lambda d: len(Path(d).parts),
        )
        backup = Path(mkdtemp(prefix=BACKUP, dir=self.out))
        try:
            for p in earlier:
                kept = backup / "earlier" / p.relative_to(self.out)
                kept.parent.mkdir(parents=True, exist_ok=True)
                p.replace(kept)
            with replacing(backup / "published") as part:
                part.write_text(
                    json.dumps({"files": [n.as_posix() for n in names], "directories": directories})
                )
            for d in directories:
                (self.out / d).mkdir()
            for p, name in zip(files, names, strict=True):
                p.replace(self.out / name)
        except BaseException:
            _restore(self.out, backup)
            raise
        shutil.rmtree(backup)
        shutil.rmtree(self.dir)
        self.dir = self.out
