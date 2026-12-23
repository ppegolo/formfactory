"""The exported model of a metatrain checkpoint, made once and kept in a cache directory."""

from __future__ import annotations

import hashlib
import json
import logging
import os
import sys
import zipfile
from pathlib import Path

from formfactory.core.errors import InputError
from formfactory.core.provenance import model_record

log = logging.getLogger("formfactory.model.export")


def cache_dir() -> Path:
    """The directory of the exported models: ``formfactory`` in the cache directory of the user.

    Returns:
        The path (the directory need not exist).
    """
    if sys.platform == "win32":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData" / "Local")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Caches"
    else:
        base = Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache")
    return base / "formfactory"


def exported(checkpoint: str) -> str:
    """The model to run for ``checkpoint``: its export for a metatrain checkpoint, else the file.

    A metatrain checkpoint (``.ckpt``) is exported with metatrain into :func:`cache_dir`, with
    one status line that gives the place. The file there is named after the
    :func:`~formfactory.core.provenance.model_record` of the checkpoint, so each content of the
    checkpoint is exported once for each set of versions of the packages that export it, and
    later calls return that file; one that is not a whole archive is exported again. Any other
    file is an exported model and is returned as it is.

    Args:
        checkpoint: The density model's checkpoint file.

    Returns:
        The path of the exported model.

    Raises:
        InputError: ``checkpoint`` is a ``.ckpt`` file that metatrain cannot export.
    """
    record = model_record(checkpoint)
    if "exported_with" not in record:
        return checkpoint
    key = hashlib.sha256(json.dumps(record, sort_keys=True).encode()).hexdigest()[:16]
    path = cache_dir() / f"{Path(checkpoint).stem}-{key}.pt"
    if zipfile.is_zipfile(path):
        return str(path)
    log.info(f"exporting density model {Path(checkpoint).name} to {path}; later runs use this copy")
    from metatrain.utils.io import load_model

    # metatrain logs on the root logger, which installs a handler of its own if it has none
    silent = logging.NullHandler()
    logging.root.addHandler(silent)
    try:
        model = load_model(checkpoint).export()
    except Exception as exc:  # metatrain and the unpickler raise errors of many types
        reason = str(exc).splitlines()[0] if str(exc) else type(exc).__name__
        raise InputError(f"{checkpoint} is not a density model checkpoint: {reason}") from None
    finally:
        logging.root.removeHandler(silent)
    path.parent.mkdir(parents=True, exist_ok=True)
    part = path.with_name(f"{path.name}.{os.getpid()}.part")
    try:
        model.save(str(part))
        os.replace(part, path)
    finally:
        part.unlink(missing_ok=True)
    return str(path)
