"""Names and download of the density model checkpoints."""

from __future__ import annotations

import hashlib
import logging
import os
from pathlib import Path

from formfactory.core.errors import InputError
from formfactory.core.settings import MODELS

log = logging.getLogger("formfactory.model.fetch")


#: Hugging Face repository of the density models, metatrain checkpoints
#: ``models/<file>-v<version>.ckpt``, and the commit they are downloaded from.
MODEL_REPO = "lab-cosmo/pet-rho"
MODEL_REVISION = "53f35b00e63bccbc45c5d3b3b9be8e726215b56a"

#: The file of each model name in ``MODEL_REPO``: the release that predicts the density alone,
#: without the spin density.
MODEL_FILES = {"pet-rho-omol-l": "pet-rho-omol-nospin-l"}

#: SHA-256 of the released checkpoints, by file name; a checkpoint of one of these names is checked
#: against it each time it is looked up, and a named version without one is refused.
MODEL_SHA256 = {
    "pet-rho-omol-nospin-l-v1.0.0.ckpt": (
        "f0ef9414c34fc15f5c65624079fbc3aea93d15ac67f8bd141b16fa902df231c0"
    ),
}


def model_file(
    model: str | os.PathLike[str] | None, *, download: bool = True, local_dir: str | None = None
) -> str:
    """The checkpoint of ``model``: a file as it is, a name from the cache or else downloaded.

    A named model is looked up in the Hugging Face cache first (no network access); one that is
    not there is downloaded into it from ``MODEL_REPO`` (its file in ``MODEL_FILES``, at commit
    ``MODEL_REVISION``), with one status line that gives the size
    and the place (not with ``local_dir``). With ``HF_HUB_OFFLINE`` set nothing is downloaded.
    A checkpoint whose file name is one of ``MODEL_SHA256`` must have the released SHA-256, on
    every call; a named version that is not there is refused, and a file of another name is
    returned unchecked. A named model that fails the check is removed from the cache (the
    snapshot link and the file it points to), so that the next call downloads it again.

    Args:
        model: A checkpoint file, or a name from ``MODELS`` with an optional ``:version``
            (``pet-rho-omol-l``, ``pet-rho-omol-l:1.0.0``); without one, the latest version.
        download: Download a named model that is not cached yet; without it, such a model is an
            error that says to run ``formfactory fetch-model``.
        local_dir: Download into this directory instead of the Hugging Face cache.

    Returns:
        The path of the checkpoint (for a name, in the Hugging Face cache or ``local_dir``).

    Raises:
        InputError: ``model`` is ``None``, is neither a file nor a known name, names a version
            without a released SHA-256, is not cached with ``download`` off, cannot be
            downloaded, or is not the released file of its name.
    """
    if model is None:
        raise InputError(
            f"no density model given: set the model to a name ({', '.join(MODELS)}) "
            "or a checkpoint file"
        )
    model = os.fspath(model)
    if Path(model).is_file():
        return _released(model)
    name, _, version = model.lower().partition(":")
    if name not in MODELS:
        raise InputError(
            f"density model {model} does not exist and is not a model name ({', '.join(MODELS)})"
        )
    import huggingface_hub
    from huggingface_hub import constants, hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError, RepositoryNotFoundError

    filename = f"{MODEL_FILES[name]}-v{version or MODELS[name]}.ckpt"
    if filename not in MODEL_SHA256:
        raise InputError(
            f"density model {model}: {filename} is not a released checkpoint, so its "
            "SHA-256 cannot be checked; set model to the checkpoint file"
        )
    if local_dir is None:
        try:
            cached = hf_hub_download(
                MODEL_REPO,
                filename,
                subfolder="models",
                revision=MODEL_REVISION,
                local_dir=None,
                local_files_only=True,
            )
        except LocalEntryNotFoundError:
            pass
        else:
            return _downloaded(cached, model, filename)
    if not download or (local_dir is None and constants.HF_HUB_OFFLINE):
        raise InputError(
            f"density model {model} is not downloaded yet; run formfactory fetch-model {model}"
        )
    if local_dir is None:
        try:
            size = huggingface_hub.get_hf_file_metadata(
                huggingface_hub.hf_hub_url(
                    MODEL_REPO, f"models/{filename}", revision=MODEL_REVISION
                )
            ).size
            what = f"{size / 1e6:.0f} MB, " if size else ""
        except Exception:  # the size only feeds the status line
            what = ""
        log.info(
            f"downloading density model {name} ({what}{filename}) from huggingface.co/"
            f"{MODEL_REPO} to {constants.HF_HUB_CACHE}; later runs use this copy"
        )
    try:
        path = hf_hub_download(
            MODEL_REPO,
            filename,
            subfolder="models",
            revision=MODEL_REVISION,
            local_dir=local_dir,
            local_files_only=False,
        )
    except RepositoryNotFoundError:
        raise InputError(
            f"density model {model}: the repository huggingface.co/{MODEL_REPO} is "
            "not accessible (it may be private or need a login: run hf auth login "
            "or set HF_TOKEN)"
        ) from None
    except Exception as exc:  # the hub's HTTP client raises its own connection errors
        reason = (
            "no connection to huggingface.co"
            if isinstance(exc, (LocalEntryNotFoundError, ConnectionError, TimeoutError))
            else type(exc).__name__
        )
        raise InputError(
            f"density model {model}: cannot download models/{filename} from "
            f"huggingface.co/{MODEL_REPO} ({reason}); on a machine with internet "
            f"run formfactory fetch-model {model} --to DIR, copy the file here and "
            "set model to it"
        ) from None
    return _downloaded(path, model, filename)


def _downloaded(path: str, model: str, filename: str) -> str:
    """``path``, a download of ``model``; removed with the file it links to unless released."""
    if _sha256(path) != MODEL_SHA256[filename]:
        blob = Path(path).resolve()
        Path(path).unlink()
        blob.unlink(missing_ok=True)
        raise InputError(
            f"density model {model}: the file downloaded from huggingface.co/"
            f"{MODEL_REPO} is not the released {filename} (its SHA-256 differs) and "
            "was removed; run formfactory fetch-model again"
        )
    return path


def _released(path: str) -> str:
    """``path``, after checking a file named as a released checkpoint against ``MODEL_SHA256``."""
    expected = MODEL_SHA256.get(Path(path).name)
    if expected is not None and _sha256(path) != expected:
        raise InputError(
            f"density model {path} is not the released {Path(path).name} (its "
            "SHA-256 differs); download it again with formfactory fetch-model, or "
            "give a checkpoint of your own another file name"
        )
    return path


def _sha256(path: str) -> str:
    """The SHA-256 hex digest of a file."""
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()
