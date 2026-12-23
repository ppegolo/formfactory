"""``formfactory.model.fetch``: model names, the download and the cache."""

import re

import pytest
from _workspace import RELEASED

from formfactory.core.errors import InputError
from formfactory.model.fetch import model_file


def test_model_names_download_from_hugging_face_and_files_pass_through(tmp_path, monkeypatch):
    import hashlib

    import huggingface_hub

    from formfactory.model import fetch
    from formfactory.model.fetch import model_file

    def download(repo, name, subfolder, **kwargs):
        path = tmp_path / repo / subfolder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"weights")
        return str(path)

    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: hashlib.sha256(b"weights").hexdigest()})
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    released = str(tmp_path / f"lab-cosmo/pet-rho/models/{RELEASED}")
    assert model_file("pet-rho-omol-l") == released
    assert model_file("PET-RHO-OMOL-L:1.0.0") == released
    (tmp_path / "pet-rho-omol-l").touch()
    assert model_file(str(tmp_path / "pet-rho-omol-l")) == str(tmp_path / "pet-rho-omol-l")
    with pytest.raises(
        InputError,
        match=r"^density model m\.pt does not exist and is not a model name "
        r"\(pet-rho-omol-l\)$",
    ):
        model_file("m.pt")


def test_a_model_that_is_not_downloaded_says_to_fetch_it(monkeypatch):
    import huggingface_hub
    from huggingface_hub.errors import LocalEntryNotFoundError

    from formfactory.model.fetch import model_file

    def cache_only(repo, name, subfolder, revision, local_dir, local_files_only):
        assert local_files_only
        raise LocalEntryNotFoundError("not in the cache")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", cache_only)
    with pytest.raises(
        InputError,
        match=r"^density model pet-rho-omol-l is not downloaded yet; run formfactory "
        r"fetch-model pet-rho-omol-l$",
    ):
        model_file("pet-rho-omol-l", download=False)


def test_a_cached_model_is_used_without_network(hub, caplog):
    from formfactory.model.fetch import model_file

    hub.install()
    assert model_file("pet-rho-omol-l") == str(hub.cached)
    assert hub.calls == [True]
    assert caplog.records == []


def test_an_uncached_model_is_downloaded_once_with_one_status_line(hub, caplog):
    from formfactory.model.fetch import model_file

    caplog.set_level("INFO")
    assert model_file("pet-rho-omol-l") == str(hub.cached) == model_file("pet-rho-omol-l")
    assert hub.calls == [True, False, True]
    assert [r.getMessage() for r in caplog.records] == [
        f"downloading density model pet-rho-omol-l (2 MB, {RELEASED}) from "
        f"huggingface.co/lab-cosmo/pet-rho to {hub.cache}; later runs use this copy"
    ]


def test_offline_mode_reads_the_cache_and_does_not_download(hub, monkeypatch):
    from huggingface_hub import constants

    from formfactory.model.fetch import model_file

    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", True)
    with pytest.raises(
        InputError,
        match=r"^density model pet-rho-omol-l is not downloaded yet; run formfactory "
        r"fetch-model pet-rho-omol-l$",
    ):
        model_file("pet-rho-omol-l")
    assert hub.calls == [True]
    hub.install()
    assert model_file("pet-rho-omol-l") == str(hub.cached)


def test_a_download_that_is_not_the_released_file_is_removed(hub, monkeypatch):
    import hashlib

    from formfactory.model import fetch
    from formfactory.model.fetch import model_file

    released = hashlib.sha256(b"weights").hexdigest()
    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: released})
    assert model_file("pet-rho-omol-l") == str(hub.cached)
    hub.cached.unlink()
    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: "0" * 64})
    with pytest.raises(
        InputError, match=rf"is not the released {re.escape(RELEASED)} .* was removed"
    ):
        model_file("pet-rho-omol-l")
    assert not hub.cached.exists()


def test_no_model_says_how_to_choose_one():
    from formfactory.model.fetch import model_file
    from formfactory.model.model import load_density_model

    for call in (model_file, load_density_model):
        with pytest.raises(
            InputError,
            match=r"^no density model given: set the model to a "
            r"name \(pet-rho-omol-l\) or a checkpoint file$",
        ):
            call(None)


@pytest.mark.parametrize(
    "error, reason",
    [
        (
            "RepositoryNotFoundError",
            "the repository huggingface.co/lab-cosmo/pet-rho is not "
            "accessible (it may be private or need a login",
        ),
        (
            "LocalEntryNotFoundError",
            f"cannot download models/{RELEASED} from "
            "huggingface.co/lab-cosmo/pet-rho (no connection to "
            "huggingface.co)",
        ),
    ],
)
def test_a_failed_download_tells_a_closed_repository_from_no_connection(
    hub, monkeypatch, error, reason
):
    from unittest import mock

    import huggingface_hub
    from huggingface_hub import errors

    def refused(repo, name, subfolder, revision, local_dir, local_files_only):
        if local_files_only:
            raise errors.LocalEntryNotFoundError("not in the cache")
        if error == "RepositoryNotFoundError":
            raise errors.RepositoryNotFoundError("401", response=mock.MagicMock())
        raise errors.LocalEntryNotFoundError("check your connection")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refused)
    with pytest.raises(InputError, match=f"^density model pet-rho-omol-l: {re.escape(reason)}"):
        model_file("pet-rho-omol-l")


def test_a_refused_connection_is_the_worded_error(hub, monkeypatch):
    import huggingface_hub

    class ConnectError(Exception):
        """A connection error of the hub's HTTP client, which derives from no built-in one."""

    def refused(*args, **kwargs):
        if kwargs.get("local_files_only"):
            return hub.download(*args, **kwargs)
        raise ConnectError("[Errno 111] Connection refused")

    monkeypatch.setattr(huggingface_hub, "get_hf_file_metadata", refused)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", refused)
    with pytest.raises(
        InputError,
        match=re.escape(
            f"density model pet-rho-omol-l: cannot download models/{RELEASED} from huggingface.co/"
            "lab-cosmo/pet-rho (ConnectError); on a machine with internet run"
        ),
    ):
        model_file("pet-rho-omol-l")


@pytest.mark.parametrize("name, refused", [(RELEASED, True), ("mine.pt", False)])
def test_a_checkpoint_named_as_a_released_one_is_checked_on_every_load(
    tmp_path, monkeypatch, name, refused
):
    import hashlib

    from formfactory.model import fetch

    path = tmp_path / name
    path.write_bytes(b"weights")
    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: hashlib.sha256(b"weights").hexdigest()})
    assert model_file(str(path)) == str(path)
    path.write_bytes(b"other weights")
    if refused:
        with pytest.raises(
            InputError,
            match=rf"is not the released {re.escape(RELEASED)} \(its "
            r"SHA-256 differs\)",
        ):
            model_file(str(path))
        assert path.exists()
    else:
        assert model_file(str(path)) == str(path)


def test_a_cached_model_that_is_not_the_released_file_is_refused(hub, monkeypatch):
    from formfactory.model import fetch

    hub.install()
    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: "0" * 64})
    with pytest.raises(InputError, match=rf"is not the released {re.escape(RELEASED)}"):
        model_file("pet-rho-omol-l")
    assert hub.calls == [True]


def test_a_version_without_a_released_digest_is_refused_before_any_lookup(hub):
    other = re.escape(RELEASED.replace("1.0.0", "1.1.0"))
    with pytest.raises(
        InputError,
        match=rf"^density model pet-rho-omol-l:1\.1\.0: {other} is not "
        r"a released checkpoint, so its SHA-256 cannot be "
        r"checked",
    ):
        model_file("pet-rho-omol-l:1.1.0")
    assert hub.calls == []


def test_a_download_that_is_not_the_released_file_is_downloaded_again(tmp_path, monkeypatch):
    """A cache that relinks a blob it still holds, as Hugging Face's does, downloads afresh."""
    import hashlib
    from types import SimpleNamespace

    import huggingface_hub
    from huggingface_hub import constants
    from huggingface_hub.errors import LocalEntryNotFoundError

    from formfactory.model import fetch

    served = [b"damaged", b"weights"]
    blob = tmp_path / "blobs" / "f47ff6"
    link = tmp_path / "snapshots" / RELEASED

    def download(repo, name, subfolder, revision, local_dir, local_files_only):
        if not link.exists():
            if local_files_only:
                raise LocalEntryNotFoundError("not in the cache")
            if not blob.exists():
                blob.parent.mkdir(exist_ok=True)
                blob.write_bytes(served.pop(0))
            link.parent.mkdir(exist_ok=True)
            link.symlink_to(blob)
        return str(link)

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", download)
    monkeypatch.setattr(
        huggingface_hub, "get_hf_file_metadata", lambda url: SimpleNamespace(size=None)
    )
    monkeypatch.setattr(constants, "HF_HUB_OFFLINE", False)
    monkeypatch.setattr(fetch, "MODEL_SHA256", {RELEASED: hashlib.sha256(b"weights").hexdigest()})
    with pytest.raises(InputError, match=r"its SHA-256 differs\) and was removed"):
        model_file("pet-rho-omol-l")
    assert not link.exists() and not blob.exists()
    assert model_file("pet-rho-omol-l") == str(link)
    assert blob.read_bytes() == b"weights"
