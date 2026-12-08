"""
Missing assets (models, sample data) are downloaded from the GitHub releases.
"""

import dataclasses
import io
import zipfile

import pytest
import requests

from napari_roxas_ai._assets_files import (
    Asset,
    _download,
    _manager,
    ensure_file,
    request_assets,
    update_assets,
    wait_for_assets,
)
from napari_roxas_ai._assets_files._download import download_assets
from napari_roxas_ai._assets_files._registry import latest_match, matches
from napari_roxas_ai._jobs import Job, JobStatus, run_job_sync


def zip_archive(files: dict, root: str = "archive") -> bytes:
    """A zip archive with a root folder, as published in the releases."""
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w") as zf:
        for name, content in files.items():
            zf.writestr(f"{root}/{name}", content)
    return buffer.getvalue()


class _Response:
    def __init__(self, status_code=200, content=b"", etag=None, on_read=None):
        self.status_code = status_code
        self._content = content
        self._on_read = on_read
        self.headers = {"Content-Length": str(len(content))}
        if etag is not None:
            self.headers["ETag"] = etag

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(f"{self.status_code}")

    def iter_content(self, chunk_size=1):
        if self._on_read is not None:
            self._on_read()
        # Small chunks, so that a download can be cancelled half way
        for start in range(0, len(self._content), 1024):
            yield self._content[start : start + 1024]

    def __enter__(self):
        return self

    def __exit__(self, *args):
        return False


GITHUB = "https://fake-asset-server.test/releases"


class FakeGitHub:
    """
    A fake server with releases like GitHub's, served from memory at their
    download links (releases/download/<tag>/<archive>.zip). The tests'
    settings download from it (see ``settings``).

    ``publish(tag, archive, files)`` adds an archive to a release.
    ``downloads`` lists the archives
    downloaded (whose content was read); ``offline = True`` makes every
    request fail.
    """

    def __init__(self):
        self.releases: dict[str, dict[str, tuple[str, bytes]]] = {}
        self.downloads: list[str] = []
        self.offline = False
        self._published = 0

    def publish(self, tag: str, archive: str, files: dict) -> None:
        self._published += 1
        content = zip_archive(files, root=archive)
        etag = f'"{self._published}"'
        self.releases.setdefault(tag, {})[archive] = (etag, content)

    def get(self, url, **kwargs):
        if self.offline:
            raise requests.ConnectionError("offline")
        path = url.removeprefix(f"{GITHUB}/")
        if not (path.startswith("download/") and path.endswith(".zip")):
            return _Response(status_code=404)
        tag, archive = path.removeprefix("download/").removesuffix(".zip").split("/", 1)
        published = self.releases.get(tag, {}).get(archive)
        if published is None:
            return _Response(status_code=404)
        etag, content = published
        return _Response(
            content=content,
            etag=etag,
            on_read=lambda: self.downloads.append(archive),
        )


@pytest.fixture(autouse=True)
def settings(tmp_path, monkeypatch):
    """An isolated settings.json downloading from the fake server."""
    import copy
    import json

    from napari_roxas_ai._settings import SettingsManager
    from napari_roxas_ai._settings._settings_manager import DEFAULT_SETTINGS

    defaults = copy.deepcopy(DEFAULT_SETTINGS)
    defaults["assets"]["download_url"] = (
        f"{GITHUB}/download/v{{version}}/{{archive}}.zip"
    )
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(defaults), encoding="utf-8")
    monkeypatch.setattr(SettingsManager, "_instance", None)
    monkeypatch.setattr(SettingsManager, "_settings_file", path)
    return SettingsManager()


@pytest.fixture
def fake_github(monkeypatch):
    from napari_roxas_ai._assets_files import _download

    github = FakeGitHub()
    monkeypatch.setattr(_download.requests, "get", github.get)
    return github


@pytest.fixture
def installed_tag():
    """The release tag matching the installed plugin version."""
    from napari_roxas_ai import __version__

    return f"v{__version__}"


@pytest.fixture
def asset(tmp_path):
    return Asset(
        label="Ring models",
        archive="rings_models",
        directory=tmp_path / "_rings",
        required=("old_model.pth", "new_model.pt"),
    )


RELEASE_FILES = {"old_model.pth": b"release weights", "new_model.pt": b"new"}


def _ensure(asset) -> bool:
    """Whether the asset is available once request_assets is done."""
    results = []
    request_assets([asset], results.append)
    (available,) = results
    return available


def test_missing_assets_come_from_the_installed_version_release(
    asset, sync_runner, fake_github, installed_tag
):
    fake_github.publish(installed_tag, asset.archive, RELEASE_FILES)
    fake_github.publish("v99.0.0", asset.archive, {"old_model.pth": b"newer"})

    assert _ensure(asset) is True
    assert (
        asset.directory / "old_model.pth"
    ).read_bytes() == b"release weights"


def test_an_archive_missing_on_the_server_is_reported(
    asset, sync_runner, fake_github, warnings
):
    fake_github.publish("v99.0.0", asset.archive, RELEASE_FILES)

    assert _ensure(asset) is False
    assert len(warnings) == 1 and "was not found" in warnings[0]


def test_present_assets_are_not_downloaded(asset, sync_runner, fake_github):
    asset.directory.mkdir()
    for name in asset.required:
        (asset.directory / name).write_bytes(b"weights")
    fake_github.offline = True  # Any request would fail

    assert _ensure(asset) is True


def test_existing_installation_is_completed(
    asset, sync_runner, fake_github, installed_tag
):
    asset.directory.mkdir()
    (asset.directory / "old_model.pth").write_bytes(b"old weights")
    # Archive left behind by a failed download of version 0.2.0
    (asset.directory / f"{asset.archive}.zip").write_bytes(b"stale archive")
    fake_github.publish(installed_tag, asset.archive, RELEASE_FILES)

    assert _ensure(asset) is True
    assert (
        asset.directory / "old_model.pth"
    ).read_bytes() == b"release weights"
    assert not (asset.directory / f"{asset.archive}.zip").exists()


def test_release_lacking_a_required_file_is_downloaded_only_once(
    asset, sync_runner, fake_github, installed_tag, warnings
):
    fake_github.publish(
        installed_tag, asset.archive, {"old_model.pth": b"weights"}
    )

    # Each attempt tells which file the release lacks
    assert _ensure(asset) is False
    assert len(warnings) == 1 and "new_model.pt" in warnings[0]
    assert _ensure(asset) is False
    assert len(warnings) == 2 and "new_model.pt" in warnings[1]
    assert fake_github.downloads == [asset.archive]
    # What the release has is installed and usable
    assert (asset.directory / "old_model.pth").exists()


def test_a_deleted_file_is_downloaded_again(
    asset, sync_runner, fake_github, installed_tag
):
    fake_github.publish(installed_tag, asset.archive, RELEASE_FILES)
    assert _ensure(asset) is True

    # The archive is unchanged, but it does contain the deleted file
    (asset.directory / "new_model.pt").unlink()

    assert _ensure(asset) is True
    assert fake_github.downloads == [asset.archive, asset.archive]


def test_offline_keeps_the_files_present(asset, sync_runner, fake_github):
    asset.directory.mkdir()
    (asset.directory / "old_model.pth").write_bytes(b"weights")
    fake_github.offline = True

    assert _ensure(asset) is False
    assert (asset.directory / "old_model.pth").read_bytes() == b"weights"


def test_offline_without_files_reports_unavailable(
    asset, sync_runner, fake_github
):
    fake_github.offline = True

    assert _ensure(asset) is False


def test_cancelled_download_leaves_nothing_behind(
    asset, fake_github, installed_tag
):
    # Large enough to be downloaded in several chunks
    fake_github.publish(
        installed_tag,
        asset.archive,
        {**RELEASE_FILES, "big.bin": bytes(range(256)) * 64},
    )
    asset.directory.mkdir()
    (asset.directory / "old_model.pth").write_bytes(b"old weights")

    events = []
    outcome = run_job_sync(
        Job("download", download_assets, args=([asset],)),
        on_event=events.append,
        should_cancel=lambda: bool(events),
    )

    assert outcome.status is JobStatus.CANCELLED
    assert [p.name for p in asset.directory.iterdir()] == ["old_model.pth"]
    assert (asset.directory / "old_model.pth").read_bytes() == b"old weights"


def test_requests_during_a_download_are_answered_once_their_assets_are(
    asset, tmp_path, sync_runner, fake_github, installed_tag, monkeypatch
):
    other = dataclasses.replace(
        asset,
        label="Sample data",
        archive="sample",
        directory=tmp_path / "sample",
        required=("scan.jpg",),
    )
    fake_github.publish(installed_tag, asset.archive, RELEASE_FILES)
    fake_github.publish(installed_tag, other.archive, {"scan.jpg": b"scan"})
    events = []

    # While the first asset downloads, the second one and the first one
    # again are requested
    get = fake_github.get

    def get_and_request(url, **kwargs):
        if url.endswith(".zip"):
            events.append(f"download {url.rsplit('/', 1)[-1].removesuffix('.zip')}")
            if len(events) == 1:
                request_assets([other], lambda ok: events.append(("2", ok)))
                request_assets([asset], lambda ok: events.append(("3", ok)))
        return get(url, **kwargs)

    monkeypatch.setattr(_download.requests, "get", get_and_request)
    request_assets([asset], lambda ok: events.append(("1", ok)))

    assert events == [
        f"download {asset.archive}",
        ("1", True),
        f"download {other.archive}",
        ("2", True),
        ("3", True),
    ]


@pytest.fixture
def warnings(monkeypatch):
    """The warnings shown by jobs."""
    from napari_roxas_ai._job_runner import _runner

    shown = []
    monkeypatch.setattr(_runner, "show_warning", shown.append)
    return shown


@pytest.fixture
def infos(monkeypatch):
    """The infos shown by jobs."""
    from napari_roxas_ai._job_runner import _runner

    shown = []
    monkeypatch.setattr(_runner, "show_info", shown.append)
    return shown


@pytest.fixture
def only(asset, monkeypatch):
    """Make ``asset`` the only asset, e.g. for the menu command."""
    monkeypatch.setattr(_manager, "ALL_ASSETS", (asset,))
    return asset


def test_menu_downloads_an_unchanged_archive_only_once(
    only, sync_runner, fake_github, installed_tag, infos
):
    fake_github.publish(installed_tag, only.archive, RELEASE_FILES)

    update_assets()
    update_assets()

    assert only.is_available()
    assert fake_github.downloads == [only.archive]
    assert infos[-1] == "All ROXAS AI assets are up to date."


def test_menu_updates_a_changed_archive_to_exactly_its_files(
    only, sync_runner, fake_github, installed_tag
):
    fake_github.publish(
        installed_tag, only.archive, {**RELEASE_FILES, "dropped.pth": b"x"}
    )
    update_assets()
    (only.directory / "mine.pth").write_bytes(b"added by the user")

    # The archive is replaced on the server, without dropped.pth
    fake_github.publish(
        installed_tag,
        only.archive,
        {"old_model.pth": b"retrained", "new_model.pt": b"new"},
    )
    update_assets()

    assert (only.directory / "old_model.pth").read_bytes() == b"retrained"
    assert not (only.directory / "dropped.pth").exists()
    assert (only.directory / "mine.pth").exists()


def test_another_download_url_installs_its_archive_also_an_older_one(
    asset, sync_runner, fake_github, installed_tag, settings, monkeypatch
):
    versioned = dataclasses.replace(asset, required=("model.pth",))
    monkeypatch.setattr(_manager, "ALL_ASSETS", (versioned,))
    fake_github.publish("v0.1.0", asset.archive, {"model_v1.pth": b"old"})
    fake_github.publish(installed_tag, asset.archive, {"model_v3.pth": b"new"})
    update_assets()
    assert versioned.missing() == []
    assert (versioned.directory / "model_v3.pth").exists()

    settings.set(
        "assets.download_url", f"{GITHUB}/download/v0.1.0/{{archive}}.zip"
    )
    update_assets()

    assert (versioned.directory / "model_v1.pth").exists()
    assert not (versioned.directory / "model_v3.pth").exists()


@pytest.fixture
def requested(asset, monkeypatch):
    """The assets ensure_file requests, with `asset` as the only asset."""
    requests_made = []
    monkeypatch.setattr(_manager, "ALL_ASSETS", [asset])
    monkeypatch.setattr(_manager, "request_assets", requests_made.append)
    return requests_made


def test_ensure_file_is_true_for_a_present_file(asset, requested):
    asset.directory.mkdir()
    (asset.directory / "old_model.pth").write_bytes(b"weights")

    assert ensure_file(asset.directory / "old_model.pth") is True
    assert requested == []


def test_ensure_file_downloads_a_missing_asset_but_does_not_wait(
    asset, requested
):
    assert ensure_file(asset.directory / "old_model.pth") is False
    assert requested == [[asset]]


def test_wait_for_present_assets_returns_without_requesting(asset, requested):
    asset.directory.mkdir()
    for name in asset.required:
        (asset.directory / name).write_bytes(b"weights")

    assert wait_for_assets([asset]) is True
    assert requested == []


def test_only_the_root_folder_named_like_the_archive_is_installed(
    asset, tmp_path
):
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        for name, content in RELEASE_FILES.items():
            zf.writestr(f"rings_models/{name}", content)
        zf.writestr("rings_models/.DS_Store", b"finder")
        zf.writestr("__MACOSX/rings_models/._old_model.pth", b"resource fork")
        zf.writestr("README.txt", b"any other entry")

    _download._install(archive, asset, "source")

    assert sorted(p.name for p in asset.directory.iterdir()) == sorted(
        [*RELEASE_FILES, ".asset_id"]
    )
    assert sorted(asset.installed_contents()) == sorted(RELEASE_FILES)


def test_an_archive_without_its_root_folder_changes_nothing(asset, tmp_path):
    asset.directory.mkdir()
    (asset.directory / "old_model.pth").write_bytes(b"weights")
    archive = tmp_path / "archive.zip"
    with zipfile.ZipFile(archive, "w") as zf:
        zf.writestr("other_name/old_model.pth", b"new weights")

    _download._install(archive, asset, "source")

    assert [p.name for p in asset.directory.iterdir()] == ["old_model.pth"]
    assert (asset.directory / "old_model.pth").read_bytes() == b"weights"


def test_ensure_file_outside_the_assets_is_false(asset, requested, tmp_path):
    assert ensure_file(tmp_path / "elsewhere.pth") is False
    assert requested == []


def test_download_url_from_the_settings_is_used(
    asset, sync_runner, fake_github, installed_tag, settings, monkeypatch
):
    mirror = zip_archive(RELEASE_FILES, root="rings_models")
    urls = []

    def get(url, **kwargs):
        urls.append(url)
        if url.startswith("https://mirror.example.org/"):
            return _Response(content=mirror)
        return fake_github.get(url, **kwargs)

    monkeypatch.setattr(_download.requests, "get", get)
    settings.set(
        "assets.download_url", "https://mirror.example.org/{version}/{archive}"
    )

    assert _ensure(asset) is True
    from napari_roxas_ai import __version__

    assert urls == [f"https://mirror.example.org/{__version__}/{asset.archive}"]


def test_versioned_names_match_their_name():
    spec = "model.pth"
    assert matches(spec, "model.pth")
    assert matches(spec, "model_v2.pth")
    assert matches(spec, "model_v1.0.pth")
    assert not matches(spec, "model_iterative_v1.pth")
    assert not matches(spec, "model_iterative.pth")
    assert not matches(spec, "model_vX.pth")
    assert not matches(spec, "model.v1.pth")
    assert not matches(spec, "model_v2.pt")
    assert matches("data/scan.jpg", "data/scan.jpg")
    assert not matches("data/scan.jpg", "scan.jpg")


def test_the_highest_version_is_selected():
    names = ["other_v99.pth", "model_v2.1.pth", "model_v10.0.pth", "model.pth"]
    assert latest_match("model.pth", names) == "model_v10.0.pth"
    assert latest_match("model.pth", ["model.pth", "model_v0.1.pth"]) == (
        "model_v0.1.pth"
    )
    assert latest_match("model.pt", names) is None
