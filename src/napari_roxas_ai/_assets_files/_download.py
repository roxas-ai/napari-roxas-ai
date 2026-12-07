import json
import shutil
import tempfile
import zipfile
from collections.abc import Generator, Iterable
from pathlib import Path

import requests

from napari_roxas_ai._jobs import Message, Progress

from ._registry import ASSET_ID_FILE, Asset

MB = 1024 * 1024
CHUNK_SIZE = 5 * MB

# Setting holding the URL the archives are downloaded from
DOWNLOAD_URL_SETTING = "assets.download_url"


def download_assets(assets: Iterable[Asset], update: bool = False):
    """
    Job operation: download and install the given assets that are missing,
    and with ``update`` also those whose archive changed on the server.

    Each asset ends up installed or with a warning saying why not (e.g. the
    server is not reachable, or the archive lacks a required file: an
    archive already installed is then not downloaded again). An archive is
    downloaded to a temporary directory and only installed once complete,
    so a cancelled or failed download leaves nothing behind.
    """
    assets = list(assets)
    installed = False
    for asset in assets:
        if asset.is_available() and not update:
            continue  # E.g. downloaded for an earlier request
        installed |= yield from _download_asset(asset)
    if update and not installed and all(a.is_available() for a in assets):
        yield Message("All ROXAS AI assets are up to date.")


def _download_asset(asset: Asset) -> Generator[Progress | Message, None, bool]:
    """Download and install one asset. Returns whether it was installed."""
    label = asset.label.lower()
    url = _url(asset)
    if not url:
        yield _warning(f"Could not download the {label}: no download URL is set.")
        return False
    try:
        with requests.get(url, stream=True, timeout=30) as response:
            if response.status_code == 404:
                yield _warning(
                    f"Could not download the {label}: {url} was not found."
                )
                return False
            response.raise_for_status()
            # Identifies the archive, to not download it again
            source = response.headers.get("ETag") or url
            if asset.archive_installed(source):
                if asset.missing():
                    yield _not_in_archive(asset)
                return False
            with tempfile.TemporaryDirectory() as temp_dir:
                archive = Path(temp_dir) / asset.archive
                total = yield from _save(response, archive, label)
                yield Progress(total, total, f"Installing {label}...")
                _install(archive, asset, source)
    except requests.RequestException as e:
        yield _warning(f"Could not download the {label} ({e}).")
        return False
    if asset.missing():
        yield _not_in_archive(asset)
    return True


def _url(asset: Asset) -> str:
    """The URL of the asset's archive, "" if none is set."""
    from napari_roxas_ai import __version__
    from napari_roxas_ai._settings import SettingsManager

    template = (SettingsManager().get(DOWNLOAD_URL_SETTING) or "").strip()
    return template.replace("{version}", __version__).replace(
        "{archive}", asset.archive
    )


def _warning(text: str) -> Message:
    return Message(text, level="warning")


def _not_in_archive(asset: Asset) -> Message:
    return _warning(
        f"The downloaded {asset.archive} does not contain "
        f"{', '.join(asset.missing())} ({asset.label.lower()})."
    )


def _save(
    response: requests.Response, target: Path, label: str
) -> Generator[Progress, None, int]:
    """
    Write the body of ``response`` to ``target``, reporting progress.
    Returns its size if the server told it (Content-Length), else 0.
    """
    total = int(response.headers.get("Content-Length") or 0)
    size = f"/{total / MB:.1f}" if total else ""
    done = 0
    with open(target, "wb") as file:
        for chunk in response.iter_content(CHUNK_SIZE):
            file.write(chunk)
            done += len(chunk)
            yield Progress(
                done,
                total,
                f"Downloading {label} ({done / MB:.1f}{size} MB)",
            )
    return total


def _install(archive: Path, asset: Asset, source: str) -> None:
    """
    Make the asset's directory hold the content of the zip ``archive``:
    its files replace those of the archive installed before, also removing
    the files that one had and this one does not (e.g. a model dropped from
    it). Files added by the user are kept.

    The archive's content is in a root folder named like it (e.g.
    ``rings_models/``): other entries (e.g. macOS's ``__MACOSX``) and hidden
    files are not installed. Without that folder, nothing is changed.
    """
    extracted = archive.parent / "extracted"
    with zipfile.ZipFile(archive) as zf:
        zf.extractall(extracted)
    root = extracted / asset.archive
    if not root.is_dir():
        return  # Reported by the caller as missing the required files
    contains = sorted(
        path.relative_to(root).as_posix()
        for path in root.rglob("*")
        if path.is_file()
        and not any(p.startswith(".") for p in path.relative_to(root).parts)
    )

    directory = asset.directory.resolve()
    for name in set(asset.installed_contents()) - set(contains):
        old = (directory / name).resolve()
        if old.is_relative_to(directory) and old.is_file():
            old.unlink()
            _remove_empty_folders(old.parent, directory)

    for name in contains:
        target = directory / name
        target.parent.mkdir(parents=True, exist_ok=True)
        if target.is_file():
            target.unlink()
        shutil.move(str(root / name), str(target))
    (directory / ASSET_ID_FILE).write_text(
        json.dumps({"source": source, "contains": contains})
    )


def _remove_empty_folders(folder: Path, directory: Path) -> None:
    """Remove ``folder`` and its parents up to ``directory`` while empty."""
    while folder != directory and folder.is_dir() and not any(folder.iterdir()):
        folder.rmdir()
        folder = folder.parent
