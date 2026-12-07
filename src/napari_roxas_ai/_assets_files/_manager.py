import threading
from collections.abc import Callable, Iterable
from pathlib import Path

import napari
from napari.utils.notifications import show_warning
from psygnal import SignalInstance

from napari_roxas_ai._job_runner import get_runner
from napari_roxas_ai._jobs import Job, JobTag, Partial

from ._dialog import AssetsDownloadDialog
from ._download import download_assets
from ._registry import ALL_ASSETS, Asset

# Emitted after each download job, whatever its outcome, so that widgets
# listing assets can refresh their choices
assets_updated = SignalInstance()


def request_assets(
    assets: Iterable[Asset],
    on_done: Callable[[bool], None] | None = None,
    update: bool = False,
) -> None:
    """
    Download the given assets that are missing, in the background: returns
    right away, see `wait_for_assets` to wait for them.

    There is at most one download job, shown in a modal "Downloading assets"
    dialog that can cancel it. A request made while it runs is added to its
    queue, and answered once its own assets are processed.

    Args:
        assets: The assets needed.
        on_done: Called (in the GUI thread) with whether all assets are
            available, right away if they are already. Each asset that is
            not got a warning saying why, unless the download was cancelled.
        update: Also check the assets present: those whose archive changed
            on the server are downloaded again.
    """
    global _download_job
    request = _Request(list(assets), on_done, update)
    _remove_stale_archives(request.assets)
    if not update and all(asset.is_available() for asset in request.assets):
        request.answer()
        return
    if _download_job is not None and _download_job.add(request):
        return

    _download_job = _DownloadJob(request)
    handle = get_runner().submit(
        Job(
            "Downloading assets",
            _download_job.run,
            tags={JobTag.ASSETS_DOWNLOAD},
        ),
        on_partial=_Request.answer,
        on_finished=_download_job.finished,
    )
    if handle.is_running:
        # Kept alive by the handle until the job is finished
        AssetsDownloadDialog(handle, parent=_main_window()).open()


def update_assets() -> None:
    """
    Menu command (File > IO Utilities): download every missing asset (e.g.
    after a download failed or was cancelled) and update those whose archive
    changed on the server (e.g. new models, or another download URL).
    """
    request_assets(ALL_ASSETS, update=True)


def wait_for_assets(assets: Iterable[Asset]) -> bool:
    """
    Download the given assets that are missing and wait for them; returns
    whether they are all available.

    Only for callers that must return them, e.g. napari's sample data hook.
    Waits in a local event loop of the GUI thread, so napari is still drawn
    and the download can be cancelled. Needs a running Qt application.
    """
    assets = list(assets)
    if all(asset.is_available() for asset in assets):
        return True

    from qtpy.QtCore import QEventLoop

    waiting = QEventLoop()
    available = None

    def done(ok: bool) -> None:
        nonlocal available
        available = ok
        waiting.quit()

    request_assets(assets, done)
    if available is None:  # Still downloading
        waiting.exec()
    return available


def ensure_file(path: str | Path) -> bool:
    """
    Whether a file needed right now is present, e.g. the selected model.

    If it is missing from an asset that can be downloaded, the download is
    started (see `request_assets`) and False is returned anyway: the caller
    stops and can be run again once the download is done.
    """
    path = Path(path)
    if path.is_file():
        return True
    asset = next(
        (a for a in ALL_ASSETS if path.is_relative_to(a.directory)), None
    )
    if asset is not None and not asset.is_available():
        request_assets([asset])
    else:
        show_warning(f"{path.name} is missing.")
    return False


class _Request:
    """One call of request_assets."""

    def __init__(
        self, assets: list[Asset], on_done: Callable | None, update: bool
    ):
        self.assets = assets
        self.update = update
        self._on_done = on_done
        self._answered = False

    def answer(self) -> None:
        """Call on_done with whether the assets are available (only once)."""
        if self._answered:
            return
        self._answered = True
        if self._on_done is not None:
            self._on_done(all(asset.is_available() for asset in self.assets))


class _DownloadJob:
    """
    The requests of a download job, processed in order until none are left.

    Requests are added in the GUI thread while the job takes them in its
    worker thread. Once it took its last one (or stopped), it is closed:
    nothing can be added anymore and the next request starts a new job.
    """

    def __init__(self, first_request: _Request):
        self._lock = threading.Lock()
        self._queue = [first_request]
        self._closed = False
        self._requests = [first_request]  # Only used in the GUI thread

    def add(self, request: _Request) -> bool:
        """Queue ``request``; False if the job is closed."""
        with self._lock:
            if self._closed:
                return False
            self._queue.append(request)
        self._requests.append(request)
        return True

    def run(self):
        """Job operation."""
        try:
            while (request := self._next()) is not None:
                yield from download_assets(request.assets, request.update)
                yield Partial(request)  # Answered in the GUI thread
        finally:
            # Also when cancelled or failed
            with self._lock:
                self._closed = True

    def finished(self, _handle) -> None:
        assets_updated.emit()
        # The requests not processed because the job was cancelled or failed
        for request in self._requests:
            request.answer()

    def _next(self) -> _Request | None:
        with self._lock:
            if not self._queue:
                self._closed = True
                return None
            return self._queue.pop(0)


_download_job: _DownloadJob | None = None


def _remove_stale_archives(assets: list[Asset]) -> None:
    """Remove an archive left behind by a failed download of version 0.2.0."""
    for asset in assets:
        stale = asset.directory / f"{asset.archive}.zip"
        if stale.is_file():
            stale.unlink()


def _main_window():
    """The napari window, the parent of the dialog (None without viewer)."""
    viewer = napari.current_viewer()
    return viewer.window._qt_window if viewer is not None else None
