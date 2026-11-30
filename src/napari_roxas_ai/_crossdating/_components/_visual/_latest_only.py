from collections.abc import Callable

from qtpy.QtCore import QObject, QTimer


class LatestOnly(QObject):
    """
    Runs handlers once the queued events are processed, with the latest
    arguments per key, so a plot updates once per batch of mouse moves.
    """

    def __init__(self, parent: QObject) -> None:
        super().__init__(parent)
        self._pending: dict[str, tuple[Callable, tuple]] = {}
        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(0)
        self._timer.timeout.connect(self._run)

    def later(self, key: str, handler: Callable, *args) -> None:
        """Run `handler(*args)` soon, replacing what is pending for `key`."""
        self._pending[key] = (handler, args)
        self._timer.start()

    def _run(self) -> None:
        pending, self._pending = self._pending, {}
        for handler, args in pending.values():
            handler(*args)
