from typing import TYPE_CHECKING

from qtpy.QtCore import QEvent, QObject, Qt
from qtpy.QtWidgets import QApplication, QDockWidget, QWidget

if TYPE_CHECKING:
    from ._timeline import CrossdatingTimeline


class SeriesArrowKeys(QObject):
    """
    The left and right arrow keys shift the timeline's sample series by a
    year anywhere in the window of `scope`, replacing their usual use there.
    """

    def __init__(
        self, scope: QWidget, timeline: "CrossdatingTimeline"
    ) -> None:
        # A child of `scope`: deleted with it, which also removes the filter
        # from the application
        super().__init__(scope)
        self._scope = scope
        self._timeline = timeline
        QApplication.instance().installEventFilter(self)

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        kind = event.type()
        if kind not in (QEvent.Type.ShortcutOverride, QEvent.Type.KeyPress):
            return False
        if event.key() not in (Qt.Key.Key_Left, Qt.Key.Key_Right):
            return False
        if not self._in_window(watched):
            return False
        if kind == QEvent.Type.ShortcutOverride:
            # Delivered as a key press instead of triggering a shortcut
            event.accept()
            return True
        self._timeline.nudge_offset(
            -1 if event.key() == Qt.Key.Key_Left else 1
        )
        return True

    def _in_window(self, watched: QObject) -> bool:
        """
        Whether `watched` is in the scope's window: the scope, or the popup
        holding it.
        """
        if not isinstance(watched, QWidget):
            return False
        if watched is self._scope or self._scope.isAncestorOf(watched):
            return True
        window = self._scope.window()
        return isinstance(window, QDockWidget) and (
            watched is window or window.isAncestorOf(watched)
        )
