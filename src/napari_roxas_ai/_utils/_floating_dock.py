from collections.abc import Callable
from typing import Any

from qtpy.QtCore import QEvent, QObject, QRect, QSize, Qt, QTimer
from qtpy.QtGui import QColor, QPainter, QPalette, QPen
from qtpy.QtWidgets import QApplication, QDockWidget, QSizeGrip, QWidget

# Where a popup goes, given the available area of napari's screen and the
# popup's size hint
Geometry = Callable[[QRect, QSize], QRect]


def maximized_geometry(available: QRect, size_hint: QSize) -> QRect:
    """Nearly the whole screen, with a margin of 100 px on all sides."""
    margin = 100
    return QRect(
        available.left() + margin,
        available.top() + margin,
        max(400, available.width() - 2 * margin),
        max(300, available.height() - 2 * margin),
    )


def column_geometry(available: QRect, size_hint: QSize) -> QRect:
    """
    A centered column as tall as the screen less 100 px, wide enough to read
    its content (at least 600 px).
    """
    height = max(200, available.height() - 100)
    width = min(max(600, size_hint.width()), available.width() - 50)
    return QRect(
        available.left() + (available.width() - width) // 2,
        available.top() + (available.height() - height) // 2,
        width,
        height,
    )


class SizeGrip(QSizeGrip):
    """A visible size grip, kept in its parent's bottom-right corner."""

    SIZE = 18

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setCursor(Qt.CursorShape.SizeFDiagCursor)
        self.setFixedSize(self.SIZE, self.SIZE)
        parent.installEventFilter(self)
        self._move_to_corner()
        # Not shown with its parent if that is shown already
        self.show()

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() in (QEvent.Type.Resize, QEvent.Type.Show):
            self._move_to_corner()
        return False

    def _move_to_corner(self) -> None:
        parent = self.parentWidget()
        self.move(parent.width() - self.SIZE, parent.height() - self.SIZE)
        self.raise_()

    def paintEvent(self, event: Any) -> None:
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        # The theme's text colour, over a faint shadow
        line_color = QColor(
            self.palette().color(QPalette.ColorRole.WindowText)
        )
        line_color.setAlpha(180 if self.underMouse() else 130)
        shadow_color = QColor(0, 0, 0, 80)
        w, h = self.width(), self.height()
        for offset in (4, 8, 12):
            for color, shift in ((shadow_color, 0), (line_color, 1)):
                painter.setPen(
                    QPen(
                        color,
                        1.2,
                        Qt.PenStyle.SolidLine,
                        Qt.PenCapStyle.RoundCap,
                    )
                )
                painter.drawLine(
                    w - offset - shift,
                    h - 1 - shift,
                    w - 1 - shift,
                    h - offset - shift,
                )


def make_popup(
    dock: QDockWidget, geometry: Geometry = maximized_geometry
) -> None:
    """Make a napari dock a floating popup that can't be docked."""
    dock.setFloating(True)
    # Only closable: moving or floating it would let it dock (it still moves
    # as a window). The title bar with the dock button is made on floating.
    dock.setFeatures(QDockWidget.DockWidgetFeature.DockWidgetClosable)
    dock.title.float_button.hide()

    # A floating dock stays a child of napari's window, which is on the screen
    screen = dock.parentWidget().screen() or QApplication.primaryScreen()
    dock.setGeometry(geometry(screen.availableGeometry(), dock.sizeHint()))
    SizeGrip(dock)
    show_popup(dock)


def make_own_dock_popup(
    widget: Any, geometry: Geometry = maximized_geometry
) -> None:
    """Make the dock holding `widget` a popup once napari has put it in one."""

    def make() -> None:
        try:
            dock = getattr(widget, "native", widget).parentWidget()
            while dock is not None and not isinstance(dock, QDockWidget):
                dock = dock.parentWidget()
        except RuntimeError:
            return  # deleted before it was put in a dock
        if dock is not None:
            make_popup(dock, geometry)

    QTimer.singleShot(0, make)


def show_popup(dock: QWidget) -> None:
    """Show a popup again, in front of everything."""
    dock.show()
    dock.raise_()
    dock.activateWindow()
