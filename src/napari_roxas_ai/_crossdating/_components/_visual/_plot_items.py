from collections.abc import Callable

import pyqtgraph as pg
from qtpy.QtCore import Qt, Signal

from .._style import (
    AXIS_COLOR,
    AXIS_LINE_COLOR,
    SELECTION_COLOR,
    SELECTION_RGB,
)


class PlainAxis(pg.AxisItem):
    """Axis with plain numbers: no SI prefix and no scientific notation."""

    def __init__(self, orientation: str, whole_numbers: bool = False) -> None:
        super().__init__(orientation)
        self.enableAutoSIPrefix(False)
        self._whole_numbers = whole_numbers
        self.setPen(pg.mkPen(AXIS_LINE_COLOR))
        self.setTextPen(pg.mkPen(AXIS_COLOR))

    def tickStrings(self, values, scale, spacing):
        if self._whole_numbers:
            return [f"{value:.0f}" for value in values]
        return super().tickStrings(values, scale, spacing)


class SeriesDragViewBox(pg.ViewBox):
    """
    View box without panning or zooming of its own; dragging in it calls
    `on_drag(started, finished, years)`, scrolling `on_wheel(year, steps)`
    with the year under the mouse and the wheel steps (positive: up).
    """

    def __init__(
        self,
        on_drag: Callable[[bool, bool, float], None],
        on_wheel: Callable[[float, float], None],
    ) -> None:
        super().__init__(enableMenu=False)
        self._on_drag = on_drag
        self._on_wheel = on_wheel
        self.setMouseEnabled(False, False)
        self.setCursor(Qt.CursorShape.SizeHorCursor)

    def mouseDragEvent(self, ev, axis=None) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            ev.ignore()
            return
        ev.accept()
        start = self.mapSceneToView(ev.buttonDownScenePos()).x()
        year = self.mapSceneToView(ev.scenePos()).x()
        self._on_drag(ev.isStart(), ev.isFinish(), year - start)

    def wheelEvent(self, ev, axis=None) -> None:
        ev.accept()
        year = self.mapSceneToView(ev.scenePos()).x()
        self._on_wheel(year, ev.delta() / 120)


class SelectionWindow(pg.LinearRegionItem):
    """
    A window selecting a range, resized by its edges and moved from inside.
    user_changed and user_finished report the user's changes only.
    """

    user_changed = Signal()
    user_finished = Signal()

    def __init__(self, orientation: str, alpha: int) -> None:
        super().__init__(
            orientation=orientation,
            swapMode="block",
            brush=pg.mkBrush(*SELECTION_RGB, alpha),
            hoverBrush=pg.mkBrush(*SELECTION_RGB, alpha + 30),
            pen=pg.mkPen(SELECTION_COLOR, width=4),
            hoverPen=pg.mkPen(SELECTION_COLOR, width=6),
        )
        resize = (
            Qt.CursorShape.SizeHorCursor
            if orientation == "vertical"
            else Qt.CursorShape.SizeVerCursor
        )
        for edge in self.lines:
            edge.setCursor(resize)
        self.setCursor(Qt.CursorShape.OpenHandCursor)

        self._quiet = False
        self.sigRegionChanged.connect(self._report_change)
        self.sigRegionChangeFinished.connect(self._report_finish)

    def set_region_quietly(self, values: tuple[float, float]) -> None:
        """Move the window without reporting it as the user's change."""
        self._quiet = True
        try:
            self.setRegion(values)
        finally:
            self._quiet = False

    def _report_change(self) -> None:
        if not self._quiet:
            self.user_changed.emit()

    def _report_finish(self) -> None:
        if not self._quiet:
            self.user_finished.emit()

    def mouseDragEvent(self, ev) -> None:
        super().mouseDragEvent(ev)
        if ev.isStart():
            self.setCursor(Qt.CursorShape.ClosedHandCursor)
        if ev.isFinish():
            self.setCursor(Qt.CursorShape.OpenHandCursor)


def fix_ranges(plot: pg.PlotItem) -> None:
    """Make a plot's ranges settable from code only: no mouse, menu or autorange."""
    plot.setMouseEnabled(False, False)
    plot.setMenuEnabled(False)
    plot.hideButtons()
    plot.getViewBox().disableAutoRange()


def series_data(series) -> tuple:
    """The years and values of a series, as floats for plotting."""
    return series.index.to_numpy(dtype=float), series.to_numpy(dtype=float)
