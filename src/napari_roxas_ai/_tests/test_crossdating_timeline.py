import os
import time

import numpy as np
import pandas as pd
import pytest
from qtpy.QtCore import QEvent, QPointF, Qt
from qtpy.QtGui import QMouseEvent
from qtpy.QtWidgets import QApplication, QRadioButton, QVBoxLayout, QWidget

from napari_roxas_ai._crossdating._components._visual import (
    CrossdatingTimeline,
    SeriesArrowKeys,
)


# Synthetic mouse drags don't reach pyqtgraph on the headless GitHub runners
# (Xvfb), so these tests only run locally
needs_real_mouse = pytest.mark.skipif(
    bool(os.environ.get("CI")),
    reason="synthetic mouse drags don't reach pyqtgraph on headless CI runners",
)


def _sample(values=None) -> pd.Series:
    """A 10-ring sample series, 1991-2000."""
    values = [10.0] * 10 if values is None else values
    return pd.Series(values, index=np.arange(1991, 2001), dtype=float)


def _with_series(widget: CrossdatingTimeline) -> CrossdatingTimeline:
    """The sample 1991-2000 against a 1900-2099 reference."""
    years = np.arange(1900, 2100)
    widget.set_series(
        pd.Series(10.0, index=years), pd.Series(10.0, index=years), _sample()
    )
    return widget


@pytest.fixture
def timeline(qtbot):
    """A shown timeline: the sample 1991-2000 against a 1900-2099 reference."""
    widget = _with_series(CrossdatingTimeline())
    qtbot.addWidget(widget)
    # Shown, so that the mouse can be dragged across it
    widget.resize(1200, 600)
    widget.show()
    qtbot.waitExposed(widget)
    return widget


def _drag(timeline, plot, from_year, to_year):
    """Drag the mouse with the left button across `plot` between two years."""
    view = plot.getViewBox()
    viewport = timeline.viewport()
    y = sum(view.viewRange()[1]) / 2

    def at(year):
        return QPointF(
            timeline.mapFromScene(view.mapViewToScene(QPointF(year, y)))
        )

    def send(kind, position, button, buttons):
        global_position = QPointF(viewport.mapToGlobal(position.toPoint()))
        QApplication.sendEvent(
            viewport,
            QMouseEvent(
                kind,
                position,
                global_position,
                button,
                buttons,
                Qt.KeyboardModifier.NoModifier,
            ),
        )
        # The plot follows the mouse once the queued events are processed
        QApplication.processEvents()

    left = Qt.MouseButton.LeftButton
    start, end = at(from_year), at(to_year)
    send(QEvent.Type.MouseButtonPress, start, left, left)
    steps = 5
    for step in range(1, steps + 1):
        # pyqtgraph skips mouse moves coming faster than 100 per second
        time.sleep(0.02)
        send(
            QEvent.Type.MouseMove,
            start + (end - start) * step / steps,
            Qt.MouseButton.NoButton,
            left,
        )
    send(QEvent.Type.MouseButtonRelease, end, left, Qt.MouseButton.NoButton)
    QApplication.processEvents()


def _shown_years(timeline):
    return tuple(round(v) for v in timeline.shown_years)


def _sample_years(timeline):
    years = timeline.sample_years
    return int(years.min()), int(years.max())


def test_shows_the_sample_with_a_margin(timeline):
    assert _shown_years(timeline) == (1981, 2010)
    assert timeline.x_window == (1981, 2010)
    assert _sample_years(timeline) == (1991, 2000)


@needs_real_mouse
def test_dragging_the_plot_shifts_the_series(timeline):
    offsets = []
    timeline.offset_changed.connect(offsets.append)

    # The whole detail view is the handle: grab it anywhere
    _drag(timeline, timeline.detail, 1985, 1990)

    assert _sample_years(timeline) == (1996, 2005)
    assert _shown_years(timeline) == (1981, 2010)
    assert timeline.offset == 5
    assert offsets[-1] == 5


@needs_real_mouse
def test_series_cannot_be_dragged_out_of_view(timeline):
    _drag(timeline, timeline.detail, 1985, 2025)
    assert _sample_years(timeline) == (2001, 2010)


@needs_real_mouse
def test_widening_the_timeline_window(timeline):
    """Dragging the window's right edge shows more years, the series can follow."""
    _drag(timeline, timeline.overview, 2010, 2050)
    assert _shown_years(timeline) == (1981, 2050)
    assert _sample_years(timeline) == (1991, 2000)

    _drag(timeline, timeline.detail, 1995, 2035)
    assert _sample_years(timeline) == (2031, 2040)


@needs_real_mouse
def test_moving_the_timeline_window(timeline):
    """Dragging inside the window moves it and keeps its width."""
    _drag(timeline, timeline.overview, 1995, 2025)
    assert _shown_years(timeline) == (2011, 2040)
    # Moving the view doesn't move the series
    assert _sample_years(timeline) == (1991, 2000)


@needs_real_mouse
def test_series_longer_than_view_keeps_covering_it(timeline):
    _drag(timeline, timeline.overview, 1981, 1993)
    _drag(timeline, timeline.overview, 2010, 1997)
    assert _shown_years(timeline) == (1993, 1997)

    _drag(timeline, timeline.detail, 1995, 2005)
    assert _sample_years(timeline) == (1993, 2002)
    _drag(timeline, timeline.detail, 1995, 1985)
    assert _sample_years(timeline) == (1988, 1997)


def test_set_offset_shows_the_given_years(timeline):
    timeline.set_offset(60, show_years=(2041, 2070))
    assert _sample_years(timeline) == (2051, 2060)
    assert _shown_years(timeline) == (2041, 2070)


def test_a_series_moved_within_the_view_keeps_it(timeline):
    """A wide view chosen by the user stays when the series lands inside it."""
    timeline.set_offset(0, show_years=(1900, 2099))

    timeline.set_offset(-80)
    assert _sample_years(timeline) == (1911, 1920)
    assert _shown_years(timeline) == (1900, 2099)


def test_a_series_moved_out_of_the_view_widens_it_on_that_side(timeline):
    """Only the edge the series sticks out of moves, to 10 years beyond it."""
    # Partly out on the right
    timeline.set_offset(15)
    assert _sample_years(timeline) == (2006, 2015)
    assert _shown_years(timeline) == (1981, 2025)

    # Far out on the left: the right edge stays
    timeline.set_offset(-500)
    assert _sample_years(timeline) == (1491, 1500)
    assert _shown_years(timeline) == (1481, 2025)


def test_a_jump_drops_the_years_left_empty(timeline):
    """
    A series jumping back from far away: the edge it moved to follows it, the
    other one goes back to 10 years beyond the last series.
    """
    timeline.set_offset(7999)
    assert _shown_years(timeline) == (1981, 10009)

    timeline.set_offset(-890)
    assert _sample_years(timeline) == (1101, 1110)
    # The reference ends in 2099
    assert _shown_years(timeline) == (1091, 2109)


def test_the_last_ring_stays_within_the_supported_years(timeline):
    """The sample's last ring (2000) can go from -100,000 to 9,999."""
    timeline.set_offset(10_000)
    assert _sample_years(timeline) == (9990, 9999)
    assert timeline.offset == 7999

    # Already at the limit: the arrow keys don't push it further
    timeline.nudge_offset(1)
    assert timeline.offset == 7999

    timeline.set_offset(-200_000)
    assert _sample_years(timeline) == (-100_009, -100_000)


def _region(window):
    return tuple(round(v, 6) for v in window.getRegion())


def test_the_width_window_stops_at_the_ends_when_moved(timeline):
    """Like the year window: a move keeps its size and stays on the strip."""
    window = timeline.width_strip.window
    low, high = timeline._width_bounds
    timeline.width_strip.window.setRegion((low + 1, low + 3))
    size = 2

    # Dragged far below the strip, as by the mouse
    window.setRegion((low - 1000, low - 1000 + size))
    assert _region(window) == _region_of(low, low + size)
    assert tuple(round(v, 6) for v in timeline.shown_widths) == _region_of(
        low, low + size
    )

    window.setRegion((high + 1000 - size, high + 1000))
    assert _region(window) == _region_of(high - size, high)


def test_the_width_window_cannot_be_resized_beyond_the_strip(timeline):
    window = timeline.width_strip.window
    low, high = timeline._width_bounds
    window.setRegion((low + 1, low + 3))

    # One edge dragged past the end: cut there
    window.setRegion((low - 50, low + 3))
    assert _region(window) == _region_of(low, low + 3)

    # Narrowed to almost nothing: back to where it was
    window.setRegion((low + 1, low + 1.0001))
    assert _region(window) == _region_of(low, low + 3)


def _region_of(low, high):
    return round(low, 6), round(high, 6)


class _Click:
    """A scene click as pyqtgraph reports it."""

    def __init__(self, position, double):
        self._position, self._double = position, double

    def button(self):
        return Qt.MouseButton.LeftButton

    def scenePos(self):
        return self._position

    def double(self):
        return self._double


def test_double_clicking_the_timeline_centers_on_the_series(timeline):
    timeline.set_offset(0, show_years=(1900, 2099))
    view = timeline.overview.getViewBox()
    on_overview = view.mapViewToScene(
        QPointF(1950, sum(view.viewRange()[1]) / 2)
    )

    timeline._on_scene_clicked(_Click(on_overview, double=True))

    assert _shown_years(timeline) == (1981, 2010)
    assert _sample_years(timeline) == (1991, 2000)


class _Wheel:
    """A wheel event as pyqtgraph reports it."""

    def __init__(self, position, delta):
        self._position, self._delta = position, delta

    def scenePos(self):
        return self._position

    def delta(self):
        return self._delta

    def accept(self):
        pass


def test_scrolling_in_the_detail_plot_zooms_the_years(timeline, qtbot):
    view = timeline.detail.getViewBox()

    def at_1995():
        return view.mapViewToScene(QPointF(1995, sum(view.viewRange()[1]) / 2))

    # Up: in, around the year under the mouse
    view.wheelEvent(_Wheel(at_1995(), 120))
    assert _shown_years(timeline) == (1984, 2007)
    # Down: out again, by at least a year on either side. Right away: the
    # zoom starts from what is shown, even before the years are chosen
    view.wheelEvent(_Wheel(at_1995(), -120))
    assert _shown_years(timeline) == (1982, 2010)
    qtbot.waitUntil(lambda: timeline.x_window == (1982, 2010))
    # The series stays
    assert _sample_years(timeline) == (1991, 2000)


def test_arrow_keys_shift_the_series(qtbot):
    """
    Left/right shift the series by a year wherever the focus is in the
    window, also on radio buttons they would otherwise switch, and the view
    follows a series pushed beyond it.
    """
    window = QWidget()
    qtbot.addWidget(window)
    layout = QVBoxLayout(window)
    # Its own timeline, built inside the window: reparenting the fixture's
    # shown top-level timeline crashed under Xvfb
    timeline = _with_series(CrossdatingTimeline(window))
    layout.addWidget(timeline)
    window.resize(1200, 700)
    first, second = QRadioButton("first"), QRadioButton("second")
    first.setChecked(True)
    layout.addWidget(first)
    layout.addWidget(second)
    SeriesArrowKeys(window, timeline)
    window.show()
    first.setFocus()

    qtbot.keyClick(first, Qt.Key.Key_Right)
    assert _sample_years(timeline) == (1992, 2001)
    assert _shown_years(timeline) == (1981, 2010)

    for _ in range(20):
        qtbot.keyClick(first, Qt.Key.Key_Left)
    assert _sample_years(timeline) == (1972, 1981)
    assert _shown_years(timeline) == (1972, 2001)

    # The arrows didn't switch the radio buttons
    assert first.isChecked() and not second.isChecked()
