from typing import Optional

import pandas as pd
import pyqtgraph as pg
from qtpy.QtCore import QRectF, Qt, Signal
from qtpy.QtWidgets import QFrame, QGraphicsView, QSizePolicy, QWidget

from ..._analysis._scales import value_bounds
from ..._year_limits import MAX_LAST_RING_YEAR, MIN_LAST_RING_YEAR
from .._style import PLOT_LINE_WIDTH
from ._detail_plot import DetailPlot
from ._latest_only import LatestOnly
from ._overview_plot import OverviewPlot
from ._view_rules import (
    MIN_WINDOW_YEARS,
    clamp_width_window,
    clamp_year_window,
    drag_offset,
    period,
    settle_years_shown,
    shift_years,
    timeline_span,
    value_range,
    whole_years,
    width_histogram,
    widths_between,
    window_centered_on,
    years_covering,
    years_following,
    years_within,
    zoomed_years,
)
from ._width_strip import WidthStrip

# Share of the years kept per wheel step when zooming in
_ZOOM_PER_STEP = 0.85


class CrossdatingTimeline(pg.GraphicsLayoutWidget):
    """
    A sample series shifted along a reference series.

    - Detail plot: the selected years. Dragging in it, or nudge_offset,
      shifts the sample; scrolling in it zooms the years.
    - Overview: all years, with a window selecting the detail plot's years.
      Drag its edges to resize it, inside to move it, or click beside it
      to center it there. Double-click it to center the view on the sample.
    - Width strip: all widths, with a window selecting the detail plot's
      widths. Double-click it to fit them to the data again.

    The view follows the sample until the user chooses the years or widths.
    offset_changed reports every change of the offset. The sample's last ring
    can't be moved beyond the supported calendar years.
    """

    offset_changed = Signal(int)

    def __init__(
        self,
        parent: Optional[QWidget] = None,
        line_width: int = PLOT_LINE_WIDTH,
    ) -> None:
        super().__init__(parent)
        self.setBackground("k")
        self.setFrameShape(QFrame.Shape.NoFrame)
        self.setMinimumHeight(350)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)

        # The data: reference and average by year, the sample by its own years
        self._reference: Optional[pd.Series] = None
        self._average: Optional[pd.Series] = None
        self._sample: Optional[pd.Series] = None
        self._offset = 0

        # The years and widths shown, and whether they were chosen, which
        # keeps them from following the data
        self._years: Optional[tuple[int, int]] = None
        self._years_chosen = False
        self._widths: Optional[tuple[float, float]] = None
        self._widths_chosen = False

        # All years of the timeline and all widths
        self._span = (0.0, 1.0)
        self._width_bounds = (0.0, 1.0)
        # The year window as drawn: between whole years while it is dragged
        self._window = (0.0, 1.0)

        # Dragging the series
        self._dragging = False
        self._drag_start_offset = 0
        self._dragged_years = 0

        # Mouse moves are handled with the latest position only
        self._latest = LatestOnly(self)

        self.detail = DetailPlot(
            self._on_series_drag, self._on_detail_wheel, line_width
        )
        self.overview = OverviewPlot()
        self.width_strip = WidthStrip()
        self.addItem(self.detail, row=0, col=1)
        self.addItem(self.overview, row=1, col=1)
        self.addItem(self.width_strip, row=0, col=0)
        grid = self.ci.layout
        grid.setColumnFixedWidth(0, 80)
        grid.setRowStretchFactor(0, 4)
        grid.setRowStretchFactor(1, 1)

        self.overview.window.user_changed.connect(self._on_year_window_moved)
        self.overview.window.user_finished.connect(
            self._on_year_window_dropped
        )
        self.width_strip.window.user_changed.connect(
            self._on_width_window_moved
        )
        self.width_strip.window.user_finished.connect(
            self._on_width_window_moved
        )
        self.scene().sigMouseClicked.connect(self._on_scene_clicked)

    def close(self) -> bool:
        """
        Close as a plain widget. pyqtgraph's close() deletes every item of the
        scene while the plots still refer to them, so a later repaint or event
        on them crashes Qt (pytest-qt closes test widgets with it). The items
        are deleted with the widget instead.
        """
        return QGraphicsView.close(self)

    def resizeEvent(self, ev) -> None:
        """
        Fit the scene to the viewport, which a stylesheet border makes smaller
        than the widget.
        """
        super().resizeEvent(ev)
        if self.closed:
            return
        visible = self.viewport().size()
        pg.GraphicsView.setRange(
            self,
            QRectF(0, 0, visible.width(), visible.height()),
            padding=0,
            disableAutoPixel=False,
        )

    # ----------------------------------------------------------- the data

    def set_series(
        self, reference: pd.Series, average: pd.Series, sample: pd.Series
    ) -> None:
        """
        Plot the sample (by its own years) against the reference and the
        average. The offset and the view are kept: see reset_view and fit_widths.
        """
        self._reference, self._average, self._sample = (
            reference,
            average,
            sample,
        )
        for key, series in (("reference", reference), ("average", average)):
            self.detail.set_curve(key, series)
            self.overview.set_curve(key, series)

        values = (
            pd.concat([reference, average, sample])
            .dropna()
            .to_numpy(dtype=float)
        )
        self._width_bounds = tuple(float(v) for v in value_bounds(values))
        self.overview.set_widths(self._width_bounds)
        self.width_strip.set_widths(
            self._width_bounds, width_histogram(values, self._width_bounds)
        )
        self.width_strip.mark_sample_widths(value_range(sample))
        self._update()

    def clear_series(self) -> None:
        """
        Remove the series. Not `clear`: GraphicsLayoutWidget uses that name to
        remove the plots.
        """
        self._reference = self._average = self._sample = None
        self.detail.clear_curves()
        self.overview.clear_curves()
        self._mark_period(None)
        self.width_strip.mark_sample_widths(None)

    def reset_view(self) -> None:
        """Show the sample series and fit the widths to it again."""
        self._years_chosen = False
        self._widths_chosen = False

    def center_on_sample(self) -> None:
        """Show the sample with a margin of VIEW_MARGIN_YEARS on either side."""
        self._years_chosen = False
        self._update()

    def fit_widths(self) -> None:
        """Fit the widths shown to the data shown again."""
        self._widths_chosen = False

    def set_line_width(self, line_width: int) -> None:
        """Width in whole pixels of the series in the detail plot."""
        self.detail.set_line_width(line_width)

    @property
    def line_width(self) -> int:
        return self.detail.line_width

    def set_labels(self, sample: str, reference: str, average: str) -> None:
        """Legend entries of the sample, reference and average."""
        self.detail.set_labels(sample, reference, average)

    # --------------------------------------------------------- the offset

    @property
    def offset(self) -> int:
        """Years the sample series is shifted by."""
        return self._offset

    def set_offset(
        self, offset: int, show_years: Optional[tuple[int, int]] = None
    ) -> None:
        """
        Shift the sample by `offset` years and show `show_years`, if given.
        Otherwise the years shown stay, widened where the sample sticks out
        and narrowed where no series is left (e.g. the sample jumped away).
        """
        offset = self._allowed_offset(int(offset))
        sample = self._sample_period(offset)
        if show_years is not None:
            self._years = whole_years(show_years)
            self._years_chosen = True
        elif self._years_chosen and self._years is not None and sample:
            span = timeline_span(self._reference, self._average, sample)
            self._years = years_within(
                years_covering(self._years, sample), span
            )
        else:
            self._change_offset(offset, keep_view=False)
            return
        self._change_offset(offset, keep_view=True)

    def nudge_offset(self, years: int) -> None:
        """Shift the sample by `years` more; the view follows it beyond its edges."""
        offset = self._allowed_offset(self._offset + years)
        shifted = self._sample_period(offset)
        if shifted is None or self._years is None:
            return
        self._years = years_following(self._years, shifted)
        self._years_chosen = True
        self._change_offset(offset, keep_view=True)

    def _allowed_offset(self, offset: int) -> int:
        """
        `offset`, limited so that the sample's last ring stays within the
        supported years.
        """
        if self._sample is None or len(self._sample.index) == 0:
            return offset
        last_ring = int(self._sample.index.max())
        return int(min(
            max(offset, MIN_LAST_RING_YEAR - last_ring),
            MAX_LAST_RING_YEAR - last_ring,
        ))

    def _change_offset(self, offset: int, keep_view: bool) -> None:
        offset = self._allowed_offset(offset)
        changed = offset != self._offset
        self._offset = offset
        self._update(keep_view=keep_view)
        if changed:
            self.offset_changed.emit(offset)

    def _sample_period(self, offset: int = 0) -> Optional[tuple[int, int]]:
        """First and last year of the sample shifted by `offset`, if any."""
        return None if self._sample is None else period(self._sample, offset)

    # ---------------------------------------------------- the view follows

    def _update(self, keep_view: bool = False) -> None:
        """
        Draw the sample at its offset and settle the view; keep_view keeps the
        years shown.
        """
        if self._sample is None:
            return
        shifted = shift_years(self._sample, self._offset)
        sample = period(shifted)
        span = timeline_span(self._reference, self._average, sample)

        if not (keep_view and self._years is not None):
            self._years, self._years_chosen = settle_years_shown(
                self._years, self._years_chosen, sample, span
            )
        # The timeline also holds a window dragged beyond the data
        span = (min(span[0], self._years[0]), max(span[1], self._years[1]))

        # The widths stay put while the series is dragged, so the axes don't
        # jump under the mouse: they are fitted again when it is dropped
        if self._widths is None or not (self._widths_chosen or self._dragging):
            self._widths = value_bounds(
                widths_between(
                    (shifted, self._reference, self._average), self._years
                )
            )

        self.detail.set_curve("sample", shifted)
        self.overview.set_curve("sample", shifted)
        self._span = (float(span[0]), float(span[1]))
        self.overview.set_span(self._span)
        self._mark_period(sample)
        self._show_window(self._years)
        self.detail.show_widths(self._widths)
        self.width_strip.show_window(self._widths)

    def _mark_period(self, sample: Optional[tuple[int, int]]) -> None:
        self.detail.mark_period(sample)
        self.overview.mark_period(sample)

    def _show_window(self, years: tuple[float, float]) -> None:
        """Show these years in the detail plot and the window on them."""
        self._window = years
        self.detail.show_years(years)
        self.overview.show_window(years)

    # ------------------------------------------------- dragging the series

    def _on_series_drag(
        self, started: bool, finished: bool, years: float
    ) -> None:
        if started:
            self._dragging = True
            self._drag_start_offset = self._offset
            self._dragged_years = 0
        years = int(round(years))
        if years != self._dragged_years:
            self._dragged_years = years
            self._latest.later("drag", self._drag_series, years)
        if finished:
            self._latest.later("drop", self._drop_series)

    def _drag_series(self, years: int) -> None:
        sample = self._sample_period()
        if sample is None or self._years is None:
            return
        offset = drag_offset(
            self._years, sample, self._drag_start_offset, years
        )
        if offset != self._offset:
            self._change_offset(offset, keep_view=True)

    def _drop_series(self) -> None:
        self._dragging = False
        # Fit the widths to the series' new position
        self._update(keep_view=True)

    # ------------------------------------------------------ the year window

    def _on_year_window_moved(self) -> None:
        window = clamp_year_window(
            self.overview.window.getRegion(), self._window, self._span
        )
        if window is None:
            # Too narrow: back to where it was
            self.overview.window.set_region_quietly(self._window)
            return
        self._show_window(window)
        self._latest.later("years", self._choose_years, window)

    def _on_year_window_dropped(self) -> None:
        # Whole years once the window is dropped
        years = whole_years(self._window)
        self._show_window(years)
        self._latest.later("years", self._choose_years, years)

    def _on_scene_clicked(self, ev) -> None:
        if ev.button() != Qt.MouseButton.LeftButton:
            return
        position = ev.scenePos()
        if self.width_strip.contains(position):
            if ev.double():
                self.fit_widths()
                self._update(keep_view=True)
            return
        year = self.overview.year_at(position)
        if year is None:
            return
        if ev.double():
            self.center_on_sample()
            return
        grab = self.overview.grab_years()
        if self._window[0] - grab <= year <= self._window[1] + grab:
            return  # on the window, which moves or resizes it
        # Center the window on a click beside it
        window = window_centered_on(year, self._window, self._span)
        self._show_window(window)
        self._latest.later("years", self._choose_years, window)

    def _on_detail_wheel(self, year: float, steps: float) -> None:
        """Zoom the years around `year`: in when scrolling up."""
        if self._years is None or self._sample is None or not steps:
            return
        # From the window as drawn: the years chosen lag behind fast scrolling
        years = zoomed_years(
            whole_years(self._window), year, _ZOOM_PER_STEP**steps
        )
        window = clamp_year_window(years, self._window, self._span)
        if window is not None:
            self._show_window(window)
            self._latest.later("years", self._choose_years, window)

    def _choose_years(self, window: tuple[float, float]) -> None:
        """Show the years chosen with the window."""
        years = whole_years(window)
        if years[1] - years[0] < MIN_WINDOW_YEARS or self._sample is None:
            return
        self._years = years
        self._years_chosen = True
        self._update(keep_view=True)

    # ----------------------------------------------------- the width window

    def _on_width_window_moved(self) -> None:
        previous = self._widths or self._width_bounds
        widths = clamp_width_window(
            self.width_strip.window.getRegion(), previous, self._width_bounds
        )
        if widths is None:
            # Too narrow: back to where it was
            self.width_strip.show_window(previous)
            return
        self._widths = widths
        self._widths_chosen = True
        # The window stays where it is allowed, like the year window
        self.width_strip.show_window(widths)
        self.detail.show_widths(widths)

    # ---------------------------------------------------------- read-only

    @property
    def shown_years(self) -> tuple[float, float]:
        """The years shown in the detail plot."""
        return self.detail.shown_years

    @property
    def shown_widths(self) -> tuple[float, float]:
        """The widths shown in the detail plot."""
        return self.detail.shown_widths

    @property
    def x_window(self) -> tuple[int, int]:
        """The years selected on the overview."""
        return whole_years(self.overview.window.getRegion())

    @property
    def sample_years(self):
        """The years of the sample series drawn in the detail plot."""
        return self.detail.sample_years
