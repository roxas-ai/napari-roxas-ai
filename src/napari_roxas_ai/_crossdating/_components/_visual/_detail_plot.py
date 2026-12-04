from collections.abc import Callable
from typing import Optional

import numpy as np
import pandas as pd
import pyqtgraph as pg
from qtpy.QtCore import Qt

from ..._analysis._scales import year_grid_step
from .._style import (
    AXIS_COLOR,
    GRID_COLOR,
    HINT_COLOR,
    LEFT_AXIS_WIDTH,
    LEGEND_TEXT_SIZE,
)
from ._plot_items import PlainAxis, SeriesDragViewBox, fix_ranges, series_data

# Key, colour and drawing order of the series; the legend lists them in this order
_SERIES = (("sample", "r", 3), ("reference", "y", 2), ("average", "w", 1))


class DetailPlot(pg.PlotItem):
    """
    The zoomed plot: the series, a legend and the sample's first and last
    year. Dragging in it calls `on_drag(started, finished, years)`, scrolling
    `on_wheel(year, steps)` (see SeriesDragViewBox).
    """

    def __init__(
        self,
        on_drag: Callable[[bool, bool, float], None],
        on_wheel: Callable[[float, float], None],
        line_width: int,
    ) -> None:
        super().__init__(
            viewBox=SeriesDragViewBox(on_drag, on_wheel),
            axisItems={
                "bottom": PlainAxis("bottom", whole_numbers=True),
                "left": PlainAxis("left"),
            },
        )
        fix_ranges(self)
        self.setTitle(
            "⇔  drag anywhere in the plot to shift the series <br/> ← → to shift the series <br/> scroll to zoom the years <br/> double-click the timeline to recenter",
            color=HINT_COLOR,
            size="9pt",
        )
        self.setLabel("left", "Width (μm)", color=AXIS_COLOR)
        self.getAxis("left").setWidth(LEFT_AXIS_WIDTH)
        self.showGrid(x=True, y=True, alpha=0.3)
        # The grid lines are the axes' ticks: brighter than the axis lines
        for name in ("bottom", "left"):
            self.getAxis(name).setTickPen(pg.mkPen(GRID_COLOR))

        legend = self.addLegend(
            offset=(-10, 10),
            labelTextSize=LEGEND_TEXT_SIZE,
            brush=pg.mkBrush(0, 0, 0, 225),
            pen=pg.mkPen(AXIS_COLOR),
        )
        self._curves: dict[str, pg.PlotDataItem] = {}
        self._colors: dict[str, str] = {}
        for key, color, zorder in _SERIES:
            curve = pg.PlotDataItem(
                pen=pg.mkPen(color), connect="finite", name=key
            )
            curve.setZValue(zorder)
            self.addItem(curve)
            self._curves[key] = curve
            self._colors[key] = color
        self._legend_labels = {
            key: label
            for key, (_sample, label) in zip(
                self._curves, legend.items, strict=False
            )
        }
        self.set_line_width(line_width)

        # First and last year of the (shifted) sample series
        self._period: Optional[tuple[int, int]] = None
        self._period_markers = []
        for anchor in ((1, 1), (0, 1)):
            line = pg.InfiniteLine(
                angle=90,
                movable=False,
                pen=pg.mkPen(
                    (255, 0, 0, 180), width=1, style=Qt.PenStyle.DashLine
                ),
            )
            label = pg.TextItem(
                color="w", fill=pg.mkBrush(176, 0, 0), anchor=anchor
            )
            label.setZValue(5)
            self.addItem(line, ignoreBounds=True)
            self.addItem(label, ignoreBounds=True)
            self._period_markers.append((line, label))
        self.mark_period(None)

    def set_curve(self, key: str, series: pd.Series) -> None:
        """Draw the "sample", "reference" or "average" series."""
        self._curves[key].setData(*series_data(series))

    def clear_curves(self) -> None:
        for curve in self._curves.values():
            curve.setData([], [])

    def show_years(self, years: tuple[float, float]) -> None:
        self.setXRange(*years, padding=0)
        # Wider grid steps when the view spans many years, so that a view over
        # e.g. 100,000 years doesn't draw tens of thousands of grid lines
        major = year_grid_step(years[1] - years[0])
        self.getAxis("bottom").setTickSpacing(major, major / 2)

    def show_widths(self, widths: tuple[float, float]) -> None:
        self.setYRange(*widths, padding=0)
        # The year labels sit at the bottom
        self.mark_period(self._period)

    def mark_period(self, period: Optional[tuple[int, int]]) -> None:
        """Mark the first and last year of the sample series, if any."""
        self._period = period
        bottom = self.viewRange()[1][0]
        for index, (line, label) in enumerate(self._period_markers):
            line.setVisible(period is not None)
            label.setVisible(period is not None)
            if period is not None:
                line.setPos(period[index])
                label.setText(str(period[index]))
                label.setPos(period[index], bottom)

    def set_labels(self, sample: str, reference: str, average: str) -> None:
        """Legend entries of the sample, reference and average."""
        for key, text in (
            ("sample", sample),
            ("reference", reference),
            ("average", average),
        ):
            self._legend_labels[key].setText(
                text, color=self._colors[key], justify="left"
            )

    def set_line_width(self, line_width: int) -> None:
        """
        Line width in whole pixels; only 1 px lines are antialiased (see
        PLOT_LINE_WIDTH).
        """
        self.line_width = max(1, int(line_width))
        for key, curve in self._curves.items():
            curve.opts["antialias"] = self.line_width == 1
            # Applies the antialiasing as well
            curve.setPen(pg.mkPen(self._colors[key], width=self.line_width))

    @property
    def shown_years(self) -> tuple[float, float]:
        return tuple(self.viewRange()[0])

    @property
    def shown_widths(self) -> tuple[float, float]:
        return tuple(self.viewRange()[1])

    @property
    def sample_years(self) -> np.ndarray:
        """The years of the sample series drawn."""
        years, values = self._curves["sample"].getData()
        if years is None:
            return np.array([])
        return years[np.isfinite(values)]
