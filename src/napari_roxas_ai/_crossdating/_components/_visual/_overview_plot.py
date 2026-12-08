from typing import Optional

import pandas as pd
import pyqtgraph as pg

from ..._analysis._scales import year_grid_step
from .._style import LEFT_AXIS_WIDTH, SELECTION_COLOR
from ._plot_items import PlainAxis, SelectionWindow, fix_ranges, series_data

# Key, colour and drawing order of the series
_SERIES = (
    ("average", (255, 255, 255, 150), 1),
    ("reference", (255, 255, 0, 200), 2),
    ("sample", (255, 0, 0), 3),
)
# Height of the bar marking the sample's years, as a part of all widths
_YEARS_BAR_HEIGHT = 0.07


class OverviewPlot(pg.PlotItem):
    """
    All years with the series, the sample's years as a red bar, and
    `window` selecting the years of the detail plot.
    """

    def __init__(self) -> None:
        super().__init__(
            axisItems={
                "bottom": PlainAxis("bottom", whole_numbers=True),
                "left": PlainAxis("left"),
            }
        )
        fix_ranges(self)
        # A left axis without values, as wide as the detail plot's
        left = self.getAxis("left")
        left.setStyle(showValues=False)
        left.setTicks([[], []])
        left.setWidth(LEFT_AXIS_WIDTH)

        self._curves: dict[str, pg.PlotDataItem] = {}
        for key, color, zorder in _SERIES:
            curve = pg.PlotDataItem(
                pen=pg.mkPen(color, width=1), connect="finite"
            )
            curve.setZValue(zorder)
            self.addItem(curve)
            self._curves[key] = curve

        self._years_bar = pg.BarGraphItem(
            x0=[0],
            y0=[0],
            width=[0],
            height=[0],
            brush="r",
            pen=pg.mkPen(None),
        )
        self._years_bar.setZValue(4)
        self.addItem(self._years_bar)

        self._dimmed = []
        for _ in range(2):
            dim = pg.LinearRegionItem(
                movable=False,
                brush=pg.mkBrush(0, 0, 0, 150),
                pen=pg.mkPen(None),
            )
            dim.setZValue(5)
            self.addItem(dim, ignoreBounds=True)
            self._dimmed.append(dim)

        self.window = SelectionWindow("vertical", alpha=40)
        self.window.setZValue(10)
        self.addItem(self.window, ignoreBounds=True)

        self._window_labels = []
        for anchor in ((1, 0), (0, 0)):
            label = pg.TextItem(
                color="w", fill=pg.mkBrush(SELECTION_COLOR), anchor=anchor
            )
            label.setZValue(11)
            self.addItem(label, ignoreBounds=True)
            self._window_labels.append(label)

        self._span = (0.0, 1.0)
        self._widths = (0.0, 1.0)

    def set_curve(self, key: str, series: pd.Series) -> None:
        """Draw the "sample", "reference" or "average" series."""
        self._curves[key].setData(*series_data(series))

    def clear_curves(self) -> None:
        for curve in self._curves.values():
            curve.setData([], [])

    def set_widths(self, widths: tuple[float, float]) -> None:
        """Show all widths."""
        self._widths = widths
        self.setYRange(*widths, padding=0)

    def set_span(self, span: tuple[float, float]) -> None:
        """Show the whole timeline."""
        if span == self._span:
            return
        self._span = span
        self.setXRange(*span, padding=0)
        major = year_grid_step(span[1] - span[0], max_lines=12)
        self.getAxis("bottom").setTickSpacing(major, major / 2)

    def mark_period(self, period: Optional[tuple[int, int]]) -> None:
        """Mark the years of the sample series, if any, as a bar along the bottom."""
        if period is None:
            self._years_bar.setOpts(x0=[0], y0=[0], width=[0], height=[0])
            return
        low, high = self._widths
        self._years_bar.setOpts(
            x0=[period[0]],
            y0=[low],
            width=[period[1] - period[0]],
            height=[(high - low) * _YEARS_BAR_HEIGHT],
        )

    def show_window(self, years: tuple[float, float]) -> None:
        """Put the window on these years, dim the others and label its edges."""
        low, high = years
        self.window.set_region_quietly(years)
        left, right = self._dimmed
        left.setRegion((min(self._span[0], low), low))
        right.setRegion((high, max(self._span[1], high)))
        for label, value in zip(self._window_labels, years, strict=False):
            label.setText(f"{int(round(value))}")
            label.setPos(value, self._widths[1])

    def year_at(self, scene_position) -> Optional[float]:
        """The year at a point of the scene, if the point is on this plot."""
        view = self.getViewBox()
        if not view.sceneBoundingRect().contains(scene_position):
            return None
        return view.mapSceneToView(scene_position).x()

    def grab_years(self) -> float:
        """Distance in years from the window's edges that still grabs it."""
        return self.getViewBox().viewPixelSize()[0] * 8
