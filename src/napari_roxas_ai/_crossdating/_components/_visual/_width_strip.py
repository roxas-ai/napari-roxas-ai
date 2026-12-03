from typing import Optional

import numpy as np
import pyqtgraph as pg

from .._style import AXIS_LINE_COLOR, HINT_COLOR
from ._plot_items import PlainAxis, SelectionWindow, fix_ranges

# Where the histogram bars start, across the strip (0-1)
_HISTOGRAM_START = 0.1
# Width of the bar marking the sample's widths, across the strip (0-1)
_WIDTHS_BAR_WIDTH = 0.07


class WidthStrip(pg.PlotItem):
    """
    All widths as a faint histogram, the sample's widths as a red bar, and
    `window` selecting the widths of the detail plot.
    """

    def __init__(self) -> None:
        super().__init__(axisItems={"left": PlainAxis("left")})
        fix_ranges(self)
        # The same title height as the detail plot, so that their widths line up
        self.setTitle("μm", color=HINT_COLOR, size="9pt")
        self.hideAxis("bottom")
        self.setXRange(0, 1, padding=0)

        self._histogram = pg.BarGraphItem(
            x0=[_HISTOGRAM_START],
            y0=[0],
            width=[0],
            height=[0],
            brush=AXIS_LINE_COLOR,
            pen=pg.mkPen(None),
        )
        self.addItem(self._histogram)

        self._widths_bar = pg.BarGraphItem(
            x0=[0],
            y0=[0],
            width=[_WIDTHS_BAR_WIDTH],
            height=[0],
            brush="r",
            pen=pg.mkPen(None),
        )
        self._widths_bar.setZValue(4)
        self.addItem(self._widths_bar)

        self.window = SelectionWindow("horizontal", alpha=60)
        self.window.setZValue(10)
        self.addItem(self.window, ignoreBounds=True)

    def set_widths(
        self,
        widths: tuple[float, float],
        histogram: tuple[np.ndarray, np.ndarray, np.ndarray],
    ) -> None:
        """Show all widths and the bars from width_histogram."""
        self.setYRange(*widths, padding=0)
        lows, heights, lengths = histogram
        self._histogram.setOpts(
            x0=np.full(len(lows), _HISTOGRAM_START),
            y0=lows,
            width=lengths,
            height=heights,
        )

    def mark_sample_widths(
        self, widths: Optional[tuple[float, float]]
    ) -> None:
        """Mark the smallest to largest width of the sample series, if any."""
        self._widths_bar.setVisible(widths is not None)
        if widths is not None:
            self._widths_bar.setOpts(
                y0=[widths[0]], height=[widths[1] - widths[0]]
            )

    def show_window(self, widths: tuple[float, float]) -> None:
        self.window.set_region_quietly(widths)

    def contains(self, scene_position) -> bool:
        return self.getViewBox().sceneBoundingRect().contains(scene_position)
