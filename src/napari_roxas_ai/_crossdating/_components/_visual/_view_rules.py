import math
from collections.abc import Iterable
from typing import Optional

import numpy as np
import pandas as pd

# Years shown on either side of the sample series
VIEW_MARGIN_YEARS = 10
# Fewest years the timeline window can be narrowed to
MIN_WINDOW_YEARS = 2
# Smallest share of all widths the width window can be narrowed to
MIN_WIDTH_WINDOW_FRACTION = 0.02

Span = tuple[float, float]


def shift_years(series: pd.Series, offset: int) -> pd.Series:
    """`series` with its years shifted by `offset`."""
    shifted = series.copy()
    shifted.index = shifted.index + offset
    return shifted


def period(series: pd.Series, offset: int = 0) -> Optional[tuple[int, int]]:
    """First and last year with a value, shifted by `offset`; None without values."""
    years = series.dropna().index
    if len(years) == 0:
        return None
    return int(years.min()) + offset, int(years.max()) + offset


def around(years: tuple[int, int]) -> tuple[int, int]:
    """`years` with VIEW_MARGIN_YEARS on either side."""
    return years[0] - VIEW_MARGIN_YEARS, years[1] + VIEW_MARGIN_YEARS


def whole_years(years: Span) -> tuple[int, int]:
    return int(round(years[0])), int(round(years[1]))


def timeline_span(
    reference: pd.Series, average: pd.Series, sample: Optional[tuple[int, int]]
) -> tuple[int, int]:
    """All years of the reference, the average and the sample, with a margin."""
    has_value = reference.notna() | average.reindex(reference.index).notna()
    years = list(reference.index[has_value].to_numpy(dtype=int))
    if sample is not None:
        years += list(sample)
    if not years:
        years = list(reference.index.to_numpy(dtype=int)) or [0]
    return around((int(min(years)), int(max(years))))


def settle_years_shown(
    shown: Optional[tuple[int, int]],
    chosen: bool,
    sample: Optional[tuple[int, int]],
    span: tuple[int, int],
) -> tuple[tuple[int, int], bool]:
    """
    The years to show for `sample`, and whether they no longer just follow it.

    Without a sample: the whole span. Not chosen yet: the sample with a
    margin. Otherwise the years shown, widened to cover the sample
    (years_covering): the view never jumps away from what the user chose.
    """
    if sample is None:
        return span, chosen
    if not chosen or shown is None:
        return around(sample), True
    return years_covering(shown, sample), True


def years_covering(
    shown: tuple[int, int], sample: tuple[int, int]
) -> tuple[int, int]:
    """
    The years shown, each edge the sample sticks out of moved to
    VIEW_MARGIN_YEARS beyond it. Unchanged if the sample is inside them.
    """
    low, high = shown
    first, last = sample
    if first < low:
        low = first - VIEW_MARGIN_YEARS
    if last > high:
        high = last + VIEW_MARGIN_YEARS
    return low, high


def years_within(
    shown: tuple[int, int], span: tuple[int, int]
) -> tuple[int, int]:
    """
    The years shown, each edge beyond the timeline's span moved back to it:
    no empty years beside the series.
    """
    return max(shown[0], span[0]), min(shown[1], span[1])


def zoomed_years(
    shown: tuple[int, int], year: float, factor: float
) -> tuple[int, int]:
    """
    The years shown scaled by `factor` around `year`, in whole years: by at
    least a year when zooming out, and never wider when zooming in.
    """
    low = year - (year - shown[0]) * factor
    high = year + (shown[1] - year) * factor
    if factor > 1:
        return min(math.floor(low), shown[0] - 1), max(
            math.ceil(high), shown[1] + 1
        )
    return math.ceil(low), math.floor(high)


def years_following(
    shown: tuple[int, int], sample: tuple[int, int]
) -> tuple[int, int]:
    """
    The years shown, shifted just enough to follow a sample pushed beyond one
    edge.
    """
    low, high = shown
    first, last = sample
    shift = 0
    if first < low and last <= high:
        shift = first - low
    elif last > high and first >= low:
        shift = last - high
    return low + shift, high + shift


def drag_offset(
    shown: tuple[int, int], sample: tuple[int, int], start: int, dragged: int
) -> int:
    """
    Offset of a sample dragged by `dragged` years from the offset `start`,
    kept within the years shown. A sample longer than them must keep
    covering them; one already sticking out may stay where it is.
    """
    bounds = (shown[0] - sample[0], shown[1] - sample[1])
    low, high = min(*bounds, start), max(*bounds, start)
    return int(min(max(start + dragged, low), high))


def clamp_window(
    window: Span, previous: Span, bounds: Span, min_size: float
) -> Optional[Span]:
    """
    A selection window kept within `bounds`. A move (same size as `previous`)
    stops at the ends; a resize also at `min_size` (None if smaller).
    """
    low, high = window
    bound_low, bound_high = bounds
    size = high - low
    if abs(size - (previous[1] - previous[0])) < 1e-9:
        size = min(size, bound_high - bound_low)
        low = min(max(low, bound_low), bound_high - size)
        return low, low + size
    low, high = max(low, bound_low), min(high, bound_high)
    if high - low < min_size:
        return None
    return low, high


def clamp_year_window(
    window: Span, previous: Span, bounds: Span
) -> Optional[Span]:
    """The year window kept within `bounds`: see clamp_window."""
    return clamp_window(window, previous, bounds, MIN_WINDOW_YEARS)


def window_centered_on(year: float, window: Span, bounds: Span) -> Span:
    """The year window moved to center on `year`, inside the timeline."""
    half = (window[1] - window[0]) / 2
    return clamp_year_window((year - half, year + half), window, bounds)


def clamp_width_window(
    window: Span, previous: Span, bounds: Span
) -> Optional[Span]:
    """
    The width window kept within `bounds`, like the year window: see
    clamp_window.
    """
    min_size = MIN_WIDTH_WINDOW_FRACTION * (bounds[1] - bounds[0])
    return clamp_window(window, previous, bounds, min_size)


def value_range(series: pd.Series) -> Optional[Span]:
    """Smallest and largest value of a series; None without values."""
    values = series.to_numpy(dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return None
    return float(values.min()), float(values.max())


def widths_between(series: Iterable[pd.Series], years: Span) -> np.ndarray:
    """The widths of all `series` within `years`."""
    low, high = years
    parts = [s[(s.index >= low) & (s.index <= high)] for s in series]
    return pd.concat(parts).dropna().to_numpy(dtype=float)


def width_histogram(
    values: np.ndarray, bounds: Span, bins: int = 30
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Histogram bars of the widths: (lows, heights, lengths), the lengths at most
    0.8.
    """
    counts, edges = np.histogram(values, bins=bins, range=bounds)
    if counts.max(initial=0) > 0:
        counts = counts / counts.max() * 0.8
    return edges[:-1], np.diff(edges), counts
