from collections.abc import Iterable
from typing import Optional

import numpy as np
import pandas as pd

# Years shown on either side of the sample series
VIEW_MARGIN_YEARS = 10
# Re-center the view on the sample series if less of it than this is shown
VISIBLE_FRACTION = 0.90
# Fewest years the timeline window can be narrowed to
MIN_WINDOW_YEARS = 2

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

    Without a sample: the whole span. Not chosen yet, or less than
    VISIBLE_FRACTION of the sample visible: the sample with a margin.
    Otherwise: the years shown, within the span.
    """
    if sample is None:
        return span, chosen
    around_sample = around(sample)
    if not chosen or shown is None:
        return around_sample, True

    low, high = shown
    first, last = sample
    if last > first:
        visible = max(0, min(last, high) - max(first, low))
        if visible < VISIBLE_FRACTION * (last - first):
            return around_sample, True
    elif not low <= first <= high:
        return around_sample, True

    min_year, max_year = span
    return (
        low if min_year <= low < max_year else around_sample[0],
        high if min_year < high <= max_year else around_sample[1],
    ), True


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


def clamp_year_window(
    window: Span, previous: Span, bounds: Span
) -> Optional[Span]:
    """
    The year window kept within `bounds`. A move (same width as `previous`)
    stops at the ends; a resize also at MIN_WINDOW_YEARS (None if narrower).
    """
    low, high = window
    bound_low, bound_high = bounds
    width = high - low
    if abs(width - (previous[1] - previous[0])) < 1e-9:
        width = min(width, bound_high - bound_low)
        low = min(max(low, bound_low), bound_high - width)
        return low, low + width
    low, high = max(low, bound_low), min(high, bound_high)
    if high - low < MIN_WINDOW_YEARS:
        return None
    return low, high


def window_centered_on(year: float, window: Span, bounds: Span) -> Span:
    """The year window moved to center on `year`, inside the timeline."""
    half = (window[1] - window[0]) / 2
    return clamp_year_window((year - half, year + half), window, bounds)


def clamp_width_window(window: Span, bounds: Span) -> Optional[Span]:
    """The width window cut to `bounds`; None if nothing is left."""
    low, high = max(window[0], bounds[0]), min(window[1], bounds[1])
    return (low, high) if high > low else None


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
