import numpy as np


def year_grid_step(span: float, max_lines: int = 20) -> int:
    """
    Spacing of the major year grid lines: the smallest of 10, 20, 50, 100,
    200, 500, ... years giving at most `max_lines` lines over `span` years.
    """
    step = 10
    while span / step > max_lines:
        # 10 -> 20 -> 50 -> 100 -> 200 -> 500 -> ...
        step = step * 5 // 2 if str(step).startswith("2") else step * 2
    return step


def value_bounds(values: np.ndarray) -> tuple[int, int]:
    """
    Width limits showing `values` with a 10% margin, never below 0; (0, 100)
    without values.
    """
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) == 0:
        return 0, 100
    low, high = float(np.min(values)), float(np.max(values))
    padding = (high - low) * 0.1 if high > low else 10.0
    low = int(np.floor(max(0.0, low - padding)))
    high = int(np.ceil(high + padding))
    return (low, high) if high > low else (low, low + 10)
