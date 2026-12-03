import numpy as np
import pandas as pd

from ._agreement import CrossdatingStats


def roxas_period(shifted_layer_series: pd.Series) -> str:
    """First and last year of the sample, e.g. "1878-1962"."""
    roxas_years = shifted_layer_series.dropna().index
    if len(roxas_years) == 0:
        return "no data"
    return f"{int(roxas_years.min())}-{int(roxas_years.max())}"


def series_labels(
    sample_name: str,
    reference_name: str,
    shifted: pd.Series,
    stats: CrossdatingStats,
) -> tuple[str, str, str]:
    """Legend entries of the sample, the reference and the average."""

    def scores(r: float, glk: float) -> str:
        if np.isnan(r):
            return ""
        glk_text = f", glk={glk:.0f}" if not np.isnan(glk) else ""
        return f": r={r:.3f}{glk_text}"

    return (
        f"RXS: {sample_name} ({roxas_period(shifted)})",
        f"{reference_name}{scores(stats.r_reference, stats.glk_reference)}",
        f"Average{scores(stats.r_average, stats.glk_average)}",
    )
