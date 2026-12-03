from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._series import shifted_sample


def calculate_glk(ref: np.ndarray, rox: np.ndarray) -> float:
    """
    Gleichläufigkeit (GLK) in percent: how often the year-to-year changes of
    two series go the same way.
    """
    k = len(ref)
    if k < 2:
        return np.nan

    # Directions of change: Ref(i) - Ref(i-1)
    d_ref = np.diff(ref)
    d_rox = np.diff(rox)

    # 0.5 if up, -0.5 if down, 0 if flat
    iref = np.zeros_like(d_ref, dtype=float)
    iref[d_ref > 0] = 0.5
    iref[d_ref < 0] = -0.5

    irox = np.zeros_like(d_rox, dtype=float)
    irox[d_rox > 0] = 0.5
    irox[d_rox < 0] = -0.5

    glk = np.sum(np.abs(iref + irox)) / (k - 1)

    # As a percentage (0-100)
    return glk * 100


@dataclass(frozen=True)
class CrossdatingStats:
    """Correlation (r) and GLK of the sample with the reference and with the average."""

    r_reference: float = np.nan
    glk_reference: float = np.nan
    r_average: float = np.nan
    glk_average: float = np.nan


def crossdating_stats(
    plot_df: pd.DataFrame, offset: int = 0
) -> CrossdatingStats:
    """
    Agreement of the sample shifted by `offset`, over the years it overlaps
    each series.
    """
    sample = shifted_sample(plot_df, offset).rename("sample")
    table = pd.concat(
        [plot_df["reference_series"], sample, plot_df["average"]], axis=1
    )

    def agreement(column: str) -> tuple[float, float]:
        overlap = table[column].notna() & table["sample"].notna()
        if not overlap.any():
            return np.nan, np.nan
        r = table[column].corr(table["sample"])
        glk = calculate_glk(
            table.loc[overlap, column].to_numpy(),
            table.loc[overlap, "sample"].to_numpy(),
        )
        return float(r), float(glk)

    r_reference, glk_reference = agreement("reference_series")
    r_average, glk_average = agreement("average")
    return CrossdatingStats(r_reference, glk_reference, r_average, glk_average)
