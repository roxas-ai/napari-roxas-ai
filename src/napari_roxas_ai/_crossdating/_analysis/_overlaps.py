import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

from ._agreement import calculate_glk


@dataclass(frozen=True)
class Overlap:
    """
    A position of the sample along the reference: its first and last year and
    its agreement there.
    """

    start_year: int
    end_year: int
    corr: float
    glk: float

    def offset_for(self, outmost_year: int) -> int:
        """Years to shift a sample whose last ring is `outmost_year` to get here."""
        return self.end_year - outmost_year


def find_best_overlaps(
    plot_df: pd.DataFrame, count: int = 3, use_mean: bool = False
) -> list[Overlap]:
    """
    The `count` positions of the sample with the highest correlation to the
    reference (or the average), best first.

    The sample may extend beyond the reference as long as at least
    max(5, ceil(2/3 * n_sample)) of its rings overlap it. r and GLK are
    computed over the overlap.
    """
    series_key = "average" if use_mean else "reference_series"
    if series_key not in plot_df.columns:
        return []

    sample_vals = (
        plot_df["layer_series"].dropna().sort_index().to_numpy(dtype=float)
    )
    reference_series = plot_df[series_key].dropna().sort_index()
    ref_vals = reference_series.to_numpy(dtype=float)
    ref_years = reference_series.index.to_numpy()

    n_sample = len(sample_vals)
    n_ref = len(ref_vals)

    min_overlap = max(5, math.ceil(2 * n_sample / 3))
    if n_sample < 5 or n_ref < min_overlap:
        return []

    def year_at(position: int) -> int:
        # Year at a position along the reference, extended past either end
        if position < 0:
            return int(ref_years[0]) + position
        if position >= n_ref:
            return int(ref_years[-1]) + position - (n_ref - 1)
        return int(ref_years[position])

    # Position of the sample's first value along the reference: from
    # sticking out at the start to sticking out at the end
    overlaps = []
    for start in range(min_overlap - n_sample, n_ref - min_overlap + 1):
        ref_lo = max(start, 0)
        ref_hi = min(start + n_sample, n_ref)
        if ref_hi - ref_lo < min_overlap:
            continue

        ref_window = ref_vals[ref_lo:ref_hi]
        sample_window = sample_vals[ref_lo - start : ref_hi - start]

        ref_centered = ref_window - ref_window.mean()
        sample_centered = sample_window - sample_window.mean()
        denominator = np.sqrt(
            np.sum(ref_centered**2) * np.sum(sample_centered**2)
        )
        if denominator == 0:
            continue
        corr = np.sum(ref_centered * sample_centered) / denominator

        overlaps.append(
            Overlap(
                start_year=year_at(start),
                end_year=year_at(start + n_sample - 1),
                corr=float(corr),
                glk=float(calculate_glk(ref_window, sample_window)),
            )
        )

    overlaps.sort(key=lambda overlap: overlap.corr, reverse=True)
    return overlaps[:count]
