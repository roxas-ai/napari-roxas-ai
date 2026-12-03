import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._crossdating._analysis._agreement import crossdating_stats
from napari_roxas_ai._crossdating._analysis._labels import roxas_period


def _plot_df(
    sample: pd.Series, reference: pd.Series, average: pd.Series
) -> pd.DataFrame:
    years = sorted(set(sample.index) | set(reference.index))
    return pd.DataFrame(
        {
            "layer_series": sample.reindex(years),
            "reference_series": reference.reindex(years),
            "average": average.reindex(years),
        },
        index=years,
    )


def test_legend_shows_whole_roxas_period_beyond_reference():
    """The legend shows all years of the shifted sample, not only the overlap."""
    shifted = pd.Series(np.arange(24.0), index=np.arange(1425, 1449))
    assert roxas_period(shifted) == "1425-1448"
    assert roxas_period(pd.Series([np.nan], index=[1])) == "no data"


def test_stats_follow_the_offset():
    """Shifted onto the matching years, the sample agrees fully with the reference."""
    values = np.random.RandomState(0).rand(30)
    reference = pd.Series(values, index=np.arange(1900, 1930))
    sample = pd.Series(values[10:20], index=np.arange(1950, 1960))
    plot_df = _plot_df(sample, reference, reference * 2)

    aligned = crossdating_stats(plot_df, offset=1910 - 1950)
    assert aligned.r_reference == pytest.approx(1.0)
    assert aligned.glk_reference == pytest.approx(100.0)
    assert aligned.r_average == pytest.approx(1.0)

    # Not overlapping: no agreement to tell
    apart = crossdating_stats(plot_df, offset=0)
    assert np.isnan(apart.r_reference) and np.isnan(apart.glk_reference)
