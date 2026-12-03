import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._crossdating._analysis._overlaps import find_best_overlaps


def _plot_df(
    sample_start, sample_vals, ref_years, ref_vals, average_vals=None
):
    sample = pd.Series(
        sample_vals,
        index=np.arange(sample_start, sample_start + len(sample_vals)),
    )
    reference = pd.Series(ref_vals, index=ref_years)
    average = (
        reference
        if average_vals is None
        else pd.Series(average_vals, index=ref_years)
    )
    years = sorted(set(sample.index) | set(reference.index))
    return pd.DataFrame(
        {
            "layer_series": sample.reindex(years),
            "reference_series": reference.reindex(years),
            "average": average.reindex(years),
        },
        index=years,
    )


def test_best_overlap_with_reference_or_mean():
    """The reference and the mean of all series can match at different years."""
    years = np.arange(2000, 2020)
    sample_vals = np.array(
        [10.0, 15.0, 12.0, 18.0, 20.0, 25.0, 22.0, 28.0, 30.0, 35.0]
    )
    reference = np.random.RandomState(42).randn(len(years))
    reference[5:15] = sample_vals * 2 + 5  # 2005-2014
    average = np.random.RandomState(99).randn(len(years))
    average[10:20] = sample_vals * 3 + 10  # 2010-2019
    plot_df = _plot_df(2000, sample_vals, years, reference, average)

    best = find_best_overlaps(plot_df, count=4, use_mean=False)[0]
    assert (best.start_year, best.end_year) == (2005, 2014)
    assert best.corr == pytest.approx(1.0)

    best = find_best_overlaps(plot_df, count=4, use_mean=True)[0]
    assert (best.start_year, best.end_year) == (2010, 2019)
    assert best.corr == pytest.approx(1.0)


def test_overlaps_are_best_first_and_limited_to_count():
    rng = np.random.RandomState(3)
    plot_df = _plot_df(
        5000, rng.rand(24), np.arange(1000, 1100), rng.rand(100)
    )

    overlaps = find_best_overlaps(plot_df, count=3)
    assert len(overlaps) == 3
    assert [o.corr for o in overlaps] == sorted(
        (o.corr for o in overlaps), reverse=True
    )


@pytest.mark.parametrize("overhang_at", ["start", "end"])
def test_overlap_with_sample_sticking_out_of_reference(overhang_at):
    """
    The sample may stick out beyond either end of the reference by up to a
    third of its length; r and glk are computed over the overlap.
    """
    rng = np.random.RandomState(0)
    true_vals = rng.rand(130) * 100
    # 24 values, 8 of them outside the reference (min overlap = 16)
    if overhang_at == "start":
        ref_years, ref_vals = np.arange(1008, 1130), true_vals[8:]
    else:
        ref_years, ref_vals = np.arange(900, 1016), true_vals[:116]
    sample_vals = (
        true_vals[:24] if overhang_at == "start" else true_vals[100:124]
    )

    # The sample is dated somewhere else entirely; it truly covers 1000-1023
    best = find_best_overlaps(
        _plot_df(5000, sample_vals, ref_years, ref_vals), count=4
    )[0]

    assert (best.start_year, best.end_year) == (1000, 1023)
    assert best.corr == pytest.approx(1.0)
    assert best.glk == pytest.approx(100.0)


def test_overlaps_require_minimum_overlap():
    """Positions overlapping less than max(5, ceil(2/3 * n)) are skipped."""
    rng = np.random.RandomState(1)
    plot_df = _plot_df(
        5000, rng.rand(24), np.arange(1000, 1100), rng.rand(100)
    )

    overlaps = find_best_overlaps(plot_df, count=1000)

    # 77 fully contained positions plus 8 sticking out at each end
    assert len(overlaps) == (100 - 24 + 1) + 2 * 8
    assert min(o.start_year for o in overlaps) == 1000 - 8
    assert max(o.end_year for o in overlaps) == 1099 + 8


def test_overlap_with_sample_longer_than_reference():
    """A reference shorter than the sample still yields overlaps."""
    true_vals = np.random.RandomState(2).rand(30)
    # 30 values, minimum overlap 20, reference holds values 5 to 26
    plot_df = _plot_df(5000, true_vals, np.arange(1005, 1027), true_vals[5:27])

    best = find_best_overlaps(plot_df, count=4)[0]

    assert (best.start_year, best.end_year) == (1000, 1029)
    assert best.corr == pytest.approx(1.0)


def test_too_short_sample_has_no_overlaps():
    plot_df = _plot_df(
        5000, [1.0, 2.0, 3.0, 4.0], np.arange(1000, 1100), np.random.rand(100)
    )
    assert find_best_overlaps(plot_df) == []
