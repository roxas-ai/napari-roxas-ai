from unittest.mock import patch

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._crossdating._analysis._series import (
    build_crossdating_plot_df,
)
from napari_roxas_ai._crossdating._reference import _plot_export as module


def test_saved_plot_size_follows_the_overlap(tmp_path):
    """800 px high, 70 px per year of the overlap plus a 10-year margin on each side."""
    years = np.arange(1995, 2016)
    layer_series = pd.Series(np.nan, index=years)
    layer_series.loc[2000:2010] = 50.0
    reference = pd.Series(np.nan, index=years)
    reference.loc[1998:2012] = 60.0
    average = pd.Series(np.nan, index=years)
    average.loc[1998:2012] = 55.0
    plot_df = pd.DataFrame(
        {
            "layer_series": layer_series,
            "reference_series": reference,
            "average": average,
        },
        index=years,
    )

    out_path = module.save_crossdating_plot(
        plot_df,
        "RAL16A",
        "TEST_SAMPLE",
        module.reference_plot_path(tmp_path, "TEST_SAMPLE"),
    )

    assert out_path == tmp_path / "TEST_SAMPLE_ReferenceSeries.jpg"
    with Image.open(out_path) as image:
        # Overlap 2000-2010: 50 + (20 + 10) * 70
        assert image.size == (50 + (20 + 2010 - 2000) * 70, 800)


def test_saved_plot_spans_roxas_series_beyond_reference(tmp_path):
    """The saved plot shows the whole ROXAS series, also outside the overlap."""
    reference_years = np.arange(1432, 1652)
    crossdating = pd.DataFrame(
        {"REF": np.random.RandomState(3).rand(len(reference_years))},
        index=reference_years,
    )
    crossdating["average"] = crossdating["REF"]
    widths = pd.Series(
        np.random.RandomState(4).rand(24), index=np.arange(1425, 1449)
    )
    plot_df = build_crossdating_plot_df(crossdating, "REF", widths)

    from matplotlib.axes import Axes

    xlims, labels = [], []
    set_xlim, legend = Axes.set_xlim, Axes.legend

    def record_xlim(ax, *args, **kwargs):
        xlims.append(args)
        return set_xlim(ax, *args, **kwargs)

    def record_legend(ax, *args, **kwargs):
        labels.extend(ax.get_legend_handles_labels()[1])
        return legend(ax, *args, **kwargs)

    with (
        patch.object(Axes, "set_xlim", record_xlim),
        patch.object(Axes, "legend", record_legend),
    ):
        module.save_crossdating_plot(
            plot_df, "REF", "S1", tmp_path / "S1_ReferenceSeries.jpg"
        )

    assert xlims[0] == (1425 - 10, 1448 + 10)
    assert labels[0] == "RXS: S1 (1425-1448)"
