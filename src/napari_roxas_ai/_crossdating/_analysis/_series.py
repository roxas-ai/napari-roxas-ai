from typing import Optional

import numpy as np
import pandas as pd


def ring_width_series(
    rings_features: pd.DataFrame,
    outmost_year: int,
    image_width: int,
    spatial_resolution: float,
) -> Optional[pd.Series]:
    """
    Ring widths (µm) of a sample by year, its last ring at `outmost_year`.

    Disabled rings are NaN. None if the table has no "cells_above" column.
    """
    layer_df = rings_features.set_index("YEAR").copy()

    if "cells_above" not in layer_df.columns:
        return None

    # Sort by year to ensure correct diff
    layer_df = layer_df.sort_index()

    # The first value in cells_above is the area above the first ring.
    # The ring width for year Y is cells_above(Y) - cells_above(Y-1).
    idx = layer_df.columns.get_loc("cells_above")
    layer_df.iloc[1:, idx] = np.diff(layer_df["cells_above"].values)

    # Disabled years are NaN, so they are not plotted
    if "enabled" in layer_df.columns:
        layer_df.loc[~layer_df["enabled"].astype(bool), "cells_above"] = np.nan

    # Align the years with the outmost complete ring year of the metadata
    if not layer_df.empty:
        current_outmost_year = layer_df.index.max()
        if current_outmost_year != outmost_year:
            year_offset = int(outmost_year - current_outmost_year)
            layer_df.index = (layer_df.index + year_offset).astype(int)

    # Width: total area (pixels) / (image width * scale factor)
    return layer_df["cells_above"] / (image_width * spatial_resolution)


def build_crossdating_plot_df(
    crossdating_dataframe: pd.DataFrame,
    reference_column: str,
    width_series: pd.Series,
) -> pd.DataFrame:
    """
    One table by year with the columns "reference_series", "average" and
    "layer_series". `crossdating_dataframe` needs the "average" column
    (see ReferenceFile).
    """
    plot_df = pd.DataFrame(index=crossdating_dataframe.index)
    plot_df["reference_series"] = crossdating_dataframe[reference_column]
    plot_df["average"] = crossdating_dataframe.get(
        "average", pd.Series(dtype=float)
    )

    # The sample may cover other years than the reference (e.g. prehistoric)
    plot_df = plot_df.join(
        width_series.rename("layer_series"), how="outer", sort=True
    )
    plot_df.index.name = "YEAR"

    # Integer, sorted years: mixed or unsorted indices misalign the plots
    plot_df.index = plot_df.index.astype(int)
    return plot_df.sort_index()


def shifted_sample(plot_df: pd.DataFrame, offset: int) -> pd.Series:
    """The sample's widths, indexed by its years shifted by `offset`."""
    shifted = plot_df["layer_series"].copy()
    shifted.index = shifted.index + offset
    return shifted
