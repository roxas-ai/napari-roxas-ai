from pathlib import Path
from typing import Union

import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import MultipleLocator, StrMethodFormatter
from PIL import Image

from .._analysis._agreement import crossdating_stats
from .._analysis._labels import series_labels
from .._analysis._scales import value_bounds, year_grid_step
from .._analysis._series import shifted_sample

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

# Widest reference plot, kept below the JPEG limit of 65,535 pixels
MAX_REFERENCE_PLOT_WIDTH_PX = 65000


def reference_plot_path(out_dir: Union[str, Path], sample_name: str) -> Path:
    """Where the crossdating reference plot of a sample is saved."""
    return Path(out_dir) / f"{sample_name}_ReferenceSeries.jpg"


def _plotted_years(
    plot_df: pd.DataFrame, shifted: pd.Series
) -> tuple[int, int]:
    """
    Years to plot: the shifted sample and its overlap with the reference, or
    all data without overlap.
    """
    reference = plot_df["reference_series"]
    overlap = reference.index[
        reference.notna() & shifted.reindex(reference.index).notna()
    ].tolist()
    sample_years = shifted.dropna().index.tolist()
    if overlap:
        years = overlap + sample_years
    else:
        years = reference.dropna().index.tolist() + sample_years
    if not years:
        return 0, 0
    return int(min(years)), int(max(years))


def save_crossdating_plot(
    plot_df: pd.DataFrame,
    reference_name: str,
    image_id: str,
    out_path: Union[str, Path],
    total_offset: int = 0,
) -> Path:
    """
    Save the crossdating plot as a JPG, 800 px high and as wide as its
    years need. `plot_df` comes from build_crossdating_plot_df,
    `total_offset` shifts the sample.
    """
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    shifted = shifted_sample(plot_df, total_offset)
    first_year, last_year = _plotted_years(plot_df, shifted)
    labels = series_labels(
        image_id,
        str(reference_name),
        shifted,
        crossdating_stats(plot_df, total_offset),
    )

    # 70 px per year, but never wider than a JPEG can be (a sample far away
    # from its reference would otherwise span thousands of years)
    target_height_px = 800
    target_width_px = min(
        50 + (20 + last_year - first_year) * 70,
        MAX_REFERENCE_PLOT_WIDTH_PX,
    )

    dpi = 100
    fig = Figure(
        figsize=(target_width_px / dpi, target_height_px / dpi),
        dpi=dpi,
        facecolor="black",
    )
    ax = fig.add_subplot(111)
    ax.set_facecolor("black")

    # Fixed pixel margins
    fig.subplots_adjust(
        left=140 / target_width_px,
        right=(target_width_px - 15) / target_width_px,
        top=(target_height_px - 15) / target_height_px,
        bottom=50 / target_height_px,
    )

    years = plot_df.index.to_numpy(dtype=int)
    series = (
        (years + total_offset, plot_df["layer_series"], "red", 3),
        (years, plot_df["reference_series"], "yellow", 2),
        (years, plot_df["average"], "white", 1),
    )
    for (x, y, color, zorder), label in zip(series, labels, strict=False):
        ax.plot(
            x,
            y,
            color=color,
            linestyle="-",
            linewidth=3,
            label=label,
            zorder=zorder,
        )

    ax.set_ylabel("Width (μm)", color="lightgrey", fontsize=20, labelpad=10)
    legend = ax.legend(
        loc="best", facecolor="black", edgecolor="lightgrey", fontsize=20
    )
    for text, (_, _, color, _) in zip(
        legend.get_texts(), series, strict=False
    ):
        text.set_color(color)

    ax.xaxis.set_major_formatter(StrMethodFormatter("{x:.0f}"))
    ax.grid(
        True,
        which="major",
        axis="x",
        linestyle="-",
        alpha=0.5,
        color="lightgrey",
        linewidth=1.5,
    )
    ax.grid(
        True,
        which="minor",
        axis="x",
        linestyle="--",
        alpha=0.3,
        color="lightgrey",
        linewidth=1.0,
    )
    ax.grid(
        True,
        which="major",
        axis="y",
        linestyle="-",
        alpha=0.3,
        color="lightgrey",
        linewidth=1.5,
    )

    # The ROXAS series (or overlap window) +- 10 years
    x_min, x_max = first_year - 10, last_year + 10
    ax.set_xlim(x_min, x_max)
    major_step = year_grid_step(x_max - x_min)
    ax.xaxis.set_major_locator(MultipleLocator(major_step))
    ax.xaxis.set_minor_locator(MultipleLocator(major_step / 2))

    # Widths fitted to the values shown
    visible = pd.concat(
        [
            shifted[(shifted.index >= x_min) & (shifted.index <= x_max)],
            *(
                plot_df[column][
                    (plot_df.index >= x_min) & (plot_df.index <= x_max)
                ]
                for column in ("reference_series", "average")
            ),
        ]
    ).dropna()
    ax.set_ylim(*value_bounds(visible.to_numpy(dtype=float)))

    ax.tick_params(colors="lightgrey", which="both", labelsize=20)
    for spine in ax.spines.values():
        spine.set_color("lightgrey")
        spine.set_linewidth(2)

    fig.savefig(out_path, dpi=dpi, facecolor="black")
    return out_path
