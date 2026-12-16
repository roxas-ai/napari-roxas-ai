"""
The crossdating reference plot of a sample (``<sample>_ReferenceSeries.jpg``):
its ring widths against its reference series.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import pandas as pd

from napari_roxas_ai._crossdating._analysis._series import ring_width_series
from napari_roxas_ai._crossdating._reference._loader import (
    ReferenceFile,
    find_crossdating_files,
    read_reference_file,
)
from napari_roxas_ai._crossdating._reference._plot_export import (
    save_crossdating_plot,
)
from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR

from ..keys import NO_REFERENCE_SERIES, Key
from ..metadata import SampleMetadata
from ..paths import SamplePaths
from .base import Drawn, OutsideInput, RenderedFile
from .rings import RingsFile

if TYPE_CHECKING:
    from ..sample import SampleSnapshot


@dataclass(frozen=True)
class CrossdatingFiles(OutsideInput):
    """The crossdating files a sample is plotted against: those of the
    closest directory having any (see ``find_crossdating_files``). Edited,
    added or removed, the reference plot is redrawn."""

    def fingerprint(self, paths: SamplePaths) -> str | None:
        found = find_crossdating_files(paths.base.parent)
        if not found:
            return None
        digest = hashlib.sha256()
        for path in found:
            digest.update(path.name.encode())
            digest.update(_content_fingerprint(path).encode())
        return digest.hexdigest()


def _content_fingerprint(path: Path) -> str:
    stat = path.stat()
    return _hash_file(path, stat.st_mtime_ns, stat.st_size)


@lru_cache(maxsize=32)
def _hash_file(path: Path, mtime_ns: int, size: int) -> str:
    """The content hash of a file, computed again only once it changed (a
    project's samples share their crossdating files)."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


@dataclass(frozen=True, kw_only=True)
class ReferencePlotFile(RenderedFile):
    """The ring widths against the reference series (see
    ``render_reference_plot``). Drawing it finds the reference series of a
    sample without one: the best match."""

    rings: RingsFile

    def draw(self, sample: SampleSnapshot) -> Drawn:
        rings = sample.content(self.rings)
        has_rings = rings is not None and len(rings.boundaries)
        reference_series, note = render_reference_plot(
            sample.paths,
            (
                rings.features(
                    sample.metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
                )
                if has_rings
                else None
            ),
            rings.image_shape[1] if has_rings else 0,
            sample.metadata,
        )
        if reference_series is None:
            return Drawn(note)
        return Drawn(note, {Key.REFERENCE_SERIES: reference_series})


def render_reference_plot(
    paths: SamplePaths,
    rings: pd.DataFrame | None,
    image_width: int,
    metadata: SampleMetadata,
) -> tuple[str | None, str]:
    """
    Draw the crossdating reference plot of a sample.

    The sample is plotted as dated by its outmost complete ring year,
    against its reference series. A sample without one ("NA") is plotted
    against the series that matches it best, as the automatic alignment of
    the visual crossdating finds it. Samples without a crossdating file are
    skipped.

    Returns the reference series the sample should now have (None if it
    keeps its own) and what was done (for the log).
    """
    if (
        rings is None
        or "YEAR" not in rings.columns
        or "cells_above" not in rings.columns
    ):
        return None, "Reference plot skipped (no rings table)"

    resolution = metadata.get(Key.SPATIAL_RESOLUTION)
    if resolution is None:
        return None, "Reference plot skipped (no spatial resolution)"

    stored = metadata.get(Key.REFERENCE_SERIES)
    crossdating_files = find_crossdating_files(paths.base.parent)
    if not crossdating_files:
        new = NO_REFERENCE_SERIES if stored is None else None
        return new, "Reference plot skipped (no crossdating file)"

    width_series = ring_width_series(
        rings,
        metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR) or UNDATED_OUTMOST_YEAR,
        image_width,
        resolution,
    )
    files = [read_reference_file(path) for path in crossdating_files]
    plot = _stored_plot_df(stored, files, width_series)
    sample_name = metadata.get(Key.SAMPLE_NAME) or paths.name
    best_match = plot is None
    if best_match:
        plot = _best_matching_plot_df(files, sample_name, width_series)
    if plot is None:
        new = NO_REFERENCE_SERIES if stored != NO_REFERENCE_SERIES else None
        return new, "Reference plot skipped (no matching reference series)"

    reference_name, plot_df = plot
    save_crossdating_plot(
        plot_df, reference_name, sample_name, paths.reference_plot
    )
    new = reference_name if stored != reference_name else None
    if best_match:
        return new, f"Reference plot ({reference_name}, best match)"
    return new, f"Reference plot ({reference_name})"


def _stored_plot_df(
    reference_series: str | None,
    files: list[ReferenceFile],
    width_series: pd.Series,
) -> tuple[str, pd.DataFrame] | None:
    """Plot data against the stored reference series, if it is found."""
    if (
        not isinstance(reference_series, str)
        or reference_series == NO_REFERENCE_SERIES
    ):
        return None
    for reference_file in files:
        if reference_series in reference_file.series_names:
            return reference_series, reference_file.plot_df(
                reference_series, width_series
            )
    return None


def _best_matching_plot_df(
    files: list[ReferenceFile], sample_name: str, width_series: pd.Series
) -> tuple[str, pd.DataFrame] | None:
    """Plot data against the reference series whose name matches the
    sample name."""
    for reference_file in files:
        matching = reference_file.matching_series(sample_name)
        if matching:
            return matching[0], reference_file.plot_df(
                matching[0], width_series
            )
    return None
