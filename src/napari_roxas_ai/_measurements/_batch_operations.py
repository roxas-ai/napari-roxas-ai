from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._crossdating._analysis._series import ring_width_series
from napari_roxas_ai._crossdating._reference._loader import (
    ReferenceFile,
    find_crossdating_files,
)
from napari_roxas_ai._crossdating._reference._plot_export import (
    reference_plot_path,
    save_crossdating_plot,
)
from napari_roxas_ai._jobs import Message, Progress
from napari_roxas_ai._reader import read_cells_file, read_rings_file
from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR
from napari_roxas_ai._workspace import (
    NO_REFERENCE_SERIES,
    Key,
    SampleMetadata,
    SamplePaths,
)
from napari_roxas_ai._writer import (
    write_cells,
    write_cells_table,
    write_rings_table,
)
from napari_roxas_ai._writer.annotated import save_sample_annotated_image

from .._utils._metadata_keys import MEASUREMENT_PARAMETER_KEYS
from .._utils._version_utils import (
    get_measurement_operator,
    get_software_version,
)
from ._operations import _cells_layer_data, measure_sample
from ._sample_measurer import save_cwt_visualization_json

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

Rings = tuple[np.ndarray, dict]  # (data, add_kwargs) as read from a file


def measure_samples(
    config: dict[str, Any],
    samples: dict[str, dict[str, Optional[str]]],
    measure_cells: bool = True,
    measure_rings: bool = True,
    update_annotated_images: bool = True,
    update_reference_plots: bool = True,
):
    """
    Measure and update the samples one after the other.

    `samples` maps a sample stem to its {"cells": path, "rings": path}. A
    sample that fails is reported and skipped.
    """
    measurer = BatchMeasurer(
        config,
        measure_cells,
        measure_rings,
        update_annotated_images,
        update_reference_plots,
    )
    total = len(samples)
    processed = 0
    for index, (stem, files) in enumerate(samples.items(), 1):
        name = Path(stem).name
        yield Progress(index - 1, total, f"Measuring {name} ({index}/{total})")
        try:
            tasks = measurer.process(stem, files)
            yield Message(
                f"[Batch Measurements] [{index}/{total}] {name}: {', '.join(tasks)}"
            )
            processed += 1
        except Exception as e:  # noqa: BLE001
            yield Message(
                f"[Batch Measurements] [{index}/{total}] Error processing {name}: {e}"
            )

    if total > 0:
        yield Message(
            f"[Batch Measurements] Completed {processed} of {total} file(s) successfully."
        )


class BatchMeasurer:
    """Measures and updates single samples, with the options of a batch run."""

    def __init__(
        self,
        config: dict[str, Any],
        measure_cells: bool = True,
        measure_rings: bool = True,
        update_annotated_images: bool = True,
        update_reference_plots: bool = True,
    ):
        self.config = dict(config)
        self.measure_cells = measure_cells
        self.measure_rings = measure_rings
        self.update_annotated_images = update_annotated_images
        self.update_reference_plots = update_reference_plots

        # Constant for the whole batch run
        self._sw_version = get_software_version()
        self._meas_by = get_measurement_operator()

        # Crossdating files read so far, as most samples of a project share one
        self._reference_files: dict[Path, ReferenceFile] = {}

    def process(self, stem: str, files: dict[str, Optional[str]]) -> list[str]:
        """Measure and update one sample. Returns what was done (for the log)."""
        paths = SamplePaths(stem)
        # The rings as read or measured, shared by the later steps
        rings = None
        tasks = []

        if self.measure_cells or self.measure_rings:
            rings, task = self._measure(paths, files)
            tasks.append(task)

        if self.update_annotated_images:
            rings = rings or self._read_rings(paths, files)
            tasks.append(self._update_annotated_image(paths, rings))

        if self.update_reference_plots:
            rings = rings or self._read_rings(paths, files)
            tasks.append(self._update_reference_plot(paths, rings))

        return tasks

    def _measure(
        self, paths: SamplePaths, files: dict[str, Optional[str]]
    ) -> tuple[Optional[Rings], str]:
        """
        Measure one sample and save the results.

        Returns the rings (data, add_kwargs) of the sample if they were
        measured, and what was done (for the log).
        """
        cells_file_path = files["cells"]
        rings_file_path = files["rings"]

        if self.measure_cells and cells_file_path is None:
            return None, "Measurement skipped (no cells file)"
        if self.measure_rings and rings_file_path is None:
            return None, "Measurement skipped (no rings file)"

        metadata = SampleMetadata.load(paths)
        cells_data = rings_data = rings_add_kwargs = None
        if self.measure_cells:
            cells_data, _, _ = read_cells_file(cells_file_path)
        if self.measure_rings:
            rings_data, rings_add_kwargs, _ = read_rings_file(
                rings_file_path
            )

        if metadata.get(Key.SPATIAL_RESOLUTION) is None:
            raise ValueError("the metadata has no spatial resolution")
        self.config["pixels_per_um"] = metadata[Key.SPATIAL_RESOLUTION]
        self.config["sample_type"] = (
            metadata.get(Key.SAMPLE_TYPE) or "conifer"
        )

        if self.measure_cells and self.measure_rings:
            measurement = "both"
        elif self.measure_cells:
            measurement = "cells"
        else:
            measurement = "rings"
        if self.measure_cells:
            cells_array = cells_data.astype("uint8") * 255
        else:
            # The rings need the sample's shape only
            cells_array = np.zeros_like(rings_data, dtype="uint8")
        cells_table, rings_table, cleaned_cells_array, cwt_data = (
            measure_sample(
                self.config,
                measurement,
                cells_array,
                rings_add_kwargs["features"] if self.measure_rings else None,
            )
        )

        # One timestamp per sample, shared by its cells and rings output
        values = {
            Key.MEAS_CREATED_AT: datetime.now().isoformat(),
            Key.SW_VERSION: self._sw_version,
            Key.MEAS_BY: self._meas_by,
        }

        if self.measure_cells:
            if cleaned_cells_array is not None:
                cells_data = _cells_layer_data(cells_data, cleaned_cells_array)
            # Cells-only parameters, recorded so the run can be reproduced
            for key in MEASUREMENT_PARAMETER_KEYS:
                values[Key(key)] = float(self.config[key])
            cwt_data["sample_name"] = (
                metadata.get(Key.SAMPLE_NAME) or paths.name
            )
            save_cwt_visualization_json(paths.cwt, cwt_data)
            write_cells(paths, cells_data)
            write_cells_table(paths, cells_table)

        if self.measure_rings:
            rings_add_kwargs["features"] = rings_table
            write_rings_table(paths, rings_table)

        metadata.with_values(values).save(paths)

        if not self.measure_rings:
            return None, "Cells"
        task = "Cells, Rings" if self.measure_cells else "Rings"
        return (rings_data, rings_add_kwargs), task

    @staticmethod
    def _read_rings(
        paths: SamplePaths, files: dict[str, Optional[str]]
    ) -> Optional[Rings]:
        """Read the rings of a sample, None if it has none."""
        if files["rings"] is None:
            return None
        rings_data, rings_add_kwargs, _ = read_rings_file(files["rings"])
        return rings_data, rings_add_kwargs

    @staticmethod
    def _rings_features(rings: Optional[Rings]) -> Optional[pd.DataFrame]:
        """The rings table, None if there is none or it is empty."""
        if rings is None:
            return None
        features = rings[1].get("features")
        if features is None or features.empty:
            return None
        return features

    def _update_annotated_image(
        self, paths: SamplePaths, rings: Optional[Rings]
    ) -> str:
        """
        Redraw the annotated image of a sample from its rings table.

        Returns what was done (for the log).
        """
        features = self._rings_features(rings)
        if features is None:
            return "Annotated image skipped (no rings table)"
        if save_sample_annotated_image(paths, features) is None:
            return "Annotated image skipped (no scan file)"
        return "Annotated image"

    def _reference_file(self, path: Path) -> ReferenceFile:
        """A crossdating file, read once."""
        if path not in self._reference_files:
            self._reference_files[path] = ReferenceFile(path)
        return self._reference_files[path]

    def _update_reference_plot(
        self, paths: SamplePaths, rings: Optional[Rings]
    ) -> str:
        """
        Redraw the crossdating reference plot of a sample.

        The sample is plotted as dated by the outmost complete ring year of its
        metadata, against its stored reference series. A sample without one
        ("NA") is plotted against the series that matches it best, as found by
        the automatic alignment of the visual crossdating. Samples without a
        crossdating file are skipped.

        Returns what was done (for the log).
        """
        features = self._rings_features(rings)
        if (
            features is None
            or "YEAR" not in features.columns
            or "cells_above" not in features.columns
        ):
            return "Reference plot skipped (no rings table)"

        rings_data, _ = rings
        metadata = SampleMetadata.load(paths)
        resolution = metadata.get(Key.SPATIAL_RESOLUTION)
        if resolution is None:
            return "Reference plot skipped (no spatial resolution)"

        stored = metadata.get(Key.REFERENCE_SERIES)
        crossdating_files = find_crossdating_files(paths.base.parent)
        if not crossdating_files:
            if stored is None:
                _store_reference_series(paths, NO_REFERENCE_SERIES)
            return "Reference plot skipped (no crossdating file)"

        width_series = ring_width_series(
            features,
            metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
            or UNDATED_OUTMOST_YEAR,
            rings_data.shape[1],
            resolution,
        )

        plot = self._stored_reference_plot_df(
            stored, crossdating_files, width_series
        )
        sample_name = metadata.get(Key.SAMPLE_NAME) or paths.name
        best_match = plot is None
        if best_match:
            plot = self._best_matching_plot_df(
                crossdating_files, sample_name, width_series
            )
        if plot is None:
            if stored != NO_REFERENCE_SERIES:
                _store_reference_series(paths, NO_REFERENCE_SERIES)
            return "Reference plot skipped (no matching reference series)"

        reference_name, plot_df = plot
        if stored != reference_name:
            _store_reference_series(paths, reference_name)

        save_crossdating_plot(
            plot_df,
            reference_name,
            sample_name,
            reference_plot_path(paths.base.parent, sample_name),
        )
        if best_match:
            return f"Reference plot ({reference_name}, best match)"
        return f"Reference plot ({reference_name})"

    def _stored_reference_plot_df(
        self,
        reference_series: Optional[str],
        crossdating_files: list[Path],
        width_series: pd.Series,
    ) -> Optional[tuple[str, pd.DataFrame]]:
        """Plot data against the stored reference series, if it is found."""
        if (
            not isinstance(reference_series, str)
            or reference_series == NO_REFERENCE_SERIES
        ):
            return None
        for path in crossdating_files:
            reference_file = self._reference_file(path)
            if reference_series in reference_file.series_names:
                return reference_series, reference_file.plot_df(
                    reference_series, width_series
                )
        return None

    def _best_matching_plot_df(
        self,
        crossdating_files: list[Path],
        sample_name: str,
        width_series: pd.Series,
    ) -> Optional[tuple[str, pd.DataFrame]]:
        """
        Plot data against the reference series whose name matches the sample name.
        """
        for path in crossdating_files:
            reference_file = self._reference_file(path)
            matching = reference_file.matching_series(sample_name)
            if matching:
                return matching[0], reference_file.plot_df(matching[0], width_series)
        return None


def _store_reference_series(paths: SamplePaths, name: str) -> None:
    metadata = SampleMetadata.load(paths)
    metadata.with_values({Key.REFERENCE_SERIES: name}).save(paths)
