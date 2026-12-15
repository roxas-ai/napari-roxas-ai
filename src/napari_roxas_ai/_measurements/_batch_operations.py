from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._crossdating._reference._loader import ReferenceFile
from napari_roxas_ai._jobs import Message, Progress
from napari_roxas_ai._reader import read_cells_file, read_rings_file
from napari_roxas_ai._saving._outputs import render_reference_plot
from napari_roxas_ai._workspace import (
    CELLS,
    RINGS,
    Data,
    Key,
    SampleMetadata,
    SamplePaths,
    built_from,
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
            measured_rings = rings_add_kwargs["features"]
            rings_add_kwargs["features"] = rings_table
            write_rings_table(paths, rings_table)

        # What the files were measured from (see ``_workspace.files``)
        inputs = {
            key: metadata.fingerprint(key)
            for key in (Key.SPATIAL_RESOLUTION, Key.SAMPLE_TYPE)
        }
        made = []
        if self.measure_cells:
            inputs[Data.CELLS] = CELLS.fingerprint(cells_data)
            made += ["cells_table", "cwt"]
        if self.measure_rings:
            rings_fp = RINGS.fingerprint(measured_rings)
            if rings_fp is not None:
                inputs[Data.RINGS] = rings_fp
            made.append("rings_table")
        records = {}
        for name in made:
            records.update(built_from(name, inputs))
        values[Key.BUILT_FROM] = {
            **(metadata.get(Key.BUILT_FROM) or {}),
            **records,
        }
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
        Redraw the crossdating reference plot of a sample (see
        ``render_reference_plot``), storing the reference series it was
        drawn against.

        Returns what was done (for the log).
        """
        features = self._rings_features(rings)
        image_width = rings[0].shape[1] if rings is not None else 0
        reference_series, message = render_reference_plot(
            paths,
            features,
            image_width,
            SampleMetadata.load(paths),
            reference_file=self._reference_file,
        )
        if reference_series is not None:
            _store_reference_series(paths, reference_series)
        return message


def _store_reference_series(paths: SamplePaths, name: str) -> None:
    metadata = SampleMetadata.load(paths)
    metadata.with_values({Key.REFERENCE_SERIES: name}).save(paths)
