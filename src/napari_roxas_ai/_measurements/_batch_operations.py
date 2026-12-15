from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image

from napari_roxas_ai._crossdating._reference._loader import ReferenceFile
from napari_roxas_ai._jobs import Message, Progress
from napari_roxas_ai._workspace import (
    ANNOTATED_IMAGE,
    CELLS,
    CELLS_TABLE,
    CWT,
    MEASUREMENT_PARAMETERS,
    METADATA,
    RINGS,
    REFERENCE_PLOT,
    RINGS_TABLE,
    Key,
    Rings,
    SamplePaths,
    SampleSnapshot,
    built_from,
    save_records,
)

from .._utils._version_utils import (
    get_measurement_operator,
    get_software_version,
)
from ._operations import _cells_layer_data, measure_sample

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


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
        tasks = []

        if self.measure_cells or self.measure_rings:
            tasks.append(self._measure(paths, files))

        if self.update_annotated_images or self.update_reference_plots:
            # As measured (its metadata as written)
            sample = self._read(paths, files)
            if self.update_annotated_images:
                tasks.append(self._update_annotated_image(sample))
            if self.update_reference_plots:
                tasks.append(self._update_reference_plot(sample))

        return tasks

    def _measure(
        self, paths: SamplePaths, files: dict[str, Optional[str]]
    ) -> str:
        """
        Measure one sample and save the results.

        Returns what was done (for the log).
        """
        cells_file_path = files["cells"]
        rings_file_path = files["rings"]

        if self.measure_cells and cells_file_path is None:
            return None, "Measurement skipped (no cells file)"
        if self.measure_rings and rings_file_path is None:
            return None, "Measurement skipped (no rings file)"

        metadata = METADATA.read(paths)
        cells_data = rings_data = rings_add_kwargs = None
        if self.measure_cells:
            cells_data = CELLS.read(paths)
        if self.measure_rings:
            rings_data, rings_add_kwargs, _ = RINGS.layer_from(
                RINGS.read(paths), metadata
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

        # The fingerprint of each file written (see ``_workspace.files``)
        written = {}
        if self.measure_cells:
            if cleaned_cells_array is not None:
                cells_data = _cells_layer_data(cells_data, cleaned_cells_array)
            # Cells-only parameters, recorded so the run can be reproduced
            for key in MEASUREMENT_PARAMETERS:
                values[key] = float(self.config[key.value])
            cwt_data["sample_name"] = (
                metadata.get(Key.SAMPLE_NAME) or paths.name
            )
            written.update(
                _write(paths, CWT, cwt_data)
                | _write(paths, CELLS, cells_data)
                | _write(
                    paths,
                    CELLS_TABLE,
                    CELLS_TABLE.format(cells_table, paths.name),
                )
            )

        if self.measure_rings:
            measured_rings = rings_add_kwargs["features"]
            written.update(
                _write(
                    paths,
                    RINGS_TABLE,
                    RINGS_TABLE.format(rings_table, paths.name),
                )
            )

        # What the files were measured from (see ``_workspace.files``)
        inputs = {
            key: metadata.fingerprint(key)
            for key in (Key.SPATIAL_RESOLUTION, Key.SAMPLE_TYPE)
        }
        made = []
        if self.measure_cells:
            inputs[CELLS] = CELLS.fingerprint(cells_data)
            made += [CELLS_TABLE, CWT]
        if self.measure_rings:
            rings_fp = RINGS.fingerprint(Rings.of(measured_rings))
            if rings_fp is not None:
                inputs[RINGS] = rings_fp
            made.append(RINGS_TABLE)
        records = {}
        for file in made:
            records.update(built_from(file, inputs))
        values[Key.BUILT_FROM] = {
            **(metadata.get(Key.BUILT_FROM) or {}),
            **records,
        }
        values.update(save_records(metadata, written))
        METADATA.write(paths, metadata.with_values(values))

        if not self.measure_rings:
            return "Cells"
        return "Cells, Rings" if self.measure_cells else "Rings"

    @staticmethod
    def _read(
        paths: SamplePaths, files: dict[str, Optional[str]]
    ) -> SampleSnapshot:
        """What the rendered files are drawn from: the metadata and the
        rings (the cells are those of the cells file)."""
        contents = {METADATA: METADATA.read(paths)}
        rings = None if files["rings"] is None else RINGS.read(paths)
        if rings is not None:
            contents[RINGS] = rings
        return SampleSnapshot(paths, contents)

    @staticmethod
    def _update_annotated_image(sample: SampleSnapshot) -> str:
        """
        Redraw the annotated image of a sample from its rings.

        Returns what was done (for the log).
        """
        rings = sample.content(RINGS)
        if rings is None or not len(rings.boundaries):
            return "Annotated image skipped (no rings table)"
        return ANNOTATED_IMAGE.draw(sample).note

    def _reference_file(self, path: Path) -> ReferenceFile:
        """A crossdating file, read once."""
        if path not in self._reference_files:
            self._reference_files[path] = ReferenceFile(path)
        return self._reference_files[path]

    def _update_reference_plot(self, sample: SampleSnapshot) -> str:
        """
        Redraw the crossdating reference plot of a sample, storing the
        reference series it was drawn against.

        Returns what was done (for the log).
        """
        drawn = REFERENCE_PLOT.draw(sample, reference_file=self._reference_file)
        reference_series = drawn.values.get(Key.REFERENCE_SERIES)
        if reference_series is not None:
            _store_reference_series(sample.paths, reference_series)
        return drawn.note


def _write(paths: SamplePaths, file, content) -> dict:
    """Write ``content`` to the sample's ``file``; returns its fingerprint
    by file."""
    file.write(paths, content)
    return {file: file.fingerprint(content)}


def _store_reference_series(paths: SamplePaths, name: str) -> None:
    metadata = METADATA.read(paths)
    METADATA.write(paths, metadata.with_values({Key.REFERENCE_SERIES: name}))
