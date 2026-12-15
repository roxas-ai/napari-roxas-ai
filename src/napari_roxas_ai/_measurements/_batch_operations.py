from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from napari_roxas_ai._jobs import Message, Progress, run_to_end
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._workspace import (
    CELLS,
    METADATA,
    RINGS,
    Key,
    Sample,
    SamplePaths,
    SaveResult,
)

from ._operations import MEASURED_WITH, measure, record_measurement

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


def measure_samples(
    config: dict[str, Any],
    stems: Iterable[str],
    measure_cells: bool = True,
    measure_rings: bool = True,
):
    """
    Measure the samples one after the other, each saved as Save does: what
    changed is written, and the rendered files drawn from it are redrawn.
    Measuring nothing brings the rendered files up to date.

    A sample that fails is reported and skipped.
    """
    measurer = BatchMeasurer(config, measure_cells, measure_rings)
    stems = list(stems)
    total = len(stems)
    processed = 0
    for index, stem in enumerate(stems, 1):
        name = Path(stem).name
        yield Progress(index - 1, total, f"Measuring {name} ({index}/{total})")
        try:
            tasks = measurer.process(stem)
            yield Message(
                f"[Batch Measurements] [{index}/{total}] {name}: "
                f"{', '.join(tasks) or 'Up to date'}"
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
    """Measures and saves single samples, with the options of a batch run."""

    def __init__(
        self,
        config: dict[str, Any],
        measure_cells: bool = True,
        measure_rings: bool = True,
    ):
        self.config = dict(config)
        self.measure_cells = measure_cells
        self.measure_rings = measure_rings

    def process(self, stem: str) -> list[str]:
        """Measure and save one sample, read as the viewer opens it (no
        layers) and saved as Save does. Returns what was done (for the
        log)."""
        sample = run_to_end(Sample.read(SamplePaths(stem)))
        tasks = []
        if self.measure_cells or self.measure_rings:
            tasks.append(self._measure(sample))
        saved = run_to_end(save_sample(sample.snapshot()))
        return tasks + _saved(saved)

    def _measure(self, sample: Sample) -> str:
        """Measure ``sample``, as single measurement does; returns what was
        done (for the log)."""
        metadata = sample.metadata
        cells, rings = sample.content(CELLS), sample.content(RINGS)
        if self.measure_cells and cells is None:
            return "Measurement skipped (no cells file)"
        if self.measure_rings and rings is None:
            return "Measurement skipped (no rings file)"
        if metadata.get(Key.SPATIAL_RESOLUTION) is None:
            raise ValueError("the metadata has no spatial resolution")
        config = {
            **self.config,
            "pixels_per_um": metadata[Key.SPATIAL_RESOLUTION],
            "sample_type": metadata.get(Key.SAMPLE_TYPE) or "conifer",
        }

        if self.measure_cells and self.measure_rings:
            measurement, task = "both", "Cells, Rings"
        elif self.measure_cells:
            measurement, task = "cells", "Cells"
        else:
            measurement, task = "rings", "Rings"
        # The rings need a cells array of the sample's shape only
        cells_data = (
            cells
            if self.measure_cells
            else np.zeros(rings.image_shape, dtype="uint8")
        )
        rings_table = (
            rings.features(metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR))
            if self.measure_rings
            else None
        )
        values_used = {key: sample.fingerprint(key) for key in MEASURED_WITH}
        result = run_to_end(
            measure(
                config,
                measurement,
                cells_data,
                rings_table,
                sample.name,
                file_name=sample.paths.name,
            )
        )
        if result.cells_data is not None:
            # The cleaned cells, which were measured
            sample.set_content(CELLS, result.cells_data)
        record_measurement(sample, result, values_used)
        return task


def _saved(saved: SaveResult) -> list[str]:
    """What saving wrote and drew (for the log)."""
    written = [file.label for file in saved.written if file is not METADATA]
    tasks = [f"Saved {', '.join(written).lower()}"] if written else []
    return tasks + list(saved.notes.values())
