from collections.abc import Iterable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image

from napari_roxas_ai._jobs import Message, Progress, run_to_end
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._workspace import (
    CELLS,
    CELLS_TABLE,
    CWT,
    MEASUREMENT_PARAMETERS,
    METADATA,
    RINGS,
    RINGS_TABLE,
    HeldFile,
    Key,
    SamplePaths,
    SampleSnapshot,
    SaveResult,
    built_from,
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

        # Constant for the whole batch run
        self._sw_version = get_software_version()
        self._meas_by = get_measurement_operator()

    def process(self, stem: str) -> list[str]:
        """Measure and save one sample. Returns what was done (for the
        log)."""
        sample = SampleSnapshot.read(SamplePaths(stem))
        made, tasks = {}, []
        if self.measure_cells or self.measure_rings:
            made, task = self._measure(sample)
            tasks.append(task)
        saved = run_to_end(save_sample(sample.with_contents(made)))
        return tasks + _saved(saved)

    def _measure(
        self, sample: SampleSnapshot
    ) -> tuple[dict[HeldFile, Any], str]:
        """What measuring ``sample`` made (the content of each file, the
        metadata with the run's values), and what was done (for the log)."""
        paths, metadata = sample.paths, sample.metadata
        cells, rings = sample.content(CELLS), sample.content(RINGS)
        if self.measure_cells and cells is None:
            return {}, "Measurement skipped (no cells file)"
        if self.measure_rings and rings is None:
            return {}, "Measurement skipped (no rings file)"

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
            cells_array = cells.astype("uint8") * 255
        else:
            # The rings need the sample's shape only
            cells_array = np.zeros(rings.image_shape, dtype="uint8")
        cells_table, rings_table, cleaned_cells_array, cwt_data = (
            measure_sample(
                self.config,
                measurement,
                cells_array,
                (
                    rings.features(
                        metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
                    )
                    if self.measure_rings
                    else None
                ),
            )
        )

        # One timestamp per sample, shared by its cells and rings output
        values = {
            Key.MEAS_CREATED_AT: datetime.now().isoformat(),
            Key.SW_VERSION: self._sw_version,
            Key.MEAS_BY: self._meas_by,
        }
        # What the files are measured from (see ``_workspace.files``)
        inputs = {
            key: metadata.fingerprint(key)
            for key in (Key.SPATIAL_RESOLUTION, Key.SAMPLE_TYPE)
        }
        made = {}
        if self.measure_cells:
            if cleaned_cells_array is not None:
                cells = _cells_layer_data(cells, cleaned_cells_array)
            made[CELLS] = cells
            inputs[CELLS] = CELLS.fingerprint(cells)
            # Cells-only parameters, recorded so the run can be reproduced
            for key in MEASUREMENT_PARAMETERS:
                values[key] = float(self.config[key.value])
            cwt_data["sample_name"] = (
                metadata.get(Key.SAMPLE_NAME) or paths.name
            )
            made[CWT] = cwt_data
            made[CELLS_TABLE] = CELLS_TABLE.format(cells_table, paths.name)
        if self.measure_rings:
            rings_fp = sample.fingerprint(RINGS)
            if rings_fp is not None:
                inputs[RINGS] = rings_fp
            made[RINGS_TABLE] = RINGS_TABLE.format(rings_table, paths.name)

        records = {}
        for file in (CELLS_TABLE, CWT, RINGS_TABLE):
            if file in made:
                records.update(built_from(file, inputs))
        values[Key.BUILT_FROM] = {
            **(metadata.get(Key.BUILT_FROM) or {}),
            **records,
        }
        made[METADATA] = metadata.with_values(values)
        if not self.measure_rings:
            return made, "Cells"
        return made, "Cells, Rings" if self.measure_cells else "Rings"


def _saved(saved: SaveResult) -> list[str]:
    """What saving wrote and drew (for the log)."""
    written = [file.label for file in saved.written if file is not METADATA]
    tasks = [f"Saved {', '.join(written).lower()}"] if written else []
    return tasks + list(saved.notes.values())
