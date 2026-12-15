from dataclasses import replace
from typing import Any

import numpy as np
from napari.utils.notifications import show_info

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._workspace import Key, Sample

from ._operations import MeasurementResult, measure


def start_measuring(
    measurement: str,
    config: dict[str, Any],
    cells_layer,
    rings_layer,
    sample: Sample,
) -> JobHandle:
    """
    Measure the sample's "cells", "rings" or "both" in the background; the
    results are the sample's, unsaved until it is saved.
    """
    if measurement in ("both", "cells"):
        cells_data = cells_layer.data
    elif measurement == "rings":
        # The rings need the sample's shape only
        cells_data = np.zeros_like(rings_layer.data)
    else:
        raise ValueError(f"Unknown measurement {measurement!r}")
    rings_table = None if measurement == "cells" else rings_layer.features

    def on_measured(result: MeasurementResult) -> None:
        _apply(result, sample, cells_layer)

    return get_runner().submit(
        Job(
            "Measuring",
            measure,
            args=(config, measurement, cells_data, rings_table, sample.name),
            tags={JobTag.MEASUREMENTS},
        ),
        on_result=on_measured,
    )


def _apply(result: MeasurementResult, sample: Sample, cells_layer) -> None:
    """Give the sample what was measured."""
    if result.cells_data is not None:
        # The cleaned cells, which were measured
        cells_layer.data = result.cells_data
    measurements = sample.measurements
    if result.cells is not None:
        measurements = replace(
            measurements, cells=result.cells, cwt=result.cwt
        )
    if result.rings is not None:
        measurements = replace(measurements, rings=result.rings)
    sample.set_measurements(measurements)
    measured_from = {
        **(sample.metadata.get(Key.MEASURED_FROM) or {}),
        **result.measured_from,
    }
    sample.set({**result.values, Key.MEASURED_FROM: measured_from})
    show_info("Measurements completed. Save the image to keep them.")
