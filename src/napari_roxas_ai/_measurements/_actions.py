from typing import Any

import numpy as np
from napari.utils.notifications import show_info

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._workspace import Key, Sample, built_from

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
    # The metadata values measured with (the measurement config's)
    values_used = {key: sample.fingerprint(key) for key in _MEASURED_WITH}

    def on_measured(result: MeasurementResult) -> None:
        _apply(result, sample, cells_layer, values_used)

    return get_runner().submit(
        Job(
            "Measuring",
            measure,
            args=(config, measurement, cells_data, rings_table, sample.name),
            kwargs={"file_name": sample.paths.name},
            tags={JobTag.MEASUREMENTS},
        ),
        on_result=on_measured,
    )


# The metadata values the measurement config takes
_MEASURED_WITH = (Key.SPATIAL_RESOLUTION, Key.SAMPLE_TYPE)


def _apply(
    result: MeasurementResult, sample: Sample, cells_layer, values_used
) -> None:
    """Give the sample what was measured, and record what from."""
    if result.cells_data is not None:
        # The cleaned cells, which were measured
        cells_layer.data = result.cells_data
    sample.set_measurements(sample.measurements.updated(result.measurements))
    inputs = {**result.inputs, **values_used}
    records = {}
    for name, value in (
        ("cells_table", result.cells),
        ("cwt", result.cwt),
        ("rings_table", result.rings),
    ):
        if value is not None:
            records.update(built_from(name, inputs))
    recorded = {**(sample.metadata.get(Key.BUILT_FROM) or {}), **records}
    sample.set({**result.values, Key.BUILT_FROM: recorded})
    show_info("Measurements completed. Save the image to keep them.")
