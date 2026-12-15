from typing import Any

import numpy as np
from napari.utils.notifications import show_info

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._workspace import CELLS, RINGS, Key, Sample

from ._operations import (
    MEASURED_WITH,
    MeasurementResult,
    measure,
    record_measurement,
)


def start_measuring(
    measurement: str, config: dict[str, Any], sample: Sample
) -> JobHandle:
    """
    Measure the sample's "cells", "rings" or "both" in the background; the
    results are the sample's, unsaved until it is saved.
    """
    rings = sample.content(RINGS)
    if measurement in ("both", "cells"):
        cells_data = sample.content(CELLS)
    elif measurement == "rings":
        # The rings need the sample's shape only
        cells_data = np.zeros(rings.image_shape, dtype="uint8")
    else:
        raise ValueError(f"Unknown measurement {measurement!r}")
    if measurement == "cells":
        rings = None
    outmost_year = sample.metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
    # The metadata values measured with (the measurement config's)
    values_used = {key: sample.fingerprint(key) for key in MEASURED_WITH}

    def on_measured(result: MeasurementResult) -> None:
        record_measurement(sample, result, values_used)
        show_info("Measurements completed. Save the image to keep them.")

    return get_runner().submit(
        Job(
            "Measuring",
            measure,
            args=(
                config,
                measurement,
                cells_data,
                rings,
                outmost_year,
                sample.name,
            ),
            kwargs={"file_name": sample.paths.name},
            tags={JobTag.MEASUREMENTS},
        ),
        on_result=on_measured,
    )
