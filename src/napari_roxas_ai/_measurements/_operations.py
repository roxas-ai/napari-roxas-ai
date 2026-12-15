from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._workspace import (
    CELLS,
    CELLS_TABLE,
    CWT,
    RINGS,
    MEASUREMENT_PARAMETERS,
    RINGS_TABLE,
    DataFile,
    Input,
    Key,
    Rings,
    Sample,
    built_from,
)

from .._utils._version_utils import (
    get_measurement_operator,
    get_software_version,
)
from ._sample_measurer import SampleAnalyzer


def measure_sample(
    config: dict[str, Any],
    measurement: str,
    cells_array: np.ndarray,
    rings_table: pd.DataFrame | None = None,
):
    """
    Measure the cells and/or rings of a sample ("both", "cells" or "rings").

    Measuring the cells needs the cells array only, measuring the rings needs
    the rings table and a cells array of the sample's shape (zeros if the
    cells are not measured).

    Returns (cells_table, rings_table, cleaned_cells_array / None,
    cwt_visualization_data / None): the last two when the cells are measured.
    """
    if rings_table is None:
        rings_table = pd.DataFrame()
    analyzer = SampleAnalyzer(config, cells_array, rings_table)
    cleaned_cells_array = cwt_vis_data = None
    if measurement == "both":
        cells_table, rings_table = analyzer.analyze_sample()
        cleaned_cells_array = analyzer.cells_array
        cwt_vis_data = analyzer.get_cwt_visualization_data()
    elif measurement == "cells":
        cells_table = analyzer.analyze_cells()
        cleaned_cells_array = analyzer.cells_array
        cwt_vis_data = analyzer.get_cwt_visualization_data()
        rings_table = pd.DataFrame()
    elif measurement == "rings":
        cells_table = pd.DataFrame()
        rings_table = analyzer.analyze_rings()
    else:
        raise ValueError(f"Unknown measurement {measurement!r}")
    return cells_table, rings_table, cleaned_cells_array, cwt_vis_data


@dataclass
class MeasurementResult:
    """What measuring gives, for the sample."""

    # What was measured, by the file that keeps it (the cells table, rings
    # table and CWT data, as their files keep them)
    measured: dict[DataFile, Any] = field(default_factory=dict)
    # The fingerprints of the files that will hold it
    fingerprints: dict[DataFile, str] = field(default_factory=dict)
    # The cleaned cells, in the type of the measured data (None: unchanged)
    cells_data: np.ndarray | None = None
    # The sample's metadata values of the run
    values: dict[Key, Any] = field(default_factory=dict)
    # The fingerprints of the cells and rings measured (see
    # ``_workspace.files``)
    inputs: dict[Input, str] = field(default_factory=dict)


def measure(
    config: dict[str, Any],
    measurement: str,
    cells_data: np.ndarray,
    rings: Rings | None,
    outmost_year: int | None,
    sample_name: str,
    file_name: str | None = None,
):
    """
    Measure a sample's cells and/or ``rings`` (dated from
    ``outmost_year``): "both", "cells" or "rings" (the rings need a cells
    array of the sample's shape only). Writes nothing: returns a
    MeasurementResult. ``file_name``: the name of the sample's files (its
    tables are written with it), else ``sample_name``.
    """
    file_name = file_name or sample_name
    yield Progress(0, 1, "Measuring…")
    cells_table, rings_table, cleaned_cells_array, cwt_vis_data = (
        measure_sample(
            config,
            measurement,
            cells_data.astype("uint8") * 255,
            None if rings is None else rings.features(outmost_year),
        )
    )

    # One timestamp per measurement run
    result = MeasurementResult(
        values={
            Key.MEAS_CREATED_AT: datetime.now().isoformat(),
            Key.SW_VERSION: get_software_version(),
            Key.MEAS_BY: get_measurement_operator(),
        }
    )
    if not cells_table.empty:
        result.measured[CELLS_TABLE] = CELLS_TABLE.format(
            cells_table, file_name
        )
        if cleaned_cells_array is not None:
            result.cells_data = _cells_layer_data(
                cells_data, cleaned_cells_array
            )
        if cwt_vis_data is not None:
            result.measured[CWT] = {**cwt_vis_data, "sample_name": sample_name}
        # Cells-only parameters, recorded so the run can be reproduced
        result.values.update(
            {
                key: float(config[key.value])
                for key in MEASUREMENT_PARAMETERS
                if key.value in config
            }
        )
    if not rings_table.empty:
        result.measured[RINGS_TABLE] = RINGS_TABLE.format(
            rings_table, file_name
        )

    # What was measured: the cleaned cells, the rings given
    if measurement in ("both", "cells"):
        measured_cells = (
            result.cells_data if result.cells_data is not None else cells_data
        )
        result.inputs[CELLS] = CELLS.fingerprint(measured_cells)
    if measurement in ("both", "rings"):
        rings_fp = RINGS.fingerprint(rings)
        if rings_fp is not None:
            result.inputs[RINGS] = rings_fp
    # The files that will hold it, byte for byte (encoding a large table
    # takes a while: here, in the job)
    for file, content in result.measured.items():
        result.fingerprints[file] = file.fingerprint(content)
    yield Progress(1, 1)
    return result


# The metadata values the measurement config takes
MEASURED_WITH = (Key.SPATIAL_RESOLUTION, Key.SAMPLE_TYPE)


def record_measurement(
    sample: Sample, result: MeasurementResult, values_used: dict[Key, str]
) -> None:
    """Give the sample what was measured (the cleaned cells too), and
    record what from (``values_used``: the fingerprints of the
    ``MEASURED_WITH`` values measured with)."""
    if result.cells_data is not None:
        # The cleaned cells, which were measured
        sample.set_content(CELLS, result.cells_data)
    inputs = {**result.inputs, **values_used}
    for file, content in result.measured.items():
        sample.set_content(file, content, result.fingerprints[file])
        sample.built(built_from(file, inputs))
    sample.set(result.values)


def _cells_layer_data(original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """The cleaned cells, in the data type of the original layer data."""
    if original.dtype == bool:
        return cleaned > 0
    if np.issubdtype(original.dtype, np.integer):
        if original.max() <= 1:
            return (cleaned > 0).astype(original.dtype)
        return cleaned.astype(original.dtype)
    return (cleaned > 0).astype(original.dtype)
