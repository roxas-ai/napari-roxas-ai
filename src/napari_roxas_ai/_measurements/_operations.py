from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._workspace import (
    CELLS_TABLE,
    RINGS_TABLE,
    Key,
    measurement_sources,
)

from .._utils._metadata_keys import MEASUREMENT_PARAMETER_KEYS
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

    # The cells table, rings table and CWT data measured (None: not
    # measured)
    cells: pd.DataFrame | None = None
    rings: pd.DataFrame | None = None
    cwt: dict | None = None
    # The cleaned cells, in the type of the measured data (None: unchanged)
    cells_data: np.ndarray | None = None
    # The sample's metadata values of the run
    values: dict[Key, Any] = field(default_factory=dict)
    # What each measured file was measured from (see
    # ``fingerprints.measurement_sources``), for ``Key.MEASURED_FROM``
    measured_from: dict[str, dict[str, str]] = field(default_factory=dict)


def measure(
    config: dict[str, Any],
    measurement: str,
    cells_data: np.ndarray,
    rings_table: pd.DataFrame | None,
    sample_name: str,
):
    """
    Measure a sample ("both", "cells" or "rings"; the rings need a cells
    array of the sample's shape only). Writes nothing: returns a
    MeasurementResult.
    """
    yield Progress(0, 1, "Measuring…")
    measured_rings = rings_table  # the input (the output replaces it)
    cells_table, rings_table, cleaned_cells_array, cwt_vis_data = (
        measure_sample(
            config, measurement, cells_data.astype("uint8") * 255, rings_table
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
        result.cells = cells_table
        if cleaned_cells_array is not None:
            result.cells_data = _cells_layer_data(
                cells_data, cleaned_cells_array
            )
        if cwt_vis_data is not None:
            result.cwt = {**cwt_vis_data, "sample_name": sample_name}
        # Cells-only parameters, recorded so the run can be reproduced
        result.values.update(
            {
                Key(key): float(config[key])
                for key in MEASUREMENT_PARAMETER_KEYS
                if key in config
            }
        )
    if not rings_table.empty:
        result.rings = rings_table
    sources = measurement_sources(
        measurement,
        cells=result.cells_data if result.cells_data is not None else cells_data,
        rings=measured_rings,
    )
    measured = {
        CELLS_TABLE: result.cells is not None,
        RINGS_TABLE: result.rings is not None,
    }
    result.measured_from = {
        file: inputs for file, inputs in sources.items() if measured[file]
    }
    yield Progress(1, 1)
    return result


def _cells_layer_data(original: np.ndarray, cleaned: np.ndarray) -> np.ndarray:
    """The cleaned cells, in the data type of the original layer data."""
    if original.dtype == bool:
        return cleaned > 0
    if np.issubdtype(original.dtype, np.integer):
        if original.max() <= 1:
            return (cleaned > 0).astype(original.dtype)
        return cleaned.astype(original.dtype)
    return (cleaned > 0).astype(original.dtype)
