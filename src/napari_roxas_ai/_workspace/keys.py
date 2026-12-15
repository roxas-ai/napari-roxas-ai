"""
The kinds of the plugin's layers (``Kind``, in their metadata under
``LayerKey``), the keys of a sample's metadata (``<sample>.metadata.json``),
and what of a sample can be unsaved (``Part``) or stale (``Output``).

``SPEC`` holds the type of each key's values and the decimals floats are
written with. User-defined fields (``samples_metadata.fields`` in the
settings) are no ``Key`` members, see ``SampleMetadata.custom``.
"""

from dataclasses import dataclass
from enum import Enum


class Kind(str, Enum):
    """What a plugin layer is; stored in its metadata (``LayerKey.KIND``)."""

    # The sample's data, read from and written to its files
    SCAN = "scan"
    CELLS = "cells"
    RINGS = "rings"
    # The editors' working layers
    CELLS_EDIT = "cells_edit"
    RINGS_EDIT = "rings_edit"
    # Drawn from the sample's data, never saved
    RINGS_YEARS = "rings_years"
    CWT_CIRCLES = "cwt_circles"
    PREVIEW = "preview"
    # The edit tools' companion layers (outline, vertex mirror)
    OVERLAY = "overlay"


# The sample's data: the sample is open while one of them is in the viewer
DATA = frozenset({Kind.SCAN, Kind.CELLS, Kind.RINGS})
# Shown, not edited (napari's tools are off)
VIEW_ONLY = frozenset(
    {
        Kind.SCAN,
        Kind.CELLS,
        Kind.RINGS,
        Kind.RINGS_YEARS,
        Kind.CWT_CIRCLES,
        Kind.PREVIEW,
    }
)
# Drawn from the sample: removed with it
GENERATED = frozenset({Kind.RINGS_YEARS, Kind.CWT_CIRCLES, Kind.PREVIEW})


class LayerKey(str, Enum):
    """The entries of a plugin layer's metadata."""

    KIND = "roxas_kind"


def kind_in(metadata) -> Kind | None:
    """The kind in a layer's metadata; None for other layers."""
    try:
        return Kind((metadata or {}).get(LayerKey.KIND.value))
    except ValueError:
        return None


class Key(str, Enum):
    """A sample metadata key; its value is the name in the JSON file."""

    # The sample
    SAMPLE_NAME = "sample_name"
    SAMPLE_TYPE = "sample_type"
    SAMPLE_ANGLE = "sample_angle"
    MEAS_GEOMETRY = "meas_geometry"
    SPATIAL_RESOLUTION = "spatial_resolution"
    REFERENCE_SERIES = "reference_series"
    RINGS_OUTMOST_COMPLETE_YEAR = "rings_outmost_complete_year"

    # The scan image (written by the preparation)
    SCAN_FORMAT = "scan_format"
    SCAN_SIZE = "scan_size"
    SCAN_MODE = "scan_mode"
    SCAN_EXIF = "scan_exif"
    SCAN_INFO = "scan_info"
    IMG_SIZE = "img_size"

    # The segmentation runs
    CELLS_SEGMENTATION_MODEL = "cells_segmentation_model"
    CELLS_SEGMENTATION_DATETIME = "cells_segmentation_datetime"
    CELLS_DECAY_MODEL = "cells_decay_model"
    RINGS_SEGMENTATION_MODEL = "rings_segmentation_model"
    RINGS_SEGMENTATION_DATETIME = "rings_segmentation_datetime"

    # The measurement run
    MEAS_CREATED_AT = "meas_created_at"
    MEAS_BY = "meas_by"
    SW_VERSION = "sw_version"
    # What each measurement file was measured from: the fingerprints of the
    # cells and rings (see ``fingerprints``)
    MEASURED_FROM = "measured_from"

    # The measurement parameters (cell wall thickness processing); also the
    # keys of the measurement config
    CLUSTER_DBL_CWT_THRESHOLD = "cluster_dbl_cwt_threshold"
    RELWIDTH_CWT_INTEGRATION = "relwidth_cwt_integration"
    LOWER_LIMIT_CWT_IQR_MULTIPLIER = "lower_limit_cwt_iqr_multiplier"
    UPPER_LIMIT_CWT_IQR_MULTIPLIER = "upper_limit_cwt_iqr_multiplier"
    OPPOSITE_CWT_RATIO_LIMIT = "opposite_cwt_ratio_limit"
    OPPOSITE_CWT_PERCENTILE_EXCEPTION = "opposite_cwt_percentile_exception"
    ADJACENT_CWT_RATIO_LIMIT = "adjacent_cwt_ratio_limit"


@dataclass(frozen=True)
class KeySpec:
    """
    The ``type`` of a key's values (None is always accepted) and, for
    floats, the ``decimals`` they are written with.
    """

    type: type
    decimals: int | None = None

    def __post_init__(self):
        if (self.type is float) != (self.decimals is not None):
            raise ValueError("decimals are given for float keys, and only")


SPEC: dict[Key, KeySpec] = {
    Key.SAMPLE_NAME: KeySpec(str),
    Key.SAMPLE_TYPE: KeySpec(str),
    Key.SAMPLE_ANGLE: KeySpec(float, decimals=2),
    Key.MEAS_GEOMETRY: KeySpec(str),
    Key.SPATIAL_RESOLUTION: KeySpec(float, decimals=6),
    Key.REFERENCE_SERIES: KeySpec(str),
    Key.RINGS_OUTMOST_COMPLETE_YEAR: KeySpec(int),
    Key.SCAN_FORMAT: KeySpec(str),
    Key.SCAN_SIZE: KeySpec(list),
    Key.SCAN_MODE: KeySpec(str),
    Key.SCAN_EXIF: KeySpec(dict),
    Key.SCAN_INFO: KeySpec(dict),
    Key.IMG_SIZE: KeySpec(str),
    Key.CELLS_SEGMENTATION_MODEL: KeySpec(str),
    Key.CELLS_SEGMENTATION_DATETIME: KeySpec(str),
    Key.CELLS_DECAY_MODEL: KeySpec(str),
    Key.RINGS_SEGMENTATION_MODEL: KeySpec(str),
    Key.RINGS_SEGMENTATION_DATETIME: KeySpec(str),
    Key.MEAS_CREATED_AT: KeySpec(str),
    Key.MEAS_BY: KeySpec(str),
    Key.SW_VERSION: KeySpec(str),
    Key.MEASURED_FROM: KeySpec(dict),
    Key.CLUSTER_DBL_CWT_THRESHOLD: KeySpec(float, decimals=2),
    Key.RELWIDTH_CWT_INTEGRATION: KeySpec(float, decimals=2),
    Key.LOWER_LIMIT_CWT_IQR_MULTIPLIER: KeySpec(float, decimals=2),
    Key.UPPER_LIMIT_CWT_IQR_MULTIPLIER: KeySpec(float, decimals=2),
    Key.OPPOSITE_CWT_RATIO_LIMIT: KeySpec(float, decimals=2),
    Key.OPPOSITE_CWT_PERCENTILE_EXCEPTION: KeySpec(float, decimals=2),
    Key.ADJACENT_CWT_RATIO_LIMIT: KeySpec(float, decimals=2),
}

# The stored reference series meaning "none selected"
NO_REFERENCE_SERIES = "NA"


class Part(Enum):
    """What of a sample can be unsaved."""

    CELLS = "cells"
    RINGS = "rings"
    METADATA = "metadata"
    # The cells table, rings table and CWT data
    MEASUREMENTS = "measurements"


class Output(Enum):
    """What is drawn from a sample when it is saved."""

    ANNOTATED_IMAGE = "annotated_image"
    REFERENCE_PLOT = "reference_plot"


# What each output is drawn from: a change to one of its parts or keys
# makes it stale
OUTPUT_INPUTS: dict[Output, tuple[frozenset[Part], frozenset[Key]]] = {
    Output.ANNOTATED_IMAGE: (
        frozenset({Part.CELLS, Part.RINGS}),
        frozenset({Key.RINGS_OUTMOST_COMPLETE_YEAR}),
    ),
    Output.REFERENCE_PLOT: (
        frozenset({Part.RINGS}),
        frozenset(
            {
                Key.RINGS_OUTMOST_COMPLETE_YEAR,
                Key.REFERENCE_SERIES,
                Key.SPATIAL_RESOLUTION,
            }
        ),
    ),
}

assert set(SPEC) == set(Key), "every Key needs a KeySpec"
