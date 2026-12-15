"""
The files of a sample, declared once (``SAMPLE_FILES``), and their state.

Each file is an instance of its kind (``base``: input, data or rendered),
which says how it is saved and so what its state means, and of its content
(``images``, ``rings``, ``metadata``, ``tables``), which says how it is
kept: ``decode``, ``encode`` and ``fingerprint``. Reading and writing the
bytes is the same for every file (``storage``).

Each declares what it is made from (``made_from``: data, or metadata
values). When a file is made, what it was made from is recorded in the
metadata (``Key.BUILT_FROM``: by file name, the fingerprints of its
inputs): by segmenting (cells, rings), measuring (tables, CWT data) or Save
(rendered files). Comparing them with the current fingerprints gives its
state. Without a record (made before records were kept), it is not known
what a file was made from: it is out of date (older projects are converted
first, which records them).

Out of date spreads down: a data file made from a data file that is out of
date is out of date too.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING

from ..keys import Data, Input, Key, Output
from .base import (
    DataFile,
    FileState,
    FileStatus,
    HeldFile,
    InputFile,
    LayerData,
    LayerFile,
    RenderedFile,
    SampleFile,
)
from .images import CellsFile, ScanFile
from .metadata import MetadataFile
from .rings import Rings, RingsFile
from .tables import (
    BytesFile,
    CellsTableFile,
    JsonFile,
    RingsTableFile,
    TableFile,
)

if TYPE_CHECKING:
    from ..sample import SampleSnapshot

__all__ = [
    "ANNOTATED_IMAGE",
    "CELLS",
    "CELLS_TABLE",
    "CWT",
    "FILES_BY_NAME",
    "HELD_FILES",
    "METADATA",
    "REFERENCE_PLOT",
    "RINGS",
    "RINGS_TABLE",
    "SAMPLE_FILES",
    "SCAN",
    "BytesFile",
    "CellsFile",
    "CellsTableFile",
    "DataFile",
    "FileState",
    "FileStatus",
    "HeldFile",
    "InputFile",
    "JsonFile",
    "LAYER_FILES",
    "LayerData",
    "LayerFile",
    "MetadataFile",
    "RenderedFile",
    "Rings",
    "RingsFile",
    "RingsTableFile",
    "SampleFile",
    "ScanFile",
    "TableFile",
    "built_from",
    "layer_file",
    "file_states",
    "files_to_save",
]

# What a measurement can be made from (measuring both, each table depends on
# the cells and the rings: cells per ring, the ring of each cell)
MEASURED_FROM = (
    Data.CELLS,
    Data.RINGS,
    Key.SPATIAL_RESOLUTION,
    Key.SAMPLE_TYPE,
)

SCAN = ScanFile("scan", "Scan")
CELLS = CellsFile(
    "cells",
    "Cells",
    made_from=(Data.SCAN,),
    fix="segment the cells again",
)
RINGS = RingsFile(
    "rings",
    "Rings",
    made_from=(Data.SCAN,),
    fix="segment the rings again",
)
METADATA = MetadataFile("metadata", "Metadata")
CELLS_TABLE = CellsTableFile(
    "cells_table", "Cells table", made_from=MEASURED_FROM, fix="measure again"
)
CWT = JsonFile(
    "cwt", "CWT circles", made_from=MEASURED_FROM, fix="measure again"
)
RINGS_TABLE = RingsTableFile(
    "rings_table", "Rings table", made_from=MEASURED_FROM, fix="measure again"
)
ANNOTATED_IMAGE = RenderedFile(
    Output.ANNOTATED_IMAGE.value,
    "Annotated image",
    needs=(Data.SCAN,),
    needs_one_of=(Data.CELLS, Data.RINGS),
    made_from=(Data.SCAN, Data.CELLS, Data.RINGS, Key.RINGS_OUTMOST_COMPLETE_YEAR),
)
REFERENCE_PLOT = RenderedFile(
    Output.REFERENCE_PLOT.value,
    "Reference plot",
    needs=(Data.RINGS,),
    made_from=(
        Data.RINGS,
        Key.RINGS_OUTMOST_COMPLETE_YEAR,
        Key.REFERENCE_SERIES,
        Key.SPATIAL_RESOLUTION,
    ),
)

# In order: what a file is made from comes before it
SAMPLE_FILES: tuple[SampleFile, ...] = (
    SCAN,
    CELLS,
    RINGS,
    METADATA,
    CELLS_TABLE,
    CWT,
    RINGS_TABLE,
    ANNOTATED_IMAGE,
    REFERENCE_PLOT,
)

FILES_BY_NAME = {file.name: file for file in SAMPLE_FILES}
# The files shown as layers
LAYER_FILES: tuple[LayerFile, ...] = (SCAN, CELLS, RINGS)


def layer_file(kind) -> LayerFile | None:
    """The file a layer of ``kind`` shows (None: a layer of no file)."""
    for file in LAYER_FILES:
        if file.kind is kind:
            return file
    return None


# The file holding each data
HELD_FILES: dict[Data, HeldFile] = {
    file.data: file for file in SAMPLE_FILES if isinstance(file, HeldFile)
}


def file_states(sample: SampleSnapshot) -> list[tuple[SampleFile, FileStatus]]:
    """Each file of the sample and its state, in ``SAMPLE_FILES`` order
    (inputs first, so out of date spreads down)."""
    states, upstream = [], {}
    for file in SAMPLE_FILES:
        status = file.status(sample, upstream)
        if isinstance(file, HeldFile):
            upstream[file.data] = status
        states.append((file, status))
    return states


def files_to_save(sample: SampleSnapshot) -> list[SampleFile]:
    """The files Save writes or draws."""
    return [
        file
        for file, status in file_states(sample)
        if file.needs_saving(sample, status)
    ]


def built_from(
    file_name: str, inputs: Mapping[Input, str]
) -> dict[str, dict[str, str]]:
    """The record of what ``file_name`` was made from (``inputs``: the
    fingerprints of what it was made from, among its ``made_from``)."""
    file = FILES_BY_NAME[file_name]
    unknown = set(inputs) - set(file.made_from)
    assert not unknown, f"{file_name} is not made from {unknown}"
    return {file_name: {item.value: fp for item, fp in inputs.items()}}

