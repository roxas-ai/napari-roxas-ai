"""
The files of a sample, declared once (``SAMPLE_FILES``), and their state.

Each file is an instance of its kind (``base``: input, data or rendered),
which says how it is saved and so what its state means, and of its content
(``images``, ``rings``, ``metadata``, ``tables``), which says how it is
kept: ``decode``, ``encode`` and ``fingerprint``. Reading and writing the
bytes is the same for every file (``storage``).

Each declares what it is made from (``made_from``: files before it, or
metadata values). When a file is made, what it was made from is recorded in the
metadata (``Key.BUILT_FROM``: by file name, the fingerprints of its
inputs): by segmenting (cells, rings), measuring (tables, CWT data) or Save
(rendered files). Comparing them with the current fingerprints gives its
state. Without a record (made before records were kept), it is not known
what a file was made from: it is out of date (older projects are converted
first, which records them).

What a data file made from others holds is recorded too, whenever the plugin
writes it (``Key.WRITTEN``: by file name, its fingerprint): by Save, and by
batch code writing files directly (``save_records``). A file that holds
something else was changed outside the plugin: what it was made from no
longer says what it holds, so it is out of date. Without a record, it is not
known whether it was: out of date too.

Out of date spreads down: a data file made from a data file that is out of
date is out of date too.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from ..keys import Key
from .annotated import AnnotatedImageFile
from .base import (
    DataFile,
    Drawn,
    FileState,
    FileStatus,
    HeldFile,
    Input,
    InputFile,
    LayerData,
    LayerFile,
    OutsideInput,
    RenderedFile,
    SampleFile,
    _labels,
    input_name,
)
from .cwt import CwtFile
from .images import CellsFile, ScanFile
from .metadata import MetadataFile
from .reference_plot import CrossdatingFiles, ReferencePlotFile
from .rings import Rings, RingsFile
from .tables import (
    BytesFile,
    CellsTableFile,
    JsonFile,
    RingsTableFile,
    TableFile,
)

if TYPE_CHECKING:
    from ..metadata import SampleMetadata
    from ..sample import SampleSnapshot

__all__ = [
    "ANNOTATED_IMAGE",
    "CELLS",
    "CELLS_TABLE",
    "CROSSDATING_FILES",
    "CWT",
    "FILES_BY_NAME",
    "METADATA",
    "REFERENCE_PLOT",
    "RINGS",
    "RINGS_TABLE",
    "SAMPLE_FILES",
    "SCAN",
    "AnnotatedImageFile",
    "BytesFile",
    "CellsFile",
    "CellsTableFile",
    "CrossdatingFiles",
    "CwtFile",
    "DataFile",
    "Drawn",
    "FileState",
    "FileStatus",
    "HeldFile",
    "Input",
    "InputFile",
    "JsonFile",
    "LAYER_FILES",
    "LayerData",
    "LayerFile",
    "MetadataFile",
    "OutsideInput",
    "ReferencePlotFile",
    "RenderedFile",
    "Rings",
    "RingsFile",
    "RingsTableFile",
    "SampleFile",
    "ScanFile",
    "TableFile",
    "FileChange",
    "built_from",
    "file_changes",
    "layer_file",
    "file_states",
    "save_records",
    "files_to_save",
]

SCAN = ScanFile("scan", "Input Image")
CELLS = CellsFile(
    "cells",
    "Cells Image",
    made_from=(SCAN,),
    fix="segment the cells again",
)
RINGS = RingsFile(
    "rings",
    "Rings Image",
    made_from=(SCAN,),
    fix="segment the rings again",
)
# What a measurement can be made from (measuring both, each table depends on
# the cells and the rings: cells per ring, the ring of each cell)
MEASURED_FROM = (
    CELLS,
    RINGS,
    Key.SPATIAL_RESOLUTION,
    Key.SAMPLE_TYPE,
)
METADATA = MetadataFile("metadata", "Metadata")
CELLS_TABLE = CellsTableFile(
    "cells_table", "Cells Data", made_from=MEASURED_FROM, fix="measure again"
)
CWT = CwtFile(
    "cwt", "CWT Circles", made_from=MEASURED_FROM, fix="measure again"
)
RINGS_TABLE = RingsTableFile(
    "rings_table", "Rings Data", made_from=MEASURED_FROM, fix="measure again"
)
ANNOTATED_IMAGE = AnnotatedImageFile(
    "annotated_image",
    "Annotated Image",
    scan=SCAN,
    cells=CELLS,
    rings=RINGS,
    needs=(SCAN,),
    needs_one_of=(CELLS, RINGS),
    made_from=(SCAN, CELLS, RINGS, Key.RINGS_OUTMOST_COMPLETE_YEAR),
)
# The crossdating files a sample's reference plot is drawn against
CROSSDATING_FILES = CrossdatingFiles("crossdating", "crossdating files")
REFERENCE_PLOT = ReferencePlotFile(
    "reference_plot",
    "xDating Plot",
    rings=RINGS,
    needs=(RINGS,),
    made_from=(
        RINGS,
        Key.RINGS_OUTMOST_COMPLETE_YEAR,
        Key.REFERENCE_SERIES,
        Key.SPATIAL_RESOLUTION,
        CROSSDATING_FILES,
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
assert not set(FILES_BY_NAME) & {key.value for key in Key}, (
    "inputs are named by their name in Key.BUILT_FROM"
)
# The files shown as layers, from the bottom
LAYER_FILES: tuple[LayerFile, ...] = (SCAN, CELLS, RINGS, CWT)


def layer_file(kind) -> LayerFile | None:
    """The file a layer of ``kind`` shows (None: a layer of no file)."""
    for file in LAYER_FILES:
        if file.kind is kind:
            return file
    return None



def file_states(sample: SampleSnapshot) -> list[tuple[SampleFile, FileStatus]]:
    """Each file of the sample and its state, in ``SAMPLE_FILES`` order
    (inputs first, so out of date spreads down)."""
    states, upstream = [], {}
    for file in SAMPLE_FILES:
        status = file.status(sample, upstream)
        if isinstance(file, HeldFile):
            upstream[file] = status
        states.append((file, status))
    return states


@dataclass(frozen=True)
class FileChange:
    """What a run does to a file of each sample it processes."""

    changes: bool
    # Why, for the user (e.g. "redrawn: the cells changed")
    detail: str = ""


def file_changes(
    made: Mapping[HeldFile, str],
) -> list[tuple[SampleFile, FileChange]]:
    """What a run that makes the files of ``made`` (and saves, as Save
    does) does to each file of a sample, in ``SAMPLE_FILES`` order; ``made``
    gives each file why it changes (e.g. "segmented"). A file the run
    writes changes, even when it writes what the file already held.

    The metadata changes with them (the run's values and records); a
    rendered file made from them is redrawn; a data file made from them is
    out of date afterwards: Save can't make it again. A file that may
    change changes: rendered files already out of date are redrawn either
    way, and the metadata records them."""
    changes = []
    for file in SAMPLE_FILES:
        changed = [item for item in file.made_from if item in made]
        why = f": {_labels(changed)} change"
        if file in made:
            change = FileChange(True, made[file])
        elif file is METADATA:
            change = FileChange(
                True,
                "the run's values and records"
                if made
                else "the records of what is redrawn",
            )
        elif isinstance(file, RenderedFile):
            change = FileChange(
                True, f"redrawn{why}" if changed else "redrawn if out of date"
            )
        elif changed and isinstance(file, DataFile):
            change = FileChange(
                False,
                f"out of date afterwards{why} ({file.fix})",
            )
        else:
            change = FileChange(False, "unchanged")
        changes.append((file, change))
    return changes


def files_to_save(sample: SampleSnapshot) -> list[SampleFile]:
    """The files Save writes or draws."""
    return [
        file
        for file, status in file_states(sample)
        if file.needs_saving(sample, status)
    ]


def save_records(
    metadata: SampleMetadata,
    written: Mapping[HeldFile, str] | None = None,
    drawn: Mapping[str, Mapping[str, str]] | None = None,
) -> dict[Key, Any]:
    """The metadata values (of ``metadata``, updated) recording what was
    ``written`` (the fingerprint of each file written; those made from
    others are recorded) and ``drawn`` (what each drawn file was made from,
    by file name)."""
    values = {}
    files = {file.name: fp for file, fp in (written or {}).items() if file.made_from}
    if files:
        values[Key.WRITTEN] = {**(metadata.get(Key.WRITTEN) or {}), **files}
    if drawn:
        values[Key.BUILT_FROM] = {
            **(metadata.get(Key.BUILT_FROM) or {}),
            **drawn,
        }
    return values


def built_from(
    file: SampleFile, inputs: Mapping[Input, str]
) -> dict[str, dict[str, str]]:
    """The record of what ``file`` was made from (``inputs``: the
    fingerprints of what it was made from, among its ``made_from``)."""
    unknown = set(inputs) - set(file.made_from)
    assert not unknown, f"{file.name} is not made from {unknown}"
    return {file.name: {input_name(item): fp for item, fp in inputs.items()}}

