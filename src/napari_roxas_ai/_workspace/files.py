"""
The files of a sample, declared once (``SAMPLE_FILES``), and their state.

Each file is of a kind, which says how it is written and so what its state
means:

- ``InputFile`` (the scan): read, never written;
- ``DataFile`` (cells, rings, metadata, tables, CWT data): held in memory,
  written by Save when it differs from the file. When what it was made from
  changed, Save can't fix it: it is out of date until made again (``fix``);
- ``RenderedFile`` (annotated image, reference plot): drawn by Save from its
  inputs. When they changed, Save redraws it.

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

The files whose content the sample holds (``HeldFile``) take its
fingerprint (``fingerprint``), of what the file keeps, so that saving and
reading give the same one. It tells whether the file holds what the sample
has, and is what other files record they were made from. sha1 is fast
enough to go unnoticed (about 2.5 GB/s); its strength against forgery
doesn't matter here.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

from napari_roxas_ai._utils._rings_svg import _number

from .keys import Data, Input, Key, Output

if TYPE_CHECKING:
    import pandas as pd

    from .metadata import SampleMetadata
    from .sample import SampleSnapshot


class FileState(Enum):
    # The file holds what the sample has, made from its current data
    SAVED = "saved"
    # The sample has changes the file doesn't hold: Save writes them
    UNSAVED = "unsaved"
    # Drawn from data that changed since: Save redraws it
    REDRAWN = "redrawn"
    # Made from data that changed since, and Save can't make it again
    OUTDATED = "outdated"
    # No file, and Save makes none
    MISSING = "missing"


@dataclass(frozen=True)
class FileStatus:
    state: FileState
    # Why, for the user (e.g. "measure again: the cells changed")
    detail: str = ""


@dataclass(frozen=True)
class SampleFile(ABC):
    """A file of the sample; ``name`` is its ``SamplePaths`` attribute and
    its name in ``Key.BUILT_FROM``."""

    name: str
    label: str
    made_from: tuple[Input, ...] = ()

    def path(self, paths) -> Path | None:
        return getattr(paths, self.name)

    def exists(self, sample: SampleSnapshot) -> bool:
        path = self.path(sample.paths)
        return path is not None and path.exists()

    @abstractmethod
    def status(
        self, sample: SampleSnapshot, upstream: Mapping[Data, FileStatus]
    ) -> FileStatus:
        """The state of the file; ``upstream``: that of the data files
        before it."""

    def needs_saving(self, sample: SampleSnapshot, status: FileStatus) -> bool:
        """Whether Save writes or draws it."""
        return False

    # -- what it was made from --

    def recorded_inputs(self, sample: SampleSnapshot) -> dict[Input, str]:
        """What it was made from, as recorded; empty without a record."""
        record = sample.built_from(self.name) or {}
        return {
            _input(name): fingerprint
            for name, fingerprint in record.items()
            if _input(name) is not None
        }

    def changed_inputs(self, sample: SampleSnapshot) -> list[Input]:
        """The recorded inputs whose fingerprint changed since; data the
        sample doesn't have (e.g. no rings layer) is not known to have
        changed."""
        changed = []
        for item, fingerprint in self.recorded_inputs(sample).items():
            current = sample.fingerprint(item)
            if current is not None and current != fingerprint:
                changed.append(item)
        return changed

    def inputs(self, sample: SampleSnapshot) -> dict[str, str]:
        """What it is made from now: the record to keep when making it."""
        inputs = {}
        for item in self.made_from:
            fingerprint = sample.fingerprint(item)
            if fingerprint is not None:
                inputs[item.value] = fingerprint
        return inputs


@dataclass(frozen=True)
class HeldFile(SampleFile):
    """A file whose content the sample holds (a layer's, the metadata, a
    measurement)."""

    @property
    def data(self) -> Data:
        return Data(self.name)

    @abstractmethod
    def fingerprint(self, content) -> str | None:
        """The fingerprint of ``content`` as the file keeps it; None when
        there is nothing to keep."""


@dataclass(frozen=True)
class InputFile(HeldFile):
    """Read, never written."""

    def status(self, sample, upstream) -> FileStatus:
        if self.exists(sample):
            return FileStatus(FileState.SAVED)
        return FileStatus(FileState.MISSING)


@dataclass(frozen=True)
class DataFile(HeldFile):
    """Held in memory, written by Save when it differs from the file. When
    what it was made from changed, Save can't fix it: ``fix`` says what
    does."""

    fix: str = ""

    def status(self, sample, upstream) -> FileStatus:
        has_data = sample.current.get(self.data) is not None
        if not has_data and not self.exists(sample):
            return FileStatus(FileState.MISSING)
        if self.made_from and sample.built_from(self.name) is None:
            return FileStatus(
                FileState.OUTDATED,
                f"{self.fix}: not known what it was made from",
            )
        changed = self.changed_inputs(sample)
        if changed:
            return FileStatus(
                FileState.OUTDATED, f"{self.fix}: {_labels(changed)} changed"
            )
        outdated = [
            item
            for item in self.recorded_inputs(sample)
            if isinstance(item, Data)
            and upstream.get(item, FileStatus(FileState.SAVED)).state
            is FileState.OUTDATED
        ]
        if outdated:
            return FileStatus(
                FileState.OUTDATED,
                f"{self.fix}: {_labels(outdated)} out of date",
            )
        if sample.unsaved(self.data):
            return FileStatus(FileState.UNSAVED)
        if self.exists(sample):
            return FileStatus(FileState.SAVED)
        return FileStatus(FileState.MISSING)

    def needs_saving(self, sample, status) -> bool:
        return sample.unsaved(self.data)


@dataclass(frozen=True)
class RenderedFile(SampleFile):
    """Drawn by Save from its inputs: when they changed, Save redraws it.
    It can't be drawn without the data it ``needs``, nor without one of
    ``needs_one_of``."""

    needs: tuple[Data, ...] = ()
    needs_one_of: tuple[Data, ...] = ()

    def status(self, sample, upstream) -> FileStatus:
        exists = self.exists(sample)
        recorded = sample.built_from(self.name) is not None
        changed = self._changed_inputs(sample)
        missing = self._missing(sample)
        if missing:
            if exists and (changed or not recorded):
                why = (
                    f"{_labels(changed)} changed"
                    if changed
                    else "not known what it was drawn from"
                )
                return FileStatus(
                    FileState.OUTDATED,
                    f"{why}, and it can't be drawn without {missing}",
                )
            return FileStatus(FileState.SAVED if exists else FileState.MISSING)
        if not recorded:
            return FileStatus(
                FileState.REDRAWN,
                "not known what it was drawn from" if exists else "",
            )
        if changed:
            return FileStatus(FileState.REDRAWN, f"{_labels(changed)} changed")
        if exists:
            return FileStatus(FileState.SAVED)
        # Drawn from these inputs, it could not be (e.g. no crossdating file)
        return FileStatus(FileState.MISSING)

    def needs_saving(self, sample, status) -> bool:
        return status.state is FileState.REDRAWN

    def _changed_inputs(self, sample: SampleSnapshot) -> list[Input]:
        """The recorded inputs that changed, and those it was drawn
        without that the sample has now (e.g. cells segmented since)."""
        recorded = self.recorded_inputs(sample)
        added = [
            item
            for item in self.made_from
            if item not in recorded and sample.fingerprint(item) is not None
        ]
        return self.changed_inputs(sample) + added

    def _missing(self, sample: SampleSnapshot) -> str:
        """What it can't be drawn without that the sample doesn't have
        ("" when it can be drawn)."""
        missing = [data for data in self.needs if data not in sample.current]
        labels = [_labels(missing)] if missing else []
        if self.needs_one_of and not any(
            data in sample.current for data in self.needs_one_of
        ):
            labels.append(_labels(self.needs_one_of, "or"))
        return " and ".join(labels)


# -- What each file keeps --


@dataclass(frozen=True)
class ScanFile(InputFile):
    """The scan: its pixels."""

    def fingerprint(self, content: np.ndarray) -> str:
        pixels = np.asarray(content)
        return _sha1(repr(pixels.shape), pixels.dtype.str, _array_bytes(pixels))


@dataclass(frozen=True)
class CellsFile(DataFile):
    """The cells image: which pixels are cells (the file stores them
    rescaled, the reader reads them back as floats of 0 to 1)."""

    def fingerprint(self, content: np.ndarray) -> str:
        mask = np.asarray(content) > 0
        return _sha1(
            repr(mask.shape), _array_bytes(np.packbits(mask, axis=None))
        )


@dataclass(frozen=True)
class RingsFile(DataFile):
    """The rings SVG, from a rings layer's features: the boundary points as
    the SVG writes them (3 decimals), not their years. Nothing to keep
    without boundaries."""

    def fingerprint(self, content: pd.DataFrame | None) -> str | None:
        if content is None or "RBXY" not in content.columns or content.empty:
            return None
        boundaries = (
            " ".join(f"{_number(row)},{_number(col)}" for row, col in boundary)
            for boundary in content["RBXY"]
        )
        return _sha1(";".join(boundaries))


@dataclass(frozen=True)
class MetadataFile(DataFile):
    """The metadata file (see ``SampleMetadata.fingerprint``)."""

    def fingerprint(self, content: SampleMetadata) -> str:
        return content.fingerprint()


@dataclass(frozen=True)
class BytesFile(DataFile):
    """A file kept as bytes (tables, CWT data): the bytes, as read or as
    the writer writes them."""

    def fingerprint(self, content: bytes) -> str:
        return _sha1(content)

    @staticmethod
    def shifted(fingerprint: str | None, offset: int) -> str | None:
        """The fingerprint of a table renumbered by ``offset`` years, from
        the table's: renumbering back gives the table's again."""
        if fingerprint is None or not offset:
            return fingerprint
        return _sha1(fingerprint, "+", offset)


def _sha1(*chunks) -> str:
    digest = hashlib.sha1()
    for chunk in chunks:
        if not isinstance(chunk, bytes | memoryview):
            chunk = str(chunk).encode()
        digest.update(chunk)
    return digest.hexdigest()


def _array_bytes(array: np.ndarray) -> memoryview:
    return memoryview(np.ascontiguousarray(array)).cast("B")


# -- The files of a sample --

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
CELLS_TABLE = BytesFile(
    "cells_table", "Cells table", made_from=MEASURED_FROM, fix="measure again"
)
CWT = BytesFile(
    "cwt", "CWT circles", made_from=MEASURED_FROM, fix="measure again"
)
RINGS_TABLE = BytesFile(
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


_LABELS = {
    Key.RINGS_OUTMOST_COMPLETE_YEAR: "the outermost year",
    Data.CELLS_TABLE: "the cells table",
    Data.RINGS_TABLE: "the rings table",
    Data.CWT: "the CWT data",
}


def _labels(items, conjunction: str = "and") -> str:
    return f" {conjunction} ".join(
        _LABELS.get(item, f"the {item.value.replace('_', ' ')}")
        for item in items
    )


def _input(name: str) -> Input | None:
    for kind in (Data, Key):
        try:
            return kind(name)
        except ValueError:
            pass
    return None
