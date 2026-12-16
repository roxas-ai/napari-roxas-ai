"""
The kinds of sample files, and their state (see the package docstring).

Each file of the sample is an instance of one of these classes, declared once
in ``files/__init__.py``:

- ``InputFile`` (the scan): read, never written;
- ``DataFile`` (cells, rings, metadata, tables, CWT data): held in memory,
  written by Save when it differs from the file. When what it was made from
  changed, Save can't fix it: it is out of date until made again (``fix``);
- ``RenderedFile`` (annotated image, reference plot): drawn by Save from its
  inputs (``draw``). When they changed, Save redraws it.

A file whose content the sample holds (``HeldFile``) knows how its content is
kept: ``decode`` turns the file's bytes into the content, ``encode`` (data
files) the content into the bytes, and ``fingerprint`` takes the fingerprint
of the content as the file keeps it, so that saving and reading give the same
one. Reading and writing the bytes is the same for every file (``storage``).

A file whose content is shown as a napari layer (``LayerFile``: the scan,
cells and rings) also knows its layer: its ``kind`` and how to make a layer
of its content (``layer_from``). It holds no layer: the workspace draws them
from the sample, never reading them back.

A file is made from other files (``HeldFile``), metadata values (``Key``)
and files outside the sample (``OutsideInput``, e.g. the crossdating
files): its inputs (``Input``), named in ``Key.BUILT_FROM`` by their name or
the key's value.
"""

from __future__ import annotations

import hashlib
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, Any, ClassVar, Union

import numpy as np

from ..keys import Key, Kind
from . import storage

if TYPE_CHECKING:
    from ..metadata import SampleMetadata
    from ..paths import SamplePaths
    from ..sample import SampleSnapshot

# A layer's data, its attributes (napari's ``add_*`` keyword arguments) and
# its type: napari's layer data tuple
LayerData = tuple[Any, dict[str, Any], str]

# What a file is made from: a file the sample holds, a metadata value or
# files outside the sample
Input = Union["HeldFile", Key, "OutsideInput"]


@dataclass(frozen=True)
class OutsideInput(ABC):
    """Files outside the sample a file is made from (e.g. the project's
    crossdating files); ``name``: its name in ``Key.BUILT_FROM``."""

    name: str
    label: str

    @abstractmethod
    def fingerprint(self, paths: SamplePaths) -> str | None:
        """The fingerprint of the files the sample of ``paths`` uses now;
        None without any."""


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
class Drawn:
    """What drawing a rendered file did: what to tell (``note``, e.g.
    for a log) and the metadata values it found."""

    note: str
    values: Mapping[Key, Any] = field(default_factory=dict)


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
        self, sample: SampleSnapshot, upstream: Mapping[HeldFile, FileStatus]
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
        inputs = {input_name(item): item for item in self.made_from}
        return {
            inputs[name]: fingerprint
            for name, fingerprint in record.items()
            if name in inputs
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
                inputs[input_name(item)] = fingerprint
        return inputs


@dataclass(frozen=True)
class HeldFile(SampleFile):
    """A file whose content the sample holds (a layer's, the metadata, a
    measurement)."""

    @abstractmethod
    def fingerprint(self, content) -> str | None:
        """The fingerprint of ``content`` as the file keeps it; None when
        there is nothing to keep."""

    @abstractmethod
    def decode(self, data: bytes) -> Any:
        """The content of the file's bytes."""

    def read(self, paths: SamplePaths) -> Any:
        """The content of the sample's file; None without the file."""
        path = self.path(paths)
        data = None if path is None else storage.read_file(path)
        return None if data is None else self.decode(data)

    def load(self, paths: SamplePaths) -> tuple[Any, str | None] | None:
        """The content of the sample's file and its fingerprint; None
        without the file."""
        path = self.path(paths)
        data = None if path is None else storage.read_file(path)
        if data is None:
            return None
        content = self.decode(data)
        return content, self.fingerprint_read(content, data)

    def fingerprint_read(self, content, data: bytes) -> str | None:
        """The fingerprint of ``content``, read as ``data``."""
        return self.fingerprint(content)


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
    what it was made from changed, or the file was changed outside the
    plugin, Save can't fix it: ``fix`` says what does."""

    fix: str = ""

    @abstractmethod
    def encode(self, content, paths: SamplePaths) -> bytes | None:
        """The bytes of the file holding ``content`` (of the sample of
        ``paths``); None when there is nothing to keep."""

    def write(self, paths: SamplePaths, content) -> Path | None:
        """Write ``content`` to the sample's file; returns the file written
        (None: nothing to keep, no file written)."""
        data = self.encode(content, paths)
        if data is None:
            return None
        path = self.path(paths)
        storage.write_file(path, data)
        return path

    def status(self, sample, upstream) -> FileStatus:
        has_data = sample.current.get(self) is not None
        if not has_data and not self.exists(sample):
            return FileStatus(FileState.MISSING)
        if self.made_from and sample.built_from(self.name) is None:
            return FileStatus(
                FileState.OUTDATED,
                f"{self.fix}: not known what it was made from",
            )
        outside = self._changed_outside(sample)
        if outside:
            return FileStatus(FileState.OUTDATED, f"{self.fix}: {outside}")
        changed = self.changed_inputs(sample)
        if changed:
            return FileStatus(
                FileState.OUTDATED, f"{self.fix}: {_labels(changed)} changed"
            )
        outdated = [
            item
            for item in self.recorded_inputs(sample)
            if isinstance(item, HeldFile)
            and upstream.get(item, FileStatus(FileState.SAVED)).state
            is FileState.OUTDATED
        ]
        if outdated:
            return FileStatus(
                FileState.OUTDATED,
                f"{self.fix}: {_labels(outdated)} out of date",
            )
        if sample.unsaved(self):
            return FileStatus(FileState.UNSAVED)
        if self.exists(sample):
            return FileStatus(FileState.SAVED)
        return FileStatus(FileState.MISSING)

    def needs_saving(self, sample, status) -> bool:
        return sample.unsaved(self)

    def _changed_outside(self, sample: SampleSnapshot) -> str:
        """Why the file may not hold what the plugin wrote ("" if it does,
        or what it holds isn't known: no file, or not read)."""
        on_disk = sample.on_disk.get(self)
        if not self.made_from or on_disk is None or not self.exists(sample):
            return ""
        written = sample.written(self.name)
        if written is None:
            return "not known if it was changed outside the plugin"
        if written != on_disk:
            return "changed outside the plugin"
        return ""


@dataclass(frozen=True)
class RenderedFile(SampleFile):
    """Drawn by Save from its inputs: when they changed, Save redraws it.
    It can't be drawn without the data it ``needs``, nor without one of
    ``needs_one_of``."""

    needs: tuple[HeldFile, ...] = ()
    needs_one_of: tuple[HeldFile, ...] = ()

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

    @abstractmethod
    def draw(self, sample: SampleSnapshot) -> Drawn:
        """Draw the file of ``sample`` from what it holds."""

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
        missing = [file for file in self.needs if file not in sample.current]
        labels = [_labels(missing)] if missing else []
        if self.needs_one_of and not any(
            file in sample.current for file in self.needs_one_of
        ):
            labels.append(_labels(self.needs_one_of, "or"))
        return " and ".join(labels)


class LayerFile(ABC):
    """A file whose content is shown as a napari layer (of ``kind``)."""

    kind: ClassVar[Kind]

    @abstractmethod
    def layer_from(
        self, content, metadata: SampleMetadata
    ) -> LayerData | None:
        """A layer of ``content``, for a sample of ``metadata`` (None: none
        is shown)."""


# -- Fingerprints --


def sha1(*chunks) -> str:
    """The fingerprint of ``chunks`` (bytes, else their text). sha1 is fast
    enough to go unnoticed (about 2.5 GB/s); its strength against forgery
    doesn't matter here."""
    digest = hashlib.sha1()
    for chunk in chunks:
        if not isinstance(chunk, bytes | memoryview):
            chunk = str(chunk).encode()
        digest.update(chunk)
    return digest.hexdigest()


def array_bytes(array: np.ndarray) -> memoryview:
    return memoryview(np.ascontiguousarray(array)).cast("B")


# -- Labels for the user --

# By input name, where it isn't its name in words
_LABELS = {
    Key.RINGS_OUTMOST_COMPLETE_YEAR.value: "the outermost year",
    "cwt": "the CWT data",
}


def _labels(items, conjunction: str = "and") -> str:
    return f" {conjunction} ".join(
        f"the {item.label}"
        if isinstance(item, OutsideInput)
        else _LABELS.get(name, f"the {name.replace('_', ' ')}")
        for item, name in ((item, input_name(item)) for item in items)
    )


def input_name(item: Input) -> str:
    """The name of an input in ``Key.BUILT_FROM``."""
    return item.value if isinstance(item, Key) else item.name
