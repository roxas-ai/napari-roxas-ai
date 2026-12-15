"""
``Sample``: the sample being worked on, held in memory until it is saved.

- ``metadata`` is loaded once and changed with ``set``;
- ``measurements`` (cells table, rings table, CWT data) are loaded once and
  replaced by ``set_measurements``; a new outmost year renumbers the ring
  years in the tables;
- its scan, cells and rings are layers (see ``Workspace``), which report
  their changes through ``layer_changed`` and their fingerprints through
  ``set_fingerprint``.

Every change is reported by ``changed(keys, part)``: the metadata keys that
changed (none for other parts) and the part.

What is saved is told by fingerprints (see ``files``) of each
``Data``: ``current`` (what the sample holds) and ``on_disk`` (what its
files hold: set when they are read, and when saved). Data is unsaved while
they differ. What each file was made from is recorded in the metadata
(``Key.BUILT_FROM``); ``files`` tells from both the state of each file.

Saving takes a ``snapshot`` and, once written, ``saved(result)``
records what was written: what changed meanwhile stays unsaved.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
import pandas as pd
from psygnal import Signal

from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR

from .files import METADATA, HeldFile, Rings
from .keys import Data, Input, Key, Part
from .measurements import Measurements
from .metadata import SampleMetadata
from .paths import SamplePaths

# What the sample itself holds; the layers' data comes from the workspace
_MEASURED = (Data.CELLS_TABLE, Data.RINGS_TABLE, Data.CWT)


@dataclass(frozen=True, eq=False)
class SampleSnapshot:
    """
    A sample as it is: what saving needs, and what the files' states are
    told from (see ``files``). Taken on the GUI thread, it holds
    references, not copies: changes assign new values, never mutate them.
    """

    paths: SamplePaths
    metadata: SampleMetadata
    measurements: Measurements
    # The fingerprints of what the sample holds, and of what its files hold
    current: Mapping[Data, str]
    on_disk: Mapping[Data, str]
    cells: np.ndarray | None = None
    rings: pd.DataFrame | None = None  # the rings layer's features
    image_shape: tuple[int, ...] | None = None  # of the rings layer
    scan: np.ndarray | None = None

    def fingerprint(self, item: Input) -> str | None:
        """The current fingerprint of data or of a metadata value."""
        if isinstance(item, Key):
            return self.metadata.fingerprint(item)
        return self.current.get(item)

    def unsaved(self, data: Data) -> bool:
        """Whether the sample has ``data`` and its file doesn't hold it."""
        current = self.current.get(data)
        return current is not None and current != self.on_disk.get(data)

    def TBR_content(self, file: HeldFile) -> Any:
        """What the sample holds of ``file`` (until it holds it by file)."""
        if file.data is Data.CELLS:
            return self.cells
        if file.data is Data.RINGS:
            return Rings.of(self.rings, self.image_shape)
        if file.data is Data.METADATA:
            return self.metadata
        return self.measurements.value(file.data)

    def built_from(self, name: str) -> Mapping[str, str] | None:
        """What the file ``name`` was made from (see ``files``)."""
        records = self.metadata.get(Key.BUILT_FROM) or {}
        record = records.get(name)
        return record if isinstance(record, Mapping) else None


@dataclass(frozen=True)
class SaveResult:
    """What saving wrote: the fingerprint of each data written, the metadata
    values found (the reference series of the plot) and what each drawn
    file was made from."""

    written: Mapping[Data, str] = field(default_factory=dict)
    values: Mapping[Key, Any] = field(default_factory=dict)
    drawn: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


class Sample:
    """A sample (see the module docstring)."""

    # The metadata keys that changed (none for other parts), and the part
    changed = Signal(frozenset, object)
    # What the sample holds or its files hold changed
    state_changed = Signal()

    def __init__(
        self,
        paths: SamplePaths,
        metadata: SampleMetadata | None = None,
        measurements: Measurements | None = None,
    ):
        self.paths = paths
        self._metadata = (
            metadata if metadata is not None else METADATA.read(paths)
        )
        self._measurements = (
            measurements
            if measurements is not None
            else Measurements.read(paths)
        )
        self._current: dict[Data, str] = {}
        self._on_disk: dict[Data, str] = {}
        self._update_measured()
        self._update_metadata()
        # As read (a missing metadata file reads as no metadata)
        self._on_disk.update(self._current)

    @property
    def metadata(self) -> SampleMetadata:
        return self._metadata

    @property
    def measurements(self) -> Measurements:
        return self._measurements

    @property
    def name(self) -> str:
        """The sample's name (from its metadata, else its stem)."""
        return self._metadata.get(Key.SAMPLE_NAME) or self.paths.name

    # -- fingerprints --

    @property
    def current(self) -> Mapping[Data, str]:
        return MappingProxyType(self._current)

    @property
    def on_disk(self) -> Mapping[Data, str]:
        return MappingProxyType(self._on_disk)

    def fingerprint(self, item: Input) -> str | None:
        """The current fingerprint of data or of a metadata value."""
        if isinstance(item, Key):
            return self._metadata.fingerprint(item)
        return self._current.get(item)

    def set_fingerprint(
        self, data: Data, fingerprint: str | None, saved: bool = False
    ) -> None:
        """The fingerprint of a layer's data (None: no such layer);
        ``saved``: its file holds it (the layer was read from it)."""
        before = (self._current.get(data), self._on_disk.get(data))
        if fingerprint is None:
            self._current.pop(data, None)
        else:
            self._current[data] = fingerprint
            if saved:
                self._on_disk[data] = fingerprint
        if (self._current.get(data), self._on_disk.get(data)) != before:
            self.state_changed.emit()

    def unsaved(self, data: Data) -> bool:
        """Whether the sample has ``data`` and its file doesn't hold it."""
        current = self._current.get(data)
        return current is not None and current != self._on_disk.get(data)

    @property
    def is_unsaved(self) -> bool:
        return any(self.unsaved(data) for data in Data)

    def built(self, records: Mapping[str, Mapping[str, str]]) -> None:
        """Record what files were made from (by file name, see ``files``):
        what segmenting or measuring made them from."""
        built_from = {**(self._metadata.get(Key.BUILT_FROM) or {}), **records}
        self.set({Key.BUILT_FROM: built_from})

    # -- changes --

    def set(self, values: Mapping[Key, Any]) -> frozenset[Key]:
        """Set metadata ``values``; returns (and reports) the keys whose
        value changed."""
        new = self._metadata.with_values(values)
        changed = _changed_keys(self._metadata, new, values)
        if not changed:
            return changed
        old_year = self._metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
        self._metadata = new
        self._update_metadata()
        new_year = new.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
        if Key.RINGS_OUTMOST_COMPLETE_YEAR in changed and new_year is not None:
            # The rings are the same, only their years change
            offset = new_year - (
                old_year if old_year is not None else UNDATED_OUTMOST_YEAR
            )
            current = self._measurements
            shifted = current.shifted(offset)
            if shifted.cells is not current.cells or (
                shifted.rings is not current.rings
            ):
                self.set_measurements(shifted)
        self._changed(Part.METADATA, changed)
        return changed

    def set_measurements(self, measurements: Measurements) -> None:
        self._measurements = measurements
        self._update_measured()
        self._changed(Part.MEASUREMENTS)

    def layer_changed(self, part: Part) -> None:
        """The cells or rings layer changed."""
        self._changed(part)

    def _changed(self, part: Part, keys: frozenset[Key] = frozenset()) -> None:
        self.changed.emit(keys, part)
        self.state_changed.emit()

    def _update_measured(self) -> None:
        for data in _MEASURED:
            fingerprint = self._measurements.fingerprint(data)
            if fingerprint is None:
                self._current.pop(data, None)
            else:
                self._current[data] = fingerprint

    def _update_metadata(self) -> None:
        self._current[Data.METADATA] = self._metadata.fingerprint()

    # -- saving --

    def snapshot(self, **layers) -> SampleSnapshot:
        """The sample as it is; ``layers`` are the layer values (see
        ``SampleSnapshot``)."""
        return SampleSnapshot(
            paths=self.paths,
            metadata=self._metadata,
            measurements=self._measurements,
            current=dict(self._current),
            on_disk=dict(self._on_disk),
            **layers,
        )

    def saved(self, result: SaveResult) -> None:
        """A snapshot was saved: its files hold what was written. The values
        found while saving and the records of what was drawn are set without
        making the sample unsaved; what changed since the snapshot stays
        unsaved."""
        self._on_disk.update(result.written)
        values = dict(result.values)
        if result.drawn:
            built_from = self._metadata.get(Key.BUILT_FROM) or {}
            values[Key.BUILT_FROM] = {**built_from, **result.drawn}
        new = self._metadata.with_values(values)
        changed = _changed_keys(self._metadata, new, values)
        if changed:
            self._metadata = new
            self._update_metadata()
            self.changed.emit(changed, Part.METADATA)
        self.state_changed.emit()

    def __repr__(self) -> str:
        return f"Sample({self.paths.stem!r})"


def _changed_keys(old: SampleMetadata, new: SampleMetadata, keys) -> frozenset:
    return frozenset(key for key in keys if old.get(key) != new.get(key))
