"""
``Sample``: the sample being worked on, held in memory until it is saved.

It holds the content of its files (``content(file)``), each changed as a
whole, never in place:

- the metadata (``metadata``), changed with ``set``;
- the measurements (cells table, rings table, CWT data), changed with
  ``set_content``; a new outmost year renumbers the ring years in the tables;
- its scan, cells and rings are layers (see ``Workspace``), which report
  their changes (``layer_changed``) and fingerprints (``set_fingerprint``).

Every change is reported by ``changed(file, keys)``: the file whose content
changed, and for the metadata the keys whose value changed.

What is saved is told by fingerprints (see ``files``) of each file's
content: ``current`` (what the sample holds) and ``on_disk`` (what its files
hold: set when they are read, and when saved). A file is unsaved while they
differ. What each file was made from is recorded in the metadata
(``Key.BUILT_FROM``); ``files`` tells from both the state of each file.

Saving takes a ``snapshot`` and, once written, ``saved(result)``
records what was written: what changed meanwhile stays unsaved.
"""

from collections.abc import Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from psygnal import Signal

from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR

from .files import (
    CELLS_TABLE,
    CWT,
    METADATA,
    RINGS_TABLE,
    HeldFile,
    Input,
    LayerFile,
    TableFile,
    save_records,
)
from .keys import Key
from .metadata import SampleMetadata
from .paths import SamplePaths

# The files whose content the sample holds itself; the layers' content is
# the workspace's
_OWN: tuple[HeldFile, ...] = (METADATA, CELLS_TABLE, RINGS_TABLE, CWT)
# The tables whose ring years follow the sample's outmost year
_DATED: tuple[TableFile, ...] = (CELLS_TABLE, RINGS_TABLE)


@dataclass(frozen=True, eq=False)
class SampleSnapshot:
    """
    A sample as it is: what saving needs, and what the files' states are
    told from (see ``files``). Taken on the GUI thread, it holds
    references, not copies: changes assign new values, never mutate them.

    Batch code, with no open sample, makes one of what it read to draw the
    rendered files (``contents`` only).
    """

    paths: SamplePaths
    # The content of each file the sample has (its layers' too)
    contents: Mapping[HeldFile, Any]
    # The fingerprints of what the sample holds, and of what its files hold
    current: Mapping[HeldFile, str] = field(default_factory=dict)
    on_disk: Mapping[HeldFile, str] = field(default_factory=dict)

    @property
    def metadata(self) -> SampleMetadata:
        return self.contents[METADATA]

    def content(self, file: HeldFile) -> Any:
        """The content of ``file``; None when the sample has none."""
        return self.contents.get(file)

    def with_metadata(self, metadata: SampleMetadata) -> "SampleSnapshot":
        return SampleSnapshot(
            paths=self.paths,
            contents={**self.contents, METADATA: metadata},
            current=self.current,
            on_disk=self.on_disk,
        )

    def fingerprint(self, item: Input) -> str | None:
        """The current fingerprint of a file's content or of a metadata
        value."""
        if isinstance(item, Key):
            return self.metadata.fingerprint(item)
        return self.current.get(item)

    def unsaved(self, file: HeldFile) -> bool:
        """Whether the sample has content of ``file`` the file doesn't
        hold."""
        current = self.current.get(file)
        return current is not None and current != self.on_disk.get(file)

    def built_from(self, name: str) -> Mapping[str, str] | None:
        """What the file ``name`` was made from (see ``files``)."""
        records = self.metadata.get(Key.BUILT_FROM) or {}
        record = records.get(name)
        return record if isinstance(record, Mapping) else None

    def written(self, name: str) -> str | None:
        """The fingerprint of the file ``name`` as the plugin last wrote it
        (see ``files``)."""
        fingerprint = (self.metadata.get(Key.WRITTEN) or {}).get(name)
        return fingerprint if isinstance(fingerprint, str) else None


@dataclass(frozen=True)
class SaveResult:
    """What saving wrote: the fingerprint of each file written, the metadata
    values found (the reference series of the plot) and what each drawn
    file was made from."""

    written: Mapping[HeldFile, str] = field(default_factory=dict)
    values: Mapping[Key, Any] = field(default_factory=dict)
    drawn: Mapping[str, Mapping[str, str]] = field(default_factory=dict)


class Sample:
    """A sample (see the module docstring)."""

    # The file whose content changed, and the metadata keys that changed
    changed = Signal(object, frozenset)
    # What the sample holds or its files hold changed
    state_changed = Signal()

    def __init__(
        self, paths: SamplePaths, metadata: SampleMetadata | None = None
    ):
        """The sample of ``paths``, holding what its files hold (its
        ``metadata`` instead, when given: as read)."""
        self.paths = paths
        self._contents: dict[HeldFile, Any] = {}
        self._current: dict[HeldFile, str] = {}
        self._on_disk: dict[HeldFile, str] = {}
        for file in _OWN:
            loaded = (
                (metadata, METADATA.fingerprint(metadata))
                if file is METADATA and metadata is not None
                else file.load(paths)
            )
            if loaded is not None:
                self._hold(file, *loaded)
        # As read
        self._on_disk.update(self._current)

    @property
    def metadata(self) -> SampleMetadata:
        return self._contents[METADATA]

    def content(self, file: HeldFile) -> Any:
        """What the sample holds of ``file`` (not of its layers); None when
        it has none."""
        return self._contents.get(file)

    @property
    def name(self) -> str:
        """The sample's name (from its metadata, else its stem)."""
        return self.metadata.get(Key.SAMPLE_NAME) or self.paths.name

    # -- fingerprints --

    @property
    def current(self) -> Mapping[HeldFile, str]:
        return MappingProxyType(self._current)

    @property
    def on_disk(self) -> Mapping[HeldFile, str]:
        return MappingProxyType(self._on_disk)

    def fingerprint(self, item: Input) -> str | None:
        """The current fingerprint of a file's content or of a metadata
        value."""
        if isinstance(item, Key):
            return self.metadata.fingerprint(item)
        return self._current.get(item)

    def set_fingerprint(
        self, file: LayerFile, fingerprint: str | None, saved: bool = False
    ) -> None:
        """The fingerprint of what a layer shows of ``file`` (None: no such
        layer); ``saved``: the file holds it (the layer was read from it)."""
        before = (self._current.get(file), self._on_disk.get(file))
        if fingerprint is None:
            self._current.pop(file, None)
        else:
            self._current[file] = fingerprint
            if saved:
                self._on_disk[file] = fingerprint
        if (self._current.get(file), self._on_disk.get(file)) != before:
            self.state_changed.emit()

    def unsaved(self, file: HeldFile) -> bool:
        """Whether the sample has content of ``file`` the file doesn't
        hold."""
        current = self._current.get(file)
        return current is not None and current != self._on_disk.get(file)

    @property
    def is_unsaved(self) -> bool:
        return any(self.unsaved(file) for file in self._current)

    def built(self, records: Mapping[str, Mapping[str, str]]) -> None:
        """Record what files were made from (by file name, see ``files``):
        what segmenting or measuring made them from."""
        built_from = {**(self.metadata.get(Key.BUILT_FROM) or {}), **records}
        self.set({Key.BUILT_FROM: built_from})

    # -- changes --

    def set(self, values: Mapping[Key, Any]) -> frozenset[Key]:
        """Set metadata ``values``; returns (and reports) the keys whose
        value changed."""
        old = self.metadata
        new = old.with_values(values)
        changed = _changed_keys(old, new, values)
        if not changed:
            return changed
        self._hold(METADATA, new, METADATA.fingerprint(new))
        new_year = new.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
        if Key.RINGS_OUTMOST_COMPLETE_YEAR in changed and new_year is not None:
            # The rings are the same, only their years change
            old_year = old.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
            self._renumber(
                new_year
                - (old_year if old_year is not None else UNDATED_OUTMOST_YEAR)
            )
        self._changed(METADATA, changed)
        return changed

    def set_content(
        self, file: HeldFile, content: Any, fingerprint: str | None = None
    ) -> None:
        """Hold ``content`` of ``file`` (a measurement; None: none), with its
        ``fingerprint`` when known (else taken here)."""
        assert file in _OWN and file is not METADATA, "set metadata with set"
        if fingerprint is None and content is not None:
            fingerprint = file.fingerprint(content)
        self._hold(file, content, fingerprint)
        self._changed(file)

    def layer_changed(self, file: LayerFile) -> None:
        """The layer showing ``file`` changed."""
        self._changed(file)

    def _hold(self, file: HeldFile, content, fingerprint: str | None) -> None:
        if content is None:
            self._contents.pop(file, None)
            self._current.pop(file, None)
        else:
            self._contents[file] = content
            self._current[file] = fingerprint

    def _renumber(self, offset: int) -> None:
        """Shift the ring years of the tables by ``offset``."""
        for file in _DATED:
            table = self._contents.get(file)
            if table is None:
                continue
            renumbered = file.renumbered(table, offset)
            if renumbered is not table:
                # Encoded for its fingerprint (a second for a large table)
                self.set_content(file, renumbered)

    def _changed(self, file: HeldFile, keys: frozenset[Key] = frozenset()):
        self.changed.emit(file, keys)
        self.state_changed.emit()

    # -- saving --

    def snapshot(
        self, layers: Mapping[LayerFile, Any] | None = None
    ) -> SampleSnapshot:
        """The sample as it is; ``layers``: the content of each layer file
        (see ``Workspace.snapshot``)."""
        return SampleSnapshot(
            paths=self.paths,
            contents={**self._contents, **(layers or {})},
            current=dict(self._current),
            on_disk=dict(self._on_disk),
        )

    def saved(self, result: SaveResult) -> None:
        """A snapshot was saved: its files hold what was written. The values
        found while saving and the records of what was written and drawn
        (``save_records``) are set without making the sample unsaved; what
        changed since the snapshot stays unsaved."""
        self._on_disk.update(result.written)
        values = {
            **result.values,
            **save_records(self.metadata, result.written, result.drawn),
        }
        new = self.metadata.with_values(values)
        changed = _changed_keys(self.metadata, new, values)
        if changed:
            self._hold(METADATA, new, METADATA.fingerprint(new))
            self.changed.emit(METADATA, changed)
        self.state_changed.emit()

    def __repr__(self) -> str:
        return f"Sample({self.paths.stem!r})"


def _changed_keys(old: SampleMetadata, new: SampleMetadata, keys) -> frozenset:
    return frozenset(key for key in keys if old.get(key) != new.get(key))
