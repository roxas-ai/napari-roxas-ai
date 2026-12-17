"""
``Sample``: the sample being worked on, held in memory until it is saved.

It holds the content of its files (``content(file)``), read when it is
created, each changed as a whole, never in place:

- the metadata (``metadata``), changed with ``set``;
- the other files (scan, cells, rings, measurements), changed with
  ``set_content``; a new outmost year renumbers the ring years in the tables.

The same in the viewer and in batch code: in the viewer, its scan, cells and
rings are shown as layers, which pass their changes on (see ``Workspace``);
removing a layer leaves the sample as it is.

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

from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

from psygnal import Signal

from napari_roxas_ai._jobs import Progress, run_to_end
from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR

from .files import (
    CELLS_TABLE,
    METADATA,
    RINGS_TABLE,
    SAMPLE_FILES,
    HeldFile,
    Input,
    InputFile,
    OutsideInput,
    SampleFile,
    TableFile,
    built_from,
    save_records,
)
from .keys import Key
from .metadata import SampleMetadata
from .paths import SamplePaths

# The files whose content the sample holds
_HELD: tuple[HeldFile, ...] = tuple(
    file for file in SAMPLE_FILES if isinstance(file, HeldFile)
)
# The tables whose ring years follow the sample's outmost year
_DATED: tuple[TableFile, ...] = (CELLS_TABLE, RINGS_TABLE)


@dataclass(frozen=True, eq=False)
class SampleSnapshot:
    """
    A sample as it is: what saving needs, and what the files' states are
    told from (see ``files``). Taken on the GUI thread, it holds
    references, not copies: changes assign new values, never mutate them.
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
        """The current fingerprint of a file's content, of a metadata value
        or of files outside the sample."""
        if isinstance(item, Key):
            return self.metadata.fingerprint(item)
        if isinstance(item, OutsideInput):
            return item.fingerprint(self.paths)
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
    values found (the reference series of the plot), what each drawn file
    was made from and what drawing it did (for a log), by file name."""

    written: Mapping[HeldFile, str] = field(default_factory=dict)
    values: Mapping[Key, Any] = field(default_factory=dict)
    drawn: Mapping[str, Mapping[str, str]] = field(default_factory=dict)
    notes: Mapping[str, str] = field(default_factory=dict)


class Sample:
    """A sample (see the module docstring)."""

    # The file whose content changed, and the metadata keys that changed
    changed = Signal(object, frozenset)
    # What the sample holds or its files hold changed
    state_changed = Signal()

    def __init__(self, paths: SamplePaths, metadata: SampleMetadata):
        """The sample of ``paths`` holding its ``metadata`` only, as read
        (to open a sample from its files: ``read``)."""
        self.paths = paths
        self._contents: dict[HeldFile, Any] = {}
        self._current: dict[HeldFile, str] = {}
        self._on_disk: dict[HeldFile, str] = {}
        self._hold(METADATA, metadata, METADATA.fingerprint(metadata))
        self._on_disk.update(self._current)

    @classmethod
    def read(cls, paths: SamplePaths):
        """Read the sample of ``paths``, holding what its files hold: an
        operation (in the viewer, run in the background), yielding each file
        it reads; returns the sample."""
        sample = cls(paths, SampleMetadata())
        total = len(_HELD)
        message = f"Loading {paths.name}"
        for step, file in enumerate(_HELD):
            path = file.path(paths)
            if path is not None and path.exists():
                message = f"Loading {path.name}"
                yield Progress(step, total, message)
            loaded = file.load(paths)
            if loaded is not None:
                sample._hold(file, *loaded)
        yield Progress(total, total, message)
        # As read
        sample._on_disk.update(sample._current)
        return sample

    @property
    def metadata(self) -> SampleMetadata:
        return self._contents[METADATA]

    def content(self, file: HeldFile) -> Any:
        """What the sample holds of ``file``; None when it has none."""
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
        """The current fingerprint of a file's content, of a metadata value
        or of files outside the sample."""
        if isinstance(item, Key):
            return self.metadata.fingerprint(item)
        if isinstance(item, OutsideInput):
            return item.fingerprint(self.paths)
        return self._current.get(item)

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
        """Hold ``content`` of ``file`` (None: none), with its
        ``fingerprint`` when known (else taken here)."""
        assert file is not METADATA, "set metadata with set"
        if fingerprint is None and content is not None:
            fingerprint = file.fingerprint(content)
        self._hold(file, content, fingerprint)
        if isinstance(file, InputFile) and fingerprint is not None:
            # Never written: what there is, is what its file holds
            self._on_disk[file] = fingerprint
        self._changed(file)

    def close(self) -> None:
        """Let go of what the sample holds (its metadata stays): each file
        is set to none, so what shows it goes."""
        for file in list(self._contents):
            if file is not METADATA:
                self.set_content(file, None)

    def _hold(self, file: HeldFile, content, fingerprint: str | None) -> None:
        if content is None:
            self._contents.pop(file, None)
            self._current.pop(file, None)
        else:
            self._contents[file] = content
            if fingerprint is None:
                self._current.pop(file, None)
            else:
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

    def snapshot(self) -> SampleSnapshot:
        """The sample as it is (what saving needs)."""
        return SampleSnapshot(
            paths=self.paths,
            contents=dict(self._contents),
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


def record_files(paths: SamplePaths, files: Iterable[SampleFile]) -> list[str]:
    """Record the ``files`` of the sample that exist as made from what the
    sample has now, and as written: vouching that files made outside the
    plugin's runs (an older version, ROXAS) belong to the sample. Returns
    the names of the files recorded."""
    files = list(files)
    if not files:
        return []
    sample = run_to_end(Sample.read(paths))
    records = {}
    for file in files:
        if not file.exists(sample):
            continue
        inputs = {
            item: sample.fingerprint(item)
            for item in file.made_from
            if sample.fingerprint(item) is not None
        }
        records.update(built_from(file, inputs))
    if not records:
        return []
    written = {
        file: sample.on_disk[file]
        for file in files
        if file.name in records and file in sample.on_disk
    }
    metadata = sample.metadata
    values = save_records(metadata, written=written)
    values[Key.BUILT_FROM] = {
        **(metadata.get(Key.BUILT_FROM) or {}),
        **records,
    }
    METADATA.write(paths, metadata.with_values(values))
    return sorted(records)


def _changed_keys(old: SampleMetadata, new: SampleMetadata, keys) -> frozenset:
    return frozenset(key for key in keys if old.get(key) != new.get(key))
