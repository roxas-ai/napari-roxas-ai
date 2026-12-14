"""
``Sample``: the sample being worked on, with its metadata.

Its metadata is loaded once and changed with ``set``, which reports the
changed keys through ``changed``; the metadata is then unsaved (``TBR_dirty``).

``cwt`` is the CWT visualisation data of its cells (circles and their
measurements): loaded from the sample's CWT file, or set by a measurement.
"""

import json
from collections.abc import Mapping
from typing import Any

from psygnal import Signal

from .keys import Key
from .metadata import SampleMetadata
from .paths import SamplePaths


class Sample:
    """A sample (see the module docstring)."""

    # The keys whose values changed
    changed = Signal(frozenset)

    def __init__(
        self, paths: SamplePaths, metadata: SampleMetadata | None = None
    ):
        self.paths = paths
        self._metadata = (
            metadata if metadata is not None else SampleMetadata.load(paths)
        )
        self.TBR_dirty = False
        self.cwt: dict | None = _read_cwt(paths)

    @property
    def metadata(self) -> SampleMetadata:
        return self._metadata

    @property
    def name(self) -> str:
        """The sample's name (from its metadata, else its stem)."""
        return self._metadata.get(Key.SAMPLE_NAME) or self.paths.name

    def set(self, values: Mapping[Key, Any]) -> frozenset[Key]:
        """Set metadata ``values``; returns (and reports) the keys whose
        value changed."""
        new = self._metadata.with_values(values)
        changed = frozenset(
            key for key in values if self._metadata.get(key) != new.get(key)
        )
        if changed:
            self._metadata = new
            self.TBR_dirty = True
            self.changed.emit(changed)
        return changed

    def TBR_save_metadata(self) -> None:
        """Write the metadata to the sample's metadata file."""
        self._metadata.save(self.paths)
        self.TBR_dirty = False

    def __repr__(self) -> str:
        return f"Sample({self.paths.stem!r})"


def _read_cwt(paths: SamplePaths) -> dict | None:
    """The CWT visualisation data in the sample's CWT file, if any."""
    try:
        with paths.cwt.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None
