"""
``Sample``: the sample being worked on, held in memory until it is saved.

- ``metadata`` is loaded once and changed with ``set``;
- ``measurements`` (cells table, rings table, CWT data) are loaded once and
  replaced by ``set_measurements``; a new outmost year renumbers the ring
  years in the tables;
- its cells and rings are layers (see ``Workspace``), which report their
  changes through ``layer_changed``, and their fingerprints through
  ``set_fingerprint``. Measurements of cells or rings that changed since
  are kept, and are ``out_of_date`` (see ``fingerprints``).

What changed is unsaved (``dirty``, by ``Part``) and makes the outputs drawn
from it stale (``stale``, see ``OUTPUT_INPUTS``); an output whose file is
missing starts stale. Stale outputs are drawn on save, but don't make the
sample unsaved. Every change bumps ``revision`` and is reported by
``changed(keys, part)``: the metadata keys that changed (none for other
parts) and the part.

Saving takes a ``snapshot`` and, once written, ``saved(snapshot)`` clears
what it wrote, unless the sample changed meanwhile.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from psygnal import Signal

from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR

from .fingerprints import out_of_date
from .keys import OUTPUT_INPUTS, Key, Output, Part
from .measurements import Measurements
from .metadata import SampleMetadata
from .paths import SamplePaths


@dataclass(frozen=True, eq=False)
class SampleSnapshot:
    """What saving needs from a sample, taken on the GUI thread. It holds
    references, not copies: changes assign new values, never mutate them."""

    paths: SamplePaths
    revision: int
    dirty: frozenset[Part]
    stale: frozenset[Output]
    metadata: SampleMetadata
    measurements: Measurements
    # What the measurement files hold
    saved_measurements: Measurements
    cells: np.ndarray | None = None
    rings: pd.DataFrame | None = None  # the rings layer's features
    image_shape: tuple[int, ...] | None = None  # of the rings layer
    scan: np.ndarray | None = None


class Sample:
    """A sample (see the module docstring)."""

    # The metadata keys that changed (none for other parts), and the part
    changed = Signal(frozenset, object)
    # Something unsaved or saved: ``dirty``, ``stale`` or the measurements
    state_changed = Signal()

    def __init__(
        self,
        paths: SamplePaths,
        metadata: SampleMetadata | None = None,
        measurements: Measurements | None = None,
    ):
        self.paths = paths
        self._metadata = (
            metadata if metadata is not None else SampleMetadata.load(paths)
        )
        self._measurements = (
            measurements
            if measurements is not None
            else Measurements.read(paths)
        )
        self._saved_measurements = self._measurements
        self.dirty: set[Part] = set()
        outputs = {
            Output.ANNOTATED_IMAGE: paths.annotated_image,
            Output.REFERENCE_PLOT: paths.reference_plot,
        }
        self.stale: set[Output] = {
            output for output, path in outputs.items() if not path.exists()
        }
        self.revision = 0
        # The fingerprints of the cells and rings (see ``fingerprints``)
        self._fingerprints: dict[Part, str] = {}

    @property
    def metadata(self) -> SampleMetadata:
        return self._metadata

    @property
    def measurements(self) -> Measurements:
        return self._measurements

    @property
    def saved_measurements(self) -> Measurements:
        """The measurements the sample's files hold."""
        return self._saved_measurements

    @property
    def out_of_date(self) -> frozenset[str]:
        """The measurement files (``CELLS_TABLE``, ``RINGS_TABLE``) whose
        cells or rings changed since they were measured."""
        return out_of_date(
            self._metadata.get(Key.MEASURED_FROM), self._fingerprints
        )

    def set_fingerprint(self, part: Part, fingerprint: str | None) -> None:
        """The fingerprint of the cells or rings (None: no layer)."""
        if fingerprint is None:
            changed = self._fingerprints.pop(part, None) is not None
        else:
            changed = self._fingerprints.get(part) != fingerprint
            self._fingerprints[part] = fingerprint
        if changed:
            self.state_changed.emit()

    @property
    def name(self) -> str:
        """The sample's name (from its metadata, else its stem)."""
        return self._metadata.get(Key.SAMPLE_NAME) or self.paths.name

    @property
    def is_unsaved(self) -> bool:
        return bool(self.dirty)

    def set(self, values: Mapping[Key, Any]) -> frozenset[Key]:
        """Set metadata ``values``; returns (and reports) the keys whose
        value changed."""
        new = self._metadata.with_values(values)
        changed = _changed_keys(self._metadata, new, values)
        if not changed:
            return changed
        old_year = self._metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
        self._metadata = new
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
        self._touch(Part.METADATA, changed)
        return changed

    def set_measurements(self, measurements: Measurements) -> None:
        self._measurements = measurements
        self._touch(Part.MEASUREMENTS)

    def layer_changed(self, part: Part) -> None:
        """The cells or rings layer changed."""
        self._touch(part)

    def _touch(self, part: Part, keys: frozenset[Key] = frozenset()) -> None:
        self.dirty.add(part)
        for output, (parts, inputs) in OUTPUT_INPUTS.items():
            if part in parts or keys & inputs:
                self.stale.add(output)
        self.revision += 1
        self.changed.emit(keys, part)
        self.state_changed.emit()

    def snapshot(self, **layers) -> SampleSnapshot:
        """What saving needs; ``layers`` are the layer values (see
        ``SampleSnapshot``)."""
        return SampleSnapshot(
            paths=self.paths,
            revision=self.revision,
            dirty=frozenset(self.dirty),
            stale=frozenset(self.stale),
            metadata=self._metadata,
            measurements=self._measurements,
            saved_measurements=self._saved_measurements,
            **layers,
        )

    def saved(
        self,
        snapshot: SampleSnapshot,
        values: Mapping[Key, Any] | None = None,
    ) -> None:
        """``snapshot`` was written, with the metadata ``values`` found while
        saving (the reference series of the plot): they are set without
        making the sample unsaved. What changed since the snapshot stays
        unsaved."""
        self._saved_measurements = snapshot.measurements
        if self.revision != snapshot.revision:
            self.state_changed.emit()
            return
        self.dirty -= snapshot.dirty
        self.stale -= snapshot.stale
        values = values or {}
        new = self._metadata.with_values(values)
        changed = _changed_keys(self._metadata, new, values)
        if changed:
            self._metadata = new
            self.changed.emit(changed, Part.METADATA)
        self.state_changed.emit()

    def __repr__(self) -> str:
        return f"Sample({self.paths.stem!r})"


def _changed_keys(old: SampleMetadata, new: SampleMetadata, keys) -> frozenset:
    return frozenset(key for key in keys if old.get(key) != new.get(key))
