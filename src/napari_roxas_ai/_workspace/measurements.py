"""
``Measurements``: what measuring a sample gives, kept with the sample until
it is saved.

- ``cells``: the cells table (``<sample>.cells_table.csv``);
- ``rings``: the rings table (``<sample>.rings_table.csv``);
- ``cwt``: the CWT visualisation data, the measured cell walls as circles
  (``<sample>.cwt.json``).

Each is None when there is none. A ``Measurements`` is never changed in
place: changes make a new one (``updated``, ``shifted``).

Each carries the fingerprint of the file that holds it (``fingerprint``):
read, the file's bytes; measured, the bytes the writer will write (given by
the measuring code); renumbered, derived from those and the years it was
renumbered by, so that renumbering back gives them again.
"""

import io
import json
from collections.abc import Mapping
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from .files import HELD_FILES, BytesFile
from .keys import Data
from .paths import SamplePaths

_YEAR = "YEAR"
_MEMBERS = {Data.CELLS_TABLE: "cells", Data.RINGS_TABLE: "rings", Data.CWT: "cwt"}


@dataclass(frozen=True)
class Measurements:
    cells: pd.DataFrame | None = None
    rings: pd.DataFrame | None = None
    cwt: dict | None = None
    # The fingerprint of each, before renumbering (see the module docstring)
    fingerprints: Mapping[Data, str] = field(default_factory=dict)
    # The years each table was renumbered by since
    year_offsets: Mapping[Data, int] = field(default_factory=dict)

    @classmethod
    def read(cls, paths: SamplePaths) -> "Measurements":
        """The measurements in the sample's files (those it has)."""
        files = {
            Data.CELLS_TABLE: paths.cells_table,
            Data.RINGS_TABLE: paths.rings_table,
            Data.CWT: paths.cwt,
        }
        values, fingerprints = {}, {}
        for data, path in files.items():
            content = _read_bytes(path)
            parse = _read_json if data is Data.CWT else _read_table
            value = None if content is None else parse(content)
            if value is not None:
                values[_MEMBERS[data]] = value
                fingerprints[data] = HELD_FILES[data].fingerprint(content)
        return cls(**values, fingerprints=fingerprints)

    def value(self, data: Data):
        return getattr(self, _MEMBERS[data])

    def fingerprint(self, data: Data) -> str | None:
        """The fingerprint of the file that would hold ``data``; None
        without it. One the measuring code didn't give is the object's own:
        new, until saved."""
        value = self.value(data)
        if value is None:
            return None
        fingerprint = self.fingerprints.get(data, f"object:{id(value)}")
        return BytesFile.shifted(
            fingerprint, self.year_offsets.get(data, 0)
        )

    def updated(self, new: "Measurements") -> "Measurements":
        """These measurements with those ``new`` has (with their
        fingerprints)."""
        values = {
            member: getattr(new, member)
            if new.value(data) is not None
            else getattr(self, member)
            for data, member in _MEMBERS.items()
        }
        replaced = {data for data in _MEMBERS if new.value(data) is not None}
        return Measurements(
            **values,
            fingerprints=_merge(self.fingerprints, new.fingerprints, replaced),
            year_offsets=_merge(self.year_offsets, new.year_offsets, replaced),
        )

    def shifted(self, offset: int) -> "Measurements":
        """These measurements with the ring years shifted by ``offset``
        (the sample's outmost year changed, not its rings)."""
        cells = _shift_years(self.cells, offset)
        rings = _shift_years(self.rings, offset)
        offsets = dict(self.year_offsets)
        for data, old, new in (
            (Data.CELLS_TABLE, self.cells, cells),
            (Data.RINGS_TABLE, self.rings, rings),
        ):
            if new is not old:
                offsets[data] = offsets.get(data, 0) + offset
        return Measurements(
            cells=cells,
            rings=rings,
            cwt=self.cwt,
            fingerprints=self.fingerprints,
            year_offsets=offsets,
        )


def _merge(old: Mapping, new: Mapping, replaced: set) -> dict:
    kept = {data: value for data, value in old.items() if data not in replaced}
    return {**kept, **{d: v for d, v in new.items() if d in replaced}}


def _read_bytes(path: Path) -> bytes | None:
    try:
        return Path(path).read_bytes()
    except OSError:
        return None


def _read_table(content: bytes) -> pd.DataFrame | None:
    try:
        return pd.read_csv(io.BytesIO(content), sep=";", encoding="utf-8-sig")
    except ValueError:
        return None


def _read_json(content: bytes) -> dict | None:
    try:
        return json.loads(content.decode("utf-8"))
    except ValueError:
        return None


def _shift_years(table: pd.DataFrame | None, offset: int):
    if table is None or _YEAR not in table.columns or not offset:
        return table
    shifted = table.copy()
    shifted[_YEAR] = pd.to_numeric(shifted[_YEAR], errors="coerce") + offset
    if shifted[_YEAR].notna().all():
        shifted[_YEAR] = shifted[_YEAR].astype(int)
    return shifted
