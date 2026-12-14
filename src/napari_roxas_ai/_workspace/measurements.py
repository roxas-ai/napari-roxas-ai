"""
``Measurements``: what measuring a sample gives, kept with the sample until
it is saved.

- ``cells``: the cells table (``<sample>.cells_table.csv``);
- ``rings``: the rings table (``<sample>.rings_table.csv``);
- ``cwt``: the CWT visualisation data, the measured cell walls as circles
  (``<sample>.cwt.json``).

Each is None when there is none. A ``Measurements`` is never changed in
place: changes make a new one (``dataclasses.replace``).
"""

import json
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from .paths import SamplePaths

_YEAR = "YEAR"


@dataclass(frozen=True)
class Measurements:
    cells: pd.DataFrame | None = None
    rings: pd.DataFrame | None = None
    cwt: dict | None = None

    @classmethod
    def read(cls, paths: SamplePaths) -> "Measurements":
        """The measurements in the sample's files (those it has)."""
        return cls(
            cells=_read_table(paths.cells_table),
            rings=_read_table(paths.rings_table),
            cwt=_read_json(paths.cwt),
        )

    def shifted(self, offset: int) -> "Measurements":
        """These measurements with the ring years shifted by ``offset``
        (the sample's outmost year changed, not its rings)."""
        return Measurements(
            cells=_shift_years(self.cells, offset),
            rings=_shift_years(self.rings, offset),
            cwt=self.cwt,
        )


def _read_table(path: Path) -> pd.DataFrame | None:
    try:
        return pd.read_csv(path, sep=";", encoding="utf-8-sig")
    except (OSError, ValueError):
        return None


def _read_json(path: Path) -> dict | None:
    try:
        with path.open(encoding="utf-8") as file:
            return json.load(file)
    except (OSError, ValueError):
        return None


def _shift_years(table: pd.DataFrame | None, offset: int):
    if table is None or _YEAR not in table.columns or not offset:
        return table
    shifted = table.copy()
    shifted[_YEAR] = pd.to_numeric(shifted[_YEAR], errors="coerce") + offset
    if shifted[_YEAR].notna().all():
        shifted[_YEAR] = shifted[_YEAR].astype(int)
    return shifted
