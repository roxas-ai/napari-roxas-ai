"""
The measurement files of a sample: its cells and rings tables (CSV) and its
CWT data (JSON).

They are kept as measured, byte for byte: their fingerprint is that of their
bytes. Measuring encodes them in its job (tables of tens of thousands of
rows take a second), and reading has the bytes already. A table renumbered
to new ring years (``renumbered``) is not encoded again: its fingerprint is
derived from the table's (``shifted``).

An unreadable file is read as none.
"""

from __future__ import annotations

import io
import json
from abc import abstractmethod
from dataclasses import dataclass
from typing import Any

import pandas as pd

from napari_roxas_ai._utils._metadata_keys import sanitize_metadata_floats

from ._table_formats import format_cells_output_table, format_rings_output_table
from .base import DataFile, sha1

_YEAR = "YEAR"
# Separates a table's fingerprint from the years it was renumbered by
_SHIFTED = "@"


@dataclass(frozen=True)
class BytesFile(DataFile):
    """A file fingerprinted by its bytes (it needs nothing of the sample to
    be encoded)."""

    def fingerprint(self, content) -> str:
        return self.fingerprint_bytes(self.encode(content, None))

    @staticmethod
    def fingerprint_bytes(data: bytes) -> str:
        """The fingerprint of the file's bytes."""
        return sha1(data)

    def fingerprint_read(self, content, data: bytes) -> str:
        return self.fingerprint_bytes(data)

    def load(self, paths):
        try:
            return super().load(paths)
        except ValueError:  # Unreadable: as if there were none
            return None


@dataclass(frozen=True)
class TableFile(BytesFile):
    """A measurement table: a CSV (``;``-separated, UTF-8 with BOM) of the
    table as ``format`` gives it."""

    @abstractmethod
    def format(self, measured: pd.DataFrame, sample_name: str) -> pd.DataFrame:
        """The table, as kept, of what measuring gives."""

    def encode(self, content: pd.DataFrame, paths) -> bytes:
        return content.to_csv(sep=";", index=False).encode("utf-8-sig")

    def decode(self, data: bytes) -> pd.DataFrame:
        return pd.read_csv(io.BytesIO(data), sep=";", encoding="utf-8-sig")

    @staticmethod
    def renumbered(table: pd.DataFrame, offset: int) -> pd.DataFrame:
        """The table with its ring years shifted by ``offset`` (the same
        table if it has none)."""
        if _YEAR not in table.columns or not offset:
            return table
        shifted = table.copy()
        shifted[_YEAR] = pd.to_numeric(shifted[_YEAR], errors="coerce") + offset
        if shifted[_YEAR].notna().all():
            shifted[_YEAR] = shifted[_YEAR].astype(int)
        return shifted

    @staticmethod
    def shifted(fingerprint: str | None, offset: int) -> str | None:
        """The fingerprint of a table renumbered by ``offset`` years, from
        the table's: renumbering back gives the table's again (the offset
        since the table as encoded is part of the fingerprint)."""
        if fingerprint is None or not offset:
            return fingerprint
        encoded, _, earlier = fingerprint.partition(_SHIFTED)
        total = int(earlier or 0) + offset
        return f"{encoded}{_SHIFTED}{total:+d}" if total else encoded


@dataclass(frozen=True)
class CellsTableFile(TableFile):
    def format(self, measured, sample_name):
        return format_cells_output_table(measured, sample_name)


@dataclass(frozen=True)
class RingsTableFile(TableFile):
    def format(self, measured, sample_name):
        return format_rings_output_table(measured, sample_name)


@dataclass(frozen=True)
class JsonFile(BytesFile):
    """JSON data, its floats rounded (2 decimals unless the key says
    otherwise)."""

    def encode(self, content: dict[str, Any], paths) -> bytes:
        rounded = sanitize_metadata_floats(content, default_decimals=2)
        return json.dumps(rounded, indent=2).encode("utf-8")

    def decode(self, data: bytes) -> dict[str, Any]:
        return json.loads(data.decode("utf-8"))
