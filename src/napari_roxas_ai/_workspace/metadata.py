"""
``SampleMetadata``: the metadata of a sample, typed by ``Key``.

It is kept in the sample's ``.metadata.json`` (``files.METADATA``). Entries
of the file that are neither ``Key``s nor user-defined fields are kept as
they are (``other``), so that writing it back loses none.
"""

import hashlib
import json
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import Any

import numpy as np

from napari_roxas_ai._settings import SettingsManager

from .keys import SPEC, Key


def custom_field_ids() -> tuple[str, ...]:
    """The ids of the user-defined metadata fields of the settings (those
    that are no ``Key``)."""
    fields = SettingsManager().get("samples_metadata.fields") or []
    known = {key.value for key in Key}
    return tuple(
        field["id"]
        for field in fields
        if isinstance(field, dict)
        and isinstance(field.get("id"), str)
        and field["id"] not in known
    )


def _plain(value: Any) -> Any:
    """numpy scalars as Python values."""
    return value.item() if isinstance(value, np.generic) else value


def _check(key: Key, value: Any) -> Any:
    if not isinstance(key, Key):
        raise TypeError(f"Metadata keys are Key members, not {key!r}")
    value = _plain(value)
    spec_type = SPEC[key].type
    if value is not None and type(value) is not spec_type:
        raise TypeError(
            f"{key.name} takes {spec_type.__name__}, "
            f"not {type(value).__name__}"
        )
    return value


def _from_file(key: Key, value: Any) -> Any:
    """A value as read from a file (unchecked; whole numbers of float keys
    as floats)."""
    value = _plain(value)
    if SPEC[key].type is float and type(value) is int:
        return float(value)
    return value


class SampleMetadata(Mapping):
    """
    Read-only mapping ``Key`` -> value. ``with_values`` returns a changed
    copy; user-defined fields are in ``custom`` (``with_custom``).
    """

    def __init__(
        self,
        values: Mapping[Key, Any] | None = None,
        custom: Mapping[str, Any] | None = None,
        other: Mapping[str, Any] | None = None,
    ):
        self._values = {
            key: _check(key, v) for key, v in (values or {}).items()
        }
        self._custom = dict(custom or {})
        # The file's other entries, kept as they are
        self._other = dict(other or {})

    # -- Mapping --

    def __getitem__(self, key: Key) -> Any:
        if not isinstance(key, Key):
            raise TypeError(f"Metadata keys are Key members, not {key!r}")
        return self._values[key]

    def __iter__(self) -> Iterator[Key]:
        return iter(self._values)

    def __len__(self) -> int:
        return len(self._values)

    def __contains__(self, key: object) -> bool:
        if not isinstance(key, Key):
            raise TypeError(f"Metadata keys are Key members, not {key!r}")
        return key in self._values

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, SampleMetadata):
            return NotImplemented
        return (
            self._values == other._values
            and self._custom == other._custom
            and self._other == other._other
        )

    def __repr__(self) -> str:
        values = {key.value: value for key, value in self._values.items()}
        return f"SampleMetadata({values}, custom={self._custom})"

    @property
    def custom(self) -> Mapping[str, Any]:
        return MappingProxyType(self._custom)

    # -- Changed copies --

    def with_values(self, values: Mapping[Key, Any]) -> "SampleMetadata":
        """A copy with ``values`` set (checked: ``Key`` members of the
        right type)."""
        checked = {key: _check(key, value) for key, value in values.items()}
        return SampleMetadata(
            {**self._values, **checked}, self._custom, self._other
        )

    def with_custom(self, values: Mapping[str, Any]) -> "SampleMetadata":
        """A copy with user-defined ``values`` set (ids of the settings'
        user-defined fields only)."""
        ids = custom_field_ids()
        unknown = [name for name in values if name not in ids]
        if unknown:
            raise KeyError(f"No user-defined metadata fields {unknown}")
        return SampleMetadata(
            self._values, {**self._custom, **values}, self._other
        )

    # -- JSON --

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> "SampleMetadata":
        """From the contents of a metadata file (entries that are neither
        ``Key``s nor user-defined fields: kept as they are)."""
        known = {key.value: key for key in Key}
        ids = custom_field_ids()
        values = {
            known[name]: _from_file(known[name], v)
            for name, v in data.items()
            if name in known
        }
        custom = {name: v for name, v in data.items() if name in ids}
        other = {
            name: v
            for name, v in data.items()
            if name not in known and name not in ids
        }
        metadata = cls(custom=custom, other=other)
        metadata._values = values  # Unchecked: as the file has them
        return metadata

    def to_json(self) -> dict[str, Any]:
        """As written to a metadata file (floats rounded to their key's
        decimals)."""
        data = dict(self._other)
        for key, value in self._values.items():
            decimals = SPEC[key].decimals
            if decimals is not None and isinstance(value, float):
                value = round(value, decimals)
            data[key.value] = value
        data.update(self._custom)
        return data

    def fingerprint(self, key: Key | None = None) -> str:
        """The fingerprint of a value (None when not set), or with no
        ``key``, of all of it as its file holds it: a value of None is no
        value. It tells whether a file holds the metadata (see ``files``),
        and records what a file was made from (``Key.BUILT_FROM``)."""
        if key is not None:
            return _json_fingerprint(self.get(key))
        values = self.to_json()
        # The stamp of the file writing it, not the sample's (see Key)
        values.pop(Key.FILES_VERSION.value, None)
        return _json_fingerprint(
            {name: value for name, value in values.items() if value is not None}
        )


def _json_fingerprint(value: Any) -> str:
    text = json.dumps(value, sort_keys=True, default=str)
    return hashlib.sha1(text.encode()).hexdigest()
