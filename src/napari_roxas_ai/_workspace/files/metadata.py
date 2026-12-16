"""The metadata file of a sample (``<sample>.metadata.json``)."""

from __future__ import annotations

import json
from dataclasses import dataclass

from ..keys import Key
from ..metadata import SampleMetadata
from .base import DataFile


@dataclass(frozen=True)
class MetadataFile(DataFile):
    """The metadata as JSON (see ``SampleMetadata``)."""

    def read(self, paths) -> SampleMetadata:
        """The sample's metadata; empty without a metadata file."""
        metadata = super().read(paths)
        return SampleMetadata() if metadata is None else metadata

    def load(self, paths):
        """The sample's metadata and its fingerprint; empty without a
        metadata file (as if it held no values)."""
        loaded = super().load(paths)
        if loaded is None:
            empty = SampleMetadata()
            return empty, self.fingerprint(empty)
        return loaded

    def decode(self, data: bytes) -> SampleMetadata:
        return SampleMetadata.from_json(json.loads(data.decode("utf-8")))

    def encode(self, content: SampleMetadata, paths) -> bytes:
        """As JSON, stamped with the plugin version."""
        from napari_roxas_ai import __version__

        data = content.to_json()
        data[Key.FILES_VERSION.value] = __version__
        return json.dumps(data, indent=4).encode("utf-8")

    def fingerprint(self, content: SampleMetadata) -> str:
        return content.fingerprint()
