"""
The sample being worked on: its files (``SamplePaths``), its metadata
(``SampleMetadata``, typed by ``Key``) and its state (``Sample``), per viewer
(``Workspace``).
"""

from .keys import (
    DATA,
    GENERATED,
    NO_REFERENCE_SERIES,
    VIEW_ONLY,
    Key,
    Kind,
    LayerKey,
)
from .metadata import SampleMetadata
from .paths import SamplePaths
from .sample import Sample
from .workspace import Workspace, kind_of

__all__ = [
    "DATA",
    "GENERATED",
    "NO_REFERENCE_SERIES",
    "VIEW_ONLY",
    "Key",
    "Kind",
    "LayerKey",
    "Sample",
    "SampleMetadata",
    "SamplePaths",
    "Workspace",
    "kind_of",
]
