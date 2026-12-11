"""
The sample being worked on: its files (``SamplePaths``), its metadata
(``SampleMetadata``, typed by ``Key``) and its state (``Sample``), per viewer
(``Workspace``).
"""

from .keys import NO_REFERENCE_SERIES, Key
from .metadata import SampleMetadata
from .paths import SamplePaths
from .sample import Sample
from .workspace import Workspace

__all__ = [
    "NO_REFERENCE_SERIES",
    "Key",
    "Sample",
    "SampleMetadata",
    "SamplePaths",
    "Workspace",
]
