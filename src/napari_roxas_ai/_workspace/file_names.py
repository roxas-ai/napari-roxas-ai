"""
The names of a sample's files: its stem plus a fixed suffix.
"""

from enum import Enum


class Suffix(str, Enum):
    """What is appended to a sample's stem to name one of its files."""

    METADATA = ".metadata.json"
    CELLS = ".cells.png"
    CELLS_TABLE = ".cells_data.csv"
    RINGS = ".rings.svg"
    RINGS_TABLE = ".rings_data.csv"
    CWT = ".cwt.json"
    ANNOTATED_IMAGE = "_annotated.jpg"
    REFERENCE_PLOT = "_xdated_series.jpg"


# The scan is "<stem>.scan<image extension>"
SCAN_SUFFIX = ".rxs"

# A project's crossdating file (the reference series), in a sample's folder or
# one above it
CROSSDATING = ".xdating.txt"

# The extensions a scan image can have (lower case)
IMAGE_EXTENSIONS = frozenset(
    {
        ".jpg",
        ".jpeg",
        ".jpe",
        ".jfif",
        ".png",
        ".tif",
        ".tiff",
        ".bmp",
        ".dib",
        ".jp2",
    }
)
