"""
The names of a sample's files: its stem plus a fixed suffix.
"""

from enum import Enum


class Suffix(str, Enum):
    """What is appended to a sample's stem to name one of its files."""

    METADATA = ".metadata.json"
    CELLS = ".cells.png"
    CELLS_TABLE = ".cells_table.csv"
    RINGS = ".rings.tif"
    RINGS_TABLE = ".rings_table.csv"
    CWT = ".cwt.json"
    ANNOTATED_IMAGE = "_annotated.jpg"
    REFERENCE_PLOT = "_ReferenceSeries.jpg"


# The scan is "<stem>.scan<image extension>"
SCAN = ".scan"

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
