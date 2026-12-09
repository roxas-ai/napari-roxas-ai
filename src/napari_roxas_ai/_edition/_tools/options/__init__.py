"""
Tool options: one file per option (a ``ToolOption`` subclass).

Each page of the tools panel lists the options it shows (``ToolPage.options``).
"""

from ._base import OptionsBox, ToolOption
from .brush_size import BrushSize
from .opacity import Opacity

__all__ = [
    "BrushSize",
    "Opacity",
    "OptionsBox",
    "ToolOption",
]
