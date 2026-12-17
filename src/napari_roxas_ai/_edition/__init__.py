"""
Edition module for modifying napari layers.
"""

from ._cells_layer_editor import CellsLayerEditorWidget
from ._rings_layer_editor import RingsLayerEditorWidget

__all__ = (
    "CellsLayerEditorWidget",
    "RingsLayerEditorWidget",
)
