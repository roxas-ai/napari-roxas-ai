"""
napari's writers (File > Save) and the annotated image. The sample's files
are written by the files themselves (``_workspace.files``).
"""

from .napari_writer import write_multiple_layers, write_single_layer

__all__ = [
    "write_multiple_layers",
    "write_single_layer",
]
