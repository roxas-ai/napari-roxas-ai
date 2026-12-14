"""
napari's own Labels and Shapes tools as offered in the tools panel: which
modes, their pages (toolbar layout, actions, options).
Selecting one is just ``layer.mode = name``.
"""

from .labels import LABELS_LAYOUT, LABELS_TOOLS, labels_page
from .shapes import (
    DELETE,
    SHAPES_ACTIONS,
    SHAPES_TOOLS,
    shapes_action_states,
    shapes_actions,
    shapes_page,
)

__all__ = [
    "DELETE",
    "LABELS_LAYOUT",
    "LABELS_TOOLS",
    "SHAPES_ACTIONS",
    "SHAPES_TOOLS",
    "labels_page",
    "shapes_action_states",
    "shapes_actions",
    "shapes_page",
]
