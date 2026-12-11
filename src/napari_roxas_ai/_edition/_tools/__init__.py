"""
Editing tools: the tools panel of the edit sessions.

- ``napari_tools/``: napari's own Labels and Shapes tools we offer, and the
  pages built from them (``labels_page``, ``shapes_page``);
- ``custom_tools/``: our own tools (lasso, line select, vertex lasso);
- ``options/``: tool and layer options;
- ``_page``: what a page of the panel offers (``ToolPage``);
- ``_controller``: binds a toolbar to a layer (``LayerTools``), ``CustomTool``;
- ``_companion``: layers belonging to another layer (``CompanionLayer``);
- ``_toolbar``, ``_panel``: the widgets.
"""

from ._controller import UNDO, UNDO_ACTION, CustomTool, LayerTools
from ._page import ToolPage, layout_rows
from ._panel import PIXEL, VECTOR, EditToolsPanel
from ._toolbar import ToolBar, ToolSpec
from .custom_tools import (
    LASSO,
    LASSO_TOOL,
    LINE_SELECT,
    LINE_SELECT_TOOL,
    VERTEX_LASSO,
    VERTEX_LASSO_TOOL,
    LassoSelectTool,
    LineSelectTool,
    SelectionOutline,
    StrokeDrawer,
    StrokeSelectTool,
    VertexLassoTool,
    VertexMirror,
)
from .napari_tools import (
    DELETE,
    LABELS_LAYOUT,
    LABELS_TOOLS,
    SHAPES_ACTIONS,
    SHAPES_TOOLS,
    labels_page,
    shapes_action_states,
    shapes_actions,
    shapes_page,
)

__all__ = [
    "DELETE",
    "LABELS_LAYOUT",
    "LABELS_TOOLS",
    "LASSO",
    "LASSO_TOOL",
    "LINE_SELECT",
    "LINE_SELECT_TOOL",
    "PIXEL",
    "SHAPES_ACTIONS",
    "SHAPES_TOOLS",
    "UNDO",
    "UNDO_ACTION",
    "VECTOR",
    "VERTEX_LASSO",
    "VERTEX_LASSO_TOOL",
    "CustomTool",
    "EditToolsPanel",
    "LassoSelectTool",
    "LayerTools",
    "LineSelectTool",
    "SelectionOutline",
    "StrokeDrawer",
    "StrokeSelectTool",
    "ToolBar",
    "ToolPage",
    "ToolSpec",
    "VertexLassoTool",
    "VertexMirror",
    "labels_page",
    "layout_rows",
    "shapes_action_states",
    "shapes_actions",
    "shapes_page",
]
