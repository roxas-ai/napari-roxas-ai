"""
Our own tools.
- Lasso and line select on shapes (``StrokeSelectTool``), and the vertex
  lasso on the vertices of shapes (shown on a ``VertexMirror``): their
  strokes are drawn by a ``StrokeDrawer`` on the ``SelectionOutline``.
"""

from ._outline import SelectionOutline
from ._stroke import StrokeDrawer, StrokeSelectTool
from ._vertex_mirror import VertexMirror
from .lasso import LASSO, LASSO_TOOL, LassoSelectTool
from .line import LINE_SELECT, LINE_SELECT_TOOL, LineSelectTool
from .vertex_lasso import VERTEX_LASSO, VERTEX_LASSO_TOOL, VertexLassoTool

__all__ = [
    "LASSO",
    "LASSO_TOOL",
    "LINE_SELECT",
    "LINE_SELECT_TOOL",
    "VERTEX_LASSO",
    "VERTEX_LASSO_TOOL",
    "LassoSelectTool",
    "LineSelectTool",
    "SelectionOutline",
    "StrokeDrawer",
    "StrokeSelectTool",
    "VertexLassoTool",
    "VertexMirror",
]
