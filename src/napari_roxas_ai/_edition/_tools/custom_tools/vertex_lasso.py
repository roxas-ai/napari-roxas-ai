"""
VertexLassoTool: a lasso on the vertices of the edited Shapes layer. The
layer stays the active layer (its shortcuts and controls stay); its
vertices are shown and selected on a ``VertexMirror``, which the tool drags
and deletes.
"""

from collections.abc import Callable
from pathlib import Path

import numpy as np

from .._controller import CustomTool
from .._toolbar import ToolSpec
from ..napari_tools.shapes import DELETE, SHAPES_ACTIONS
from ._stroke import StrokeDrawer, data_position, select_shapes
from ._vertex_mirror import VertexMirror
from .lasso import LassoSelectTool

VERTEX_LASSO = "vertex_lasso"

VERTEX_LASSO_TOOL = ToolSpec(
    VERTEX_LASSO,
    str(Path(__file__).parent.parent / "icons" / "lasso_select.svg"),
    "Lasso select vertices",
    shortcut="S",
    attributes_descriptor=(
        "Shift+Drag to add to the selection. Drag the selection to move "
        "it, Delete to delete it"
    ),
)

# Vertices closer than this (data units) are the same place
COINCIDENT = 1e-3


def delete_keys() -> list[str]:
    """
    The keys of napari's delete of shapes, as set in its preferences
    (default: 3, Delete, Backspace): they run the page's Delete action.
    """
    return [str(key) for key in SHAPES_ACTIONS[DELETE].keys()]


# napari's Shapes modes keeping the selected shapes (switching to the others,
# drawing modes, clears it)
SELECTING_MODES = {"select", "direct", "vertex_insert", "vertex_remove", "pan_zoom"}


class VertexLassoTool(CustomTool):
    """
    A lasso selecting vertices. For an edit session, the tool shows the
    vertices of the edited layer on a ``VertexMirror`` (``undoable`` and
    ``normalize``: see there); picked, they are shown and the lasso
    (``StrokeDrawer``) selects them (Shift: added). A drag on a selected
    vertex moves the selection; Delete deletes it. Put away, the shapes of
    the selected vertices become napari's selection (e.g. to insert or
    remove vertices there with napari's tools); with none selected, the
    shapes the last delete took vertices from.

    Where vertices of several shapes coincide, only the topmost shape's
    vertex is selected.

    The page's Delete action is ``delete`` (with ``action_states``): the
    selected vertices if any, otherwise the selected shapes.
    """

    spec = VERTEX_LASSO_TOOL
    uses_outline = True

    def __init__(
        self,
        viewer,
        *,
        undoable: Callable | None = None,
        normalize: Callable[[np.ndarray], np.ndarray] | None = None,
    ):
        self._viewer = viewer
        self._undoable = undoable
        self._normalize = normalize
        self._drawer = StrokeDrawer(closed=True)
        self._tools = None
        self._mirror: VertexMirror | None = None
        # The delete keys bound while active
        self._delete_keys: list[str] = []

    @property
    def mirror(self) -> VertexMirror | None:
        """The vertices of the edit session (None: no session)."""
        return self._mirror

    # -- Edit session --

    def start(self, tools, layer) -> None:
        self._mirror = VertexMirror(
            self._viewer,
            layer,
            undoable=self._undoable,
            normalize=self._normalize,
        )

    def stop(self, tools, layer) -> None:
        mirror, self._mirror = self._mirror, None
        if mirror is not None:
            mirror.remove()

    # -- Tool --

    def activate(self, tools, layer) -> None:
        self._tools = tools
        tools.set_mode(layer, "select")
        # First, to run before (and instead of) napari's select drag
        layer.mouse_drag_callbacks.insert(0, self._on_drag)
        self._drawer.attach(tools, layer)
        # The selection is the vertices
        layer.selected_data = set()
        self._delete_keys = delete_keys()
        for key in self._delete_keys:
            layer.bind_key(
                key, lambda _layer: tools.run_action(DELETE), overwrite=True
            )
        if self._mirror is not None:
            self._mirror.visible = True

    def deactivate(self, tools, layer) -> None:
        self._tools = None
        if self._on_drag in layer.mouse_drag_callbacks:
            layer.mouse_drag_callbacks.remove(self._on_drag)
        self._drawer.detach()
        for key in self._delete_keys:
            layer.bind_key(key, None)
        self._delete_keys = []
        mirror = self._mirror
        if mirror is None:
            return
        # Called before the next tool sets its mode (or after napari's)
        if str(layer.mode) in SELECTING_MODES:
            shapes = self._shapes_of(mirror.selected) or mirror.edited_shapes
            select_shapes(layer, shapes)
        mirror.selected = set()
        mirror.visible = False

    # -- Delete action --

    def delete(self, layer) -> None:
        """The selected vertices if any, otherwise the selected shapes."""
        mirror = self._mirror
        if mirror is not None and mirror.selected:
            mirror.delete(mirror.selected)
        else:
            layer.remove_selected()

    def action_states(self, layer) -> dict[str, bool]:
        vertices = self._mirror is not None and bool(self._mirror.selected)
        return {DELETE: vertices or len(layer.selected_data) > 0}

    # -- Internals --

    def _on_drag(self, layer, event):
        tools, mirror = self._tools, self._mirror
        if tools is None or mirror is None or event.button != 1:
            return
        start = data_position(layer, event)
        selected = mirror.selected
        if mirror.at(start, selected) is not None:
            # On the selection: dragged, written live, one undo step
            with self._drawer.select_suspended(), mirror.editing():
                yield
                while event.type == "mouse_move":
                    mirror.move(selected, data_position(layer, event) - start)
                    yield
            return

        stroke = yield from self._drawer.draw(event)
        if stroke is None:
            return
        if "Shift" not in event.modifiers:
            selected = set()
        if len(stroke) >= 3:
            selected |= self._hits(stroke)
        mirror.selected = selected
        tools.update_actions()

    def _shapes_of(self, vertices: set[int]) -> set[int]:
        """The shapes the mirror's ``vertices`` (indices) belong to."""
        shapes = self._mirror.layer.features["shape"].to_numpy()
        return {int(shapes[i]) for i in vertices}

    def _hits(self, stroke: np.ndarray) -> set[int]:
        points = np.asarray(self._mirror.layer.data, dtype=float)
        hit = LassoSelectTool.hits([p[None] for p in points], stroke)
        shapes = np.asarray(self._mirror.layer.features["shape"], dtype=int)
        return topmost(hit, points, shapes)


def topmost(hit: set[int], points: np.ndarray, shapes: np.ndarray) -> set[int]:
    """
    The ``hit`` points, but of the points at the same place (within
    ``COINCIDENT``), only those of the topmost shape (the highest index of
    ``shapes``).
    """

    def place(index):
        return tuple(np.round(points[index] / COINCIDENT).astype(int))

    top: dict = {}
    for index in hit:
        top[place(index)] = max(top.get(place(index), -1), shapes[index])
    return {i for i in hit if shapes[i] == top[place(i)]}
