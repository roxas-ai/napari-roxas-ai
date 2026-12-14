"""
StrokeDrawer: draws a stroke (a lasso, a line) with the mouse on the layer
of a tool. StrokeSelectTool: napari's Shapes select mode where a drag draws
a stroke whose hit shapes become napari's selection.
"""

from contextlib import contextmanager

import numpy as np

from .._controller import CustomTool
from ._outline import SelectionOutline


def data_position(layer, event) -> np.ndarray:
    """The position of a mouse ``event`` in the (2D) data of ``layer``."""
    return np.asarray(layer.world_to_data(event.position), float)[-2:]


def select_shapes(layer, selected: set[int]) -> None:
    """Make ``selected`` napari's selection of the Shapes ``layer``."""
    # napari redraws the highlight on a selection change *before* it clears
    # its outline cache, so the redraw can use stale outlines (shown until
    # the hovered shape changes). A change that is not the last one only
    # clears the cache: go through an empty selection (from an empty one,
    # through the new one first) before the new selection.
    if not layer.selected_data:
        layer.selected_data = selected
    layer.selected_data = set()
    layer.selected_data = selected


class StrokeDrawer:
    """
    Draws a stroke while the mouse is dragged on the layer of a tool, shown
    on the layer's ``SelectionOutline`` (without one, it is not shown).

    Attached while its tool is active (``attach``, ``detach``): the cursor
    is a cross, Escape cancels the stroke being drawn. ``draw`` runs in the
    tool's drag callback (``stroke = yield from drawer.draw(event)``).

    While a stroke is drawn (and in ``select_suspended``) the layer is in
    pan_zoom mode without panning, which takes napari's select drag out of
    its drag callbacks; back in select mode once released.
    """

    def __init__(self, closed: bool):
        self.closed = closed
        self._tools = None
        self._layer = None
        self._outline: SelectionOutline | None = None
        self._stroke: list | None = None
        self._cursor = "standard"

    @property
    def is_drawing(self) -> bool:
        return self._stroke is not None

    def attach(self, tools, layer) -> None:
        self._tools, self._layer = tools, layer
        self._outline = SelectionOutline.of(layer)
        layer.bind_key("Escape", self.cancel, overwrite=True)
        self._cursor = layer.cursor
        layer.cursor = "cross"

    def detach(self) -> None:
        layer = self._layer
        if layer is None:
            return
        self.cancel()
        layer.bind_key("Escape", None)
        if layer.mode == "select":
            layer.cursor = self._cursor
        self._tools = self._layer = self._outline = None

    def cancel(self, _layer=None) -> None:
        """Cancel the stroke being drawn."""
        self._stroke = None
        if self._outline is not None:
            self._outline.clear()

    @contextmanager
    def select_suspended(self):
        """napari's select drag kept out (e.g. while the tool drags)."""
        tools, layer = self._tools, self._layer
        tools.set_mode(layer, "pan_zoom")
        layer.mouse_pan = False
        layer.cursor = "cross"
        try:
            yield
        finally:
            if self._tools is tools:  # still attached
                tools.set_mode(layer, "select")
                layer.cursor = "cross"

    def draw(self, event):
        """
        Draw a stroke from the press ``event`` until released (a generator,
        to run in a drag callback). Returns its points (Nx2, data
        coordinates), or None if it was cancelled or the tool turned off.
        """
        layer = self._layer
        stroke = [data_position(layer, event)]
        self._stroke = stroke
        with self.select_suspended():
            yield
            while event.type == "mouse_move":
                if self._stroke is stroke:
                    point = data_position(layer, event)
                    if not np.array_equal(point, stroke[-1]):
                        stroke.append(point)
                        if self._outline is not None:
                            self._outline.show(np.array(stroke), self.closed)
                yield
        if self._stroke is not stroke:
            return None  # cancelled (Escape) or turned off
        self.cancel()
        return np.array(stroke)


class StrokeSelectTool(CustomTool):
    """
    Napari's Shapes select mode where a drag draws a stroke (a lasso, a
    line, ...) whose hit shapes become napari's selection.

    Interactions with the selection are left to napari (move, resize).
    Any other drag, also on an unselected shape, draws a stroke
    (``StrokeDrawer``); on release, the shapes it ``hits`` become napari's
    selection (Shift: added to it).
    """

    closed: bool = False
    min_points: int = 2
    uses_outline = True

    def __init__(self, viewer):
        self._viewer = viewer
        self._tools = None
        self._drawer = StrokeDrawer(self.closed)

    def hits(self, shapes, points: np.ndarray) -> set[int]:
        """The indices of the ``shapes`` (Nx2 arrays) the stroke selects."""
        raise NotImplementedError

    @property
    def is_drawing(self) -> bool:
        return self._drawer.is_drawing

    def activate(self, tools, layer) -> None:
        self._tools = tools
        tools.set_mode(layer, "select")
        # First, to run before (and instead of) napari's select drag
        layer.mouse_drag_callbacks.insert(0, self._on_drag)
        self._drawer.attach(tools, layer)

    def deactivate(self, tools, layer) -> None:
        self._tools = None
        if self._on_drag in layer.mouse_drag_callbacks:
            layer.mouse_drag_callbacks.remove(self._on_drag)
        self._drawer.detach()

    def _on_drag(self, layer, event):
        tools = self._tools
        if tools is None or event.button != 1:
            return
        shape, vertex = layer.get_value(event.position, world=True)
        if vertex is not None or shape in layer.selected_data:
            # On the selection (a selected shape or a handle of its box):
            # napari moves or resizes it
            return

        stroke = yield from self._drawer.draw(event)
        if stroke is None:
            return
        selected = (
            set(layer.selected_data) if "Shift" in event.modifiers else set()
        )
        if len(stroke) >= self.min_points:
            selected |= self.hits(layer.data, stroke)
        select_shapes(layer, selected)
        tools.update_actions()
