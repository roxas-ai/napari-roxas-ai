from collections.abc import Callable, Mapping, Sequence

from .._controller import UNDO, UNDO_ACTION, CustomTool
from .._page import ToolPage, layout_rows
from .._toolbar import ToolSpec
from ..options import Opacity

DELETE = "delete"

# napari's Shapes modes a page may offer (no layer transform, rectangles,
# ellipses or lines), with the napari actions whose shortcuts they show
SHAPES_TOOLS = {
    "pan_zoom": ToolSpec(
        "pan_zoom",
        "pan_arrows",
        "Pan/zoom",
        action="napari:activate_shapes_pan_zoom_mode",
    ),
    "select": ToolSpec(
        "select",
        "select",
        "Select shapes",
        action="napari:activate_select_mode",
    ),
    "direct": ToolSpec(
        "direct",
        "direct",
        "Select vertices",
        action="napari:activate_direct_mode",
    ),
    "vertex_insert": ToolSpec(
        "vertex_insert",
        "vertex_insert",
        "Insert vertex",
        action="napari:activate_vertex_insert_mode",
    ),
    "vertex_remove": ToolSpec(
        "vertex_remove",
        "vertex_remove",
        "Remove vertex",
        action="napari:activate_vertex_remove_mode",
    ),
    "add_polygon": ToolSpec(
        "add_polygon",
        "polygon",
        "Add polygons",
        action="napari:activate_add_polygon_mode",
    ),
    "add_polygon_lasso": ToolSpec(
        "add_polygon_lasso",
        "polygon_lasso",
        "Add polygons with a lasso",
        action="napari:activate_add_polygon_lasso_mode",
    ),
    "add_path": ToolSpec(
        "add_path",
        "path",
        "Add paths",
        action="napari:activate_add_path_mode",
    ),
    "add_polyline": ToolSpec(
        "add_polyline",
        "polyline",
        "Add polylines",
        action="napari:activate_add_polyline_mode",
    ),
}

SHAPES_ACTIONS = {
    DELETE: ToolSpec(
        DELETE,
        "delete_shape",
        "Delete selected",
        checkable=False,
        action="napari:delete_selected_shapes",
    ),
}


def shapes_actions() -> dict[str, Callable]:
    """Handlers of the Shapes action buttons."""
    return {DELETE: lambda layer: layer.remove_selected()}


def shapes_action_states(layer) -> dict[str, bool]:
    selected = len(layer.selected_data) > 0
    return {DELETE: selected}


def shapes_page(
    layout: Sequence[Sequence[str | None]],
    custom: Sequence[CustomTool] = (),
    *,
    actions: Mapping[str, Callable] | None = None,
    action_states: Callable[[object], dict[str, bool]] | None = None,
) -> ToolPage:
    """
    A vector (Shapes) page: the napari tools and actions named in
    ``layout`` (see ``layout_rows``), with ``custom`` tools. ``actions`` and
    ``action_states`` replace the default ones (delete the selected shapes).
    """
    specs = {**SHAPES_TOOLS, **SHAPES_ACTIONS, UNDO: UNDO_ACTION}
    return ToolPage(
        rows=layout_rows(layout, specs, custom),
        custom_tools=tuple(custom),
        actions=shapes_actions() if actions is None else dict(actions),
        action_states=(
            shapes_action_states if action_states is None else action_states
        ),
        options=(Opacity(),),
    )
