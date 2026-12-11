from collections.abc import Sequence

from .._controller import UNDO, UNDO_ACTION, CustomTool
from .._page import ToolPage, layout_rows
from .._toolbar import ToolSpec
from ..options import BrushSize, Opacity

# napari's Labels modes, ToolSpec name MUST match the napari operation name,
# with the napari actions whose shortcuts they show
LABELS_TOOLS = {
    "pan_zoom": ToolSpec(
        "pan_zoom",
        "pan_arrows",
        "Pan/zoom",
        action="napari:activate_labels_pan_zoom_mode",
    ),
    "paint": ToolSpec(
        "paint", "paint", "Paint", action="napari:activate_labels_paint_mode"
    ),
    "polygon": ToolSpec(
        "polygon",
        "polygon",
        "Draw a polygon label",
        action="napari:activate_labels_polygon_mode",
    ),
    "erase": ToolSpec(
        "erase", "erase", "Erase", action="napari:activate_labels_erase_mode"
    ),
}

LABELS_LAYOUT = [["pan_zoom", None, "erase", "paint", "polygon", None, UNDO]]


def labels_page(
    layout: Sequence[Sequence[str | None]] = LABELS_LAYOUT,
    custom: Sequence[CustomTool] = (),
) -> ToolPage:
    """A raster (Labels) page: napari's Labels tools of ``layout``."""
    return ToolPage(
        rows=layout_rows(layout, {**LABELS_TOOLS, UNDO: UNDO_ACTION}, custom),
        custom_tools=tuple(custom),
        options=(BrushSize(), Opacity()),
    )
