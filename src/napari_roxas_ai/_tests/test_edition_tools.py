import numpy as np
import pytest

from napari_roxas_ai._edition._cells_layer_editor import CELLS_VECTOR_LAYOUT
from napari_roxas_ai._edition._tools import (
    PIXEL,
    UNDO,
    VECTOR,
    EditToolsPanel,
    LassoSelectTool,
    LineSelectTool,
    labels_page,
    shapes_page,
)

SQUARE = np.array([[0, 0], [0, 10], [10, 10], [10, 0]], dtype=float)


@pytest.fixture
def session(make_napari_viewer):
    """A panel with a raster (Labels) edit session."""
    viewer = make_napari_viewer()
    panel = EditToolsPanel(
        viewer,
        {
            PIXEL: labels_page(),
            VECTOR: shapes_page(
                CELLS_VECTOR_LAYOUT,
                [LassoSelectTool(viewer), LineSelectTool(viewer)],
            ),
        },
    )
    labels = viewer.add_labels(np.zeros((10, 10), dtype=int))
    panel.edit(PIXEL, labels)
    return panel, labels


def _button(panel, kind, name):
    return panel._tools[kind].toolbar._buttons[name]


def _shown_options(panel, kind):
    box = panel._options[kind]
    return [n for n, w in box._widgets.items() if not w.native.isHidden()]


def test_tool_buttons_set_the_napari_mode(session):
    panel, labels = session
    _button(panel, PIXEL, "paint").click()
    assert labels.mode == "paint"

    shapes = panel._viewer.add_shapes([SQUARE], shape_type="polygon")
    panel.edit(VECTOR, shapes)
    _button(panel, VECTOR, "add_polygon").click()
    assert shapes.mode == "add_polygon"


def test_mode_chosen_elsewhere_checks_its_button(session):
    panel, labels = session
    labels.mode = "erase"  # e.g. napari's layer controls or a shortcut
    assert _button(panel, PIXEL, "erase").isChecked()
    assert not _button(panel, PIXEL, "paint").isChecked()


def test_mode_not_offered_is_switched_back(session):
    panel, labels = session
    _button(panel, PIXEL, "paint").click()
    labels.mode = "fill"  # e.g. napari's shortcut: not in the toolbar
    assert labels.mode == "paint"
    assert _button(panel, PIXEL, "paint").isChecked()


def test_hidden_layer_disables_the_tools(session):
    panel, labels = session

    panel.set_undo(lambda: None)
    panel.set_undo_enabled(True)

    labels.visible = False  # e.g. napari's layer list
    assert _button(panel, PIXEL, "pan_zoom").isEnabled()
    assert not _button(panel, PIXEL, "paint").isEnabled()
    assert not _button(panel, PIXEL, "undo").isEnabled()

    labels.visible = True
    assert _button(panel, PIXEL, "paint").isEnabled()


def test_options_sync_both_ways(session):
    panel, labels = session
    widgets = panel._options[PIXEL]._widgets

    widgets["brush_size"].value = 23
    assert labels.brush_size == 23
    labels.brush_size = 7
    assert widgets["brush_size"].value == 7

    labels.opacity = 0.4
    assert widgets["opacity"].value == pytest.approx(0.4)
    widgets["opacity"].value = 0.8
    assert labels.opacity == pytest.approx(0.8)


def test_options_follow_the_checked_tool(session):
    panel, labels = session

    _button(panel, PIXEL, "paint").click()
    assert _shown_options(panel, PIXEL) == ["brush_size", "opacity"]
    _button(panel, PIXEL, "pan_zoom").click()
    assert _shown_options(panel, PIXEL) == ["opacity"]


def test_undo_button_runs_the_editor_undo(session):
    panel, _labels = session
    undone = []
    panel.set_undo(lambda: undone.append(True))
    undo = _button(panel, PIXEL, UNDO)

    assert not undo.isEnabled()  # nothing to undo
    panel.set_undo_enabled(True)
    assert undo.isEnabled()
    undo.click()
    assert undone == [True]


def test_tooltips_show_napari_shortcuts_from_preferences(session):
    from napari.settings import get_settings

    panel, _labels = session
    shortcuts = get_settings().shortcuts
    previous = dict(shortcuts.shortcuts)
    try:
        shortcuts.shortcuts = {
            **previous,
            "napari:activate_labels_paint_mode": ["Q"],
        }
        assert _button(panel, PIXEL, "paint").toolTip() == "Paint (Q)"
    finally:
        shortcuts.shortcuts = previous
