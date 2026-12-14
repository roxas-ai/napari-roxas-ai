import pytest
from unittest.mock import MagicMock
from types import SimpleNamespace

import numpy as np
import pandas as pd
from napari.layers import Shapes, Labels

from napari_roxas_ai._edition import CellsLayerEditorWidget, RingsLayerEditorWidget
from napari.components._viewer_mouse_bindings import dims_scroll

from napari_roxas_ai._edition import _cells_layer_editor
from napari_roxas_ai._edition._cells_layer_editor import (
    BRUSH_SHORTCUT_MODIFIER,
    MAX_BRUSH_SIZE,
    UNDO_HISTORY_LIMIT,
)
from napari_roxas_ai._job_runner import JobHandle
from napari_roxas_ai._jobs import Job
from napari_roxas_ai._edition._tools import (
    DELETE,
    LASSO,
    LINE_SELECT,
    VECTOR,
    LassoSelectTool,
)
from napari_roxas_ai._workspace import Kind, Sample, SamplePaths, Workspace


def test_cells_layer_editor_lasso_selection_and_deletion(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()

    # Create dummy cells label data: 2 separated boxes (cells)
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1   # Cell 1 (top-left)
    data[30:40, 30:40] = 1 # Cell 2 (bottom-right)
    cells_layer = Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")

    widget = CellsLayerEditorWidget(viewer)
    widget.show()
    widget._edition_mode_choice.value = "Vector"
    widget._edit_cells_geometries()
    qtbot.wait_until(
        lambda: "Cells Modification" in viewer.layers and isinstance(viewer.layers["Cells Modification"], Shapes),
        timeout=5000,
    )
    edit_layer = viewer.layers["Cells Modification"]
    assert len(edit_layer.data) == 2

    # The lasso and line select are tools of the vector toolbar
    toolbar = widget._edit_tools._tools[VECTOR].toolbar
    assert LASSO in toolbar._buttons
    assert LINE_SELECT in toolbar._buttons

    # Cell 1 selected (as a lasso around it does), Delete removes it
    lasso = np.array([[0, 0], [0, 20], [20, 20], [20, 0]], dtype=np.float32)
    edit_layer.selected_data = LassoSelectTool.hits(edit_layer.data, lasso)
    assert len(edit_layer.selected_data) == 1
    toolbar._buttons[DELETE].click()
    assert len(edit_layer.data) == 1

    # Apply changes
    widget._apply_cells_geometries()
    assert "Cells Modification" not in viewer.layers
    assert np.any(cells_layer.data[30:40, 30:40] > 0)
    assert np.all(cells_layer.data[5:15, 5:15] == 0)


def test_layer_visibility_management_on_edit_and_cancel(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")

    rings_data = np.zeros((50, 50), dtype=np.uint8)
    rings_layer = Workspace.of(viewer).add_labels(Kind.RINGS, rings_data, name="sample.rings", visible=True)
    rings_years_layer = Workspace.of(viewer).add_points(Kind.RINGS_YEARS, [[10, 10]], name="Rings Years", visible=True)
    other_layer = viewer.add_labels(data.copy(), name="sample.other", visible=True)

    widget = CellsLayerEditorWidget(viewer)
    widget.show()

    assert rings_layer.visible
    assert rings_years_layer.visible
    assert other_layer.visible

    # Enter edit mode
    widget._edit_cells_geometries()

    # .rings and Rings Years should be hidden; other layers remain untouched
    assert not rings_layer.visible
    assert not rings_years_layer.visible
    assert other_layer.visible

    # Cancel editing
    widget._cancel_cells_geometries()

    # Visibility states should be restored
    assert rings_layer.visible
    assert rings_years_layer.visible
    assert other_layer.visible


def test_layer_visibility_management_on_apply_and_initially_hidden(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")

    rings_data = np.zeros((50, 50), dtype=np.uint8)
    rings_layer = Workspace.of(viewer).add_labels(Kind.RINGS, rings_data, name="sample.rings", visible=True)
    # rings years layer is initially hidden
    rings_years_layer = Workspace.of(viewer).add_points(Kind.RINGS_YEARS, [[10, 10]], name="Rings Years", visible=False)

    widget = CellsLayerEditorWidget(viewer)
    widget.show()

    # Enter edit mode
    widget._edit_cells_geometries()
    qtbot.wait_until(
        lambda: "Cells Modification" in viewer.layers,
        timeout=5000,
    )
    assert not rings_layer.visible
    assert not rings_years_layer.visible

    # Apply editing
    widget._apply_cells_geometries()

    # .rings restored to True, rings years restored to its original False
    assert rings_layer.visible
    assert not rings_years_layer.visible


def test_save_all_layers_button_lifecycle_and_callback(make_napari_viewer, qtbot, monkeypatch):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")

    widget = CellsLayerEditorWidget(viewer)
    widget.show()

    # 1. Start view checks
    assert hasattr(widget, "_save_all_layers_button")
    assert widget._save_all_layers_button.text == "Save All Layers"
    assert widget._save_all_layers_button.visible
    assert tuple(widget._edition_mode_choice.choices) == ("Vector", "Raster")
    assert widget._edition_mode_choice.value == "Vector"

    # Layout order: the mode, then the edit button, then the save button
    widget_list = list(widget)
    mode_idx = widget_list.index(widget._edition_mode_row)
    edit_btn_idx = widget_list.index(widget._edit_cells_geometries_button)
    save_btn_idx = widget_list.index(widget._save_all_layers_button)
    assert mode_idx < edit_btn_idx < save_btn_idx

    # 2. Check delegate callback when clicked and disabled controls
    assert widget._save_all_layers_button.enabled
    assert widget._edit_cells_geometries_button.enabled
    assert widget._edition_mode_choice.enabled
    assert widget._edition_mode_row.enabled

    # A running save, finished by hand below
    save = JobHandle(Job("Saving", lambda: None))
    saved = []

    def fake_start_saving(layers, only_unsaved):
        saved.append(only_unsaved)
        return save

    monkeypatch.setattr(_cells_layer_editor, "start_saving", fake_start_saving)
    widget._save_all_layers_button._button.native.click()
    assert saved == [True]  # only the unsaved layers
    assert not widget._save_all_layers_button.enabled
    assert not widget._edit_cells_geometries_button.enabled
    assert not widget._edition_mode_choice.enabled
    assert not widget._edition_mode_row.enabled

    # Save done: the controls are enabled again
    save._on_succeeded(1)
    save._on_finished()
    assert widget._save_all_layers_button.enabled
    assert widget._edit_cells_geometries_button.enabled
    assert widget._edition_mode_choice.enabled
    assert widget._edition_mode_row.enabled

    # 3. Enter raster edit mode -> button should be hidden
    widget._edition_mode_choice.value = "Raster"
    widget._edit_cells_geometries()
    assert not widget._save_all_layers_button.visible

    # Cancel -> button visible again
    widget._cancel_cells_geometries()
    assert widget._save_all_layers_button.visible

    # 4. Enter vector edit mode -> button should be hidden
    widget._edition_mode_choice.value = "Vector"
    widget._edit_cells_geometries()
    qtbot.wait_until(
        lambda: "Cells Modification" in viewer.layers,
        timeout=5000,
    )
    assert not widget._save_all_layers_button.visible

    # Apply -> button visible again
    widget._apply_cells_geometries()
    assert widget._save_all_layers_button.visible


def _start_vector_editing(viewer, qtbot, data):
    Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")
    widget = CellsLayerEditorWidget(viewer)
    widget.show()
    widget._edition_mode_choice.value = "Vector"
    widget._edit_cells_geometries()
    qtbot.wait_until(
        lambda: "Cells Modification" in viewer.layers,
        timeout=5000,
    )
    return widget, viewer.layers["Cells Modification"]


def _start_raster_editing(viewer, data):
    cells_layer = Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")
    widget = CellsLayerEditorWidget(viewer)
    widget.show()
    widget._edition_mode_choice.value = "Raster"
    widget._edit_cells_geometries()
    return widget, cells_layer, viewer.layers["Cells Modification"]


@pytest.mark.parametrize("finish", ["apply", "cancel"])
def test_raster_editing_hides_the_cells_layer(make_napari_viewer, finish):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    widget, cells_layer, _edit_layer = _start_raster_editing(viewer, data)
    assert not cells_layer.visible

    if finish == "apply":
        widget._apply_cells_geometries()
    else:
        widget._cancel_cells_geometries()
    assert cells_layer.visible


def test_vector_editing_keeps_the_cells_layer_shown(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    widget, _edit_layer = _start_vector_editing(viewer, qtbot, data)
    assert viewer.layers["sample.cells"].visible
    widget._cancel_cells_geometries()


def test_undo_button_lifecycle_and_vector_undo(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    data[30:40, 30:40] = 1

    widget = CellsLayerEditorWidget(viewer)
    assert not widget._edit_tools.visible

    widget, edit_layer = _start_vector_editing(viewer, qtbot, data)
    assert widget._edit_tools.visible
    assert not widget._edit_tools._undo_enabled  # nothing to undo yet
    original_shapes = [np.array(d, copy=True) for d in edit_layer.data]

    # Deleting the lassoed cell is a single undo step
    lasso = np.array([[0, 0], [0, 20], [20, 20], [20, 0]], dtype=np.float32)
    edit_layer.selected_data = LassoSelectTool.hits(edit_layer.data, lasso)
    edit_layer.remove_selected()
    assert len(edit_layer.data) == 1

    # A newly drawn polygon is another undo step
    edit_layer.add_polygons([np.array([[20, 20], [20, 25], [25, 25], [25, 20]])])
    assert len(edit_layer.data) == 2
    assert len(widget._undo_stack) == 2
    assert widget._edit_tools._undo_enabled

    # Undo restores the states in reverse order
    widget._undo_last_change()
    assert len(edit_layer.data) == 1
    widget._undo_last_change()
    assert len(edit_layer.data) == 2
    assert all(np.array_equal(a, b) for a, b in zip(edit_layer.data, original_shapes))
    assert not widget._edit_tools._undo_enabled

    # The undo button is hidden and the history cleared after the edit session
    widget._cancel_cells_geometries()
    assert not widget._edit_tools.visible
    assert not widget._undo_stack
    assert widget._undo_current is None


def test_raster_undo_uses_labels_paint_history(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    widget, cells_layer, edit_layer = _start_raster_editing(viewer, data)

    assert widget._edit_tools.visible
    assert not widget._edit_tools._undo_enabled

    edit_layer.brush_size = 3
    edit_layer.paint((30, 30), 1)
    assert edit_layer.data[30, 30] == 1
    assert widget._edit_tools._undo_enabled

    widget._undo_last_change()
    assert edit_layer.data[30, 30] == 0
    assert not widget._edit_tools._undo_enabled

    widget._apply_cells_geometries()
    assert not widget._edit_tools.visible
    assert cells_layer.data[30, 30] == 0


def test_overlapping_polygons_are_combined_on_apply(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((100, 100), dtype=np.uint8)
    data[0:5, 0:5] = 1
    widget, edit_layer = _start_vector_editing(viewer, qtbot, data)
    cells_layer = viewer.layers["sample.cells"]

    # Two overlapping polygons, overlapping in [30, 40] x [30, 40]
    edit_layer.data = [
        np.array([[10, 10], [10, 40], [40, 40], [40, 10]], dtype=np.float32),
        np.array([[30, 30], [30, 60], [60, 60], [60, 30]], dtype=np.float32),
    ]

    widget._apply_cells_geometries()

    # The overlapping area is preserved (union) instead of excluded (XOR)
    assert np.all(cells_layer.data[31:40, 31:40] == 1)
    assert np.all(cells_layer.data[15:25, 15:25] == 1)
    assert np.all(cells_layer.data[45:55, 45:55] == 1)


def test_ctrl_mouse_wheel_adjusts_brush_size(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    widget, _, edit_layer = _start_raster_editing(viewer, data)

    controls = viewer.window._qt_viewer.controls.widgets[edit_layer]
    slider = controls._brush_size_slider_control.brush_size_slider
    assert slider.maximum() == MAX_BRUSH_SIZE

    def wheel(dy, modifiers=(BRUSH_SHORTCUT_MODIFIER,)):
        event = SimpleNamespace(modifiers=modifiers, delta=(0, dy), handled=False)
        widget._on_raster_mouse_wheel(edit_layer, event)
        return event

    edit_layer.mode = "paint"
    edit_layer.brush_size = 10

    # Without CTRL, the wheel does not change the brush size
    assert not wheel(1, modifiers=()).handled
    assert edit_layer.brush_size == 10

    event = wheel(1)
    assert event.handled
    assert edit_layer.brush_size > 10

    # The brush size is clamped between 1 and MAX_BRUSH_SIZE
    for _ in range(100):
        wheel(1)
    assert edit_layer.brush_size == MAX_BRUSH_SIZE
    assert slider.value() == MAX_BRUSH_SIZE
    for _ in range(100):
        wheel(-1)
    assert edit_layer.brush_size == 1

    # Small trackpad deltas accumulate
    for _ in range(10):
        wheel(0.1)
    assert edit_layer.brush_size == 2

    # Works with the eraser too, but not in other modes
    edit_layer.mode = "erase"
    wheel(1)
    assert edit_layer.brush_size == 3
    edit_layer.mode = "pan_zoom"
    assert not wheel(1).handled
    assert edit_layer.brush_size == 3


def test_vector_undo_history_keeps_only_last_edits(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((200, 200), dtype=np.uint8)
    data[5:15, 5:15] = 1
    widget, edit_layer = _start_vector_editing(viewer, qtbot, data)

    for i in range(UNDO_HISTORY_LIMIT + 5):
        edit_layer.add_polygons([np.array([[20, i], [20, i + 2], [22, i + 2], [22, i]])])
    assert len(edit_layer.data) == UNDO_HISTORY_LIMIT + 6

    # The oldest edits are dropped from the history
    assert len(widget._undo_stack) == UNDO_HISTORY_LIMIT
    for _ in range(UNDO_HISTORY_LIMIT):
        widget._undo_last_change()
    assert len(edit_layer.data) == 6
    assert not widget._edit_tools._undo_enabled


def test_only_ctrl_triggers_raster_shortcuts(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    widget, _, edit_layer = _start_raster_editing(viewer, data)

    # The Cmd key on macOS ("Control") or the Windows key ("Meta") do not trigger the shortcut
    other_modifier = "Control" if BRUSH_SHORTCUT_MODIFIER == "Meta" else "Meta"
    edit_layer.mode = "erase"
    edit_layer.brush_size = 10
    event = SimpleNamespace(modifiers=(other_modifier,), delta=(0, 1), handled=False)
    widget._on_raster_mouse_wheel(edit_layer, event)
    assert edit_layer.brush_size == 10


def test_dims_scroll_disabled_during_raster_editing(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    assert dims_scroll in viewer.mouse_wheel_callbacks

    widget, _, _ = _start_raster_editing(viewer, data)
    assert dims_scroll not in viewer.mouse_wheel_callbacks

    widget._cancel_cells_geometries()
    assert viewer.mouse_wheel_callbacks.count(dims_scroll) == 1

    widget._edit_cells_geometries()
    assert dims_scroll not in viewer.mouse_wheel_callbacks
    widget._apply_cells_geometries()
    assert viewer.mouse_wheel_callbacks.count(dims_scroll) == 1


def test_mutual_editing_exclusion_cells_and_rings(make_napari_viewer, tmp_path):
    viewer = make_napari_viewer()
    # Editing the rings needs an open sample
    Workspace.of(viewer).sample = Sample(SamplePaths(str(tmp_path / "sample")))

    # Add sample.cells layer
    cells_data = np.zeros((50, 50), dtype=np.uint8)
    cells_data[5:15, 5:15] = 1
    Workspace.of(viewer).add_labels(Kind.CELLS, cells_data, name="sample.cells")

    # Add sample.rings layer
    rings_data = np.zeros((50, 50), dtype=np.uint8)
    rings_data[20:30, :] = 1
    rings_features = pd.DataFrame({
        "RBXY": [[[20.0, 0.0], [20.0, 49.0]]],
        "YEAR": [2020],
        "enabled": [True],
    })
    Workspace.of(viewer).add_labels(Kind.RINGS, rings_data, name="sample.rings", features=rings_features)

    cells_widget = CellsLayerEditorWidget(viewer)
    rings_widget = RingsLayerEditorWidget(viewer)

    # Initially both edit buttons should be enabled
    assert cells_widget._edit_cells_geometries_button.enabled
    assert not cells_widget._edit_cells_geometries_button.tooltip
    assert rings_widget._edit_rings_geometries_button.enabled
    assert not rings_widget._edit_rings_geometries_button.tooltip

    # 1. Start ring editing
    rings_widget._edit_rings_geometries()
    assert "Rings Modification" in viewer.layers
    assert not cells_widget._edit_cells_geometries_button.enabled
    assert "Please apply or cancel active ring edits" in cells_widget._edit_cells_geometries_button.tooltip

    # Attempt to start cell editing while ring editing is active -> must be blocked
    cells_widget._edit_cells_geometries()
    assert "Cells Modification" not in viewer.layers

    # Cancel ring editing -> cells edit button should be re-enabled
    rings_widget._cancel_rings_geometries()
    assert "Rings Modification" not in viewer.layers
    assert cells_widget._edit_cells_geometries_button.enabled
    assert not cells_widget._edit_cells_geometries_button.tooltip

    # 2. Start cell editing (raster mode for instant synchronous creation)
    cells_widget._edition_mode_choice.value = "Raster"
    cells_widget._edit_cells_geometries()
    assert "Cells Modification" in viewer.layers
    assert not rings_widget._edit_rings_geometries_button.enabled
    assert "Please apply or cancel active cell edits" in rings_widget._edit_rings_geometries_button.tooltip

    # Attempt to start ring editing while cell editing is active -> must be blocked
    rings_widget._edit_rings_geometries()
    assert "Rings Modification" not in viewer.layers

    # Cancel cell editing -> rings edit button should be re-enabled
    cells_widget._cancel_cells_geometries()
    assert "Cells Modification" not in viewer.layers
    assert rings_widget._edit_rings_geometries_button.enabled
    assert not rings_widget._edit_rings_geometries_button.tooltip


def test_failed_vectorization_reports_and_leaves_the_editor_usable(
    make_napari_viewer, sync_runner, monkeypatch
):
    from napari_roxas_ai._job_runner import _runner

    viewer = make_napari_viewer()
    Workspace.of(viewer).add_labels(Kind.CELLS, np.zeros((20, 20), dtype=np.uint8), name="sample.cells")
    rings = Workspace.of(viewer).add_labels(Kind.RINGS, np.zeros((20, 20), dtype=np.uint8), name="sample.rings"
    )
    widget = CellsLayerEditorWidget(viewer)

    def broken_vectorize_cells(layer_data, tolerance):
        raise ValueError("no contours")
        yield

    monkeypatch.setattr(
        _cells_layer_editor, "vectorize_cells", broken_vectorize_cells
    )
    errors = []
    monkeypatch.setattr(_runner, "show_error", errors.append)

    widget._edition_mode_choice.value = "Vector"
    widget._edit_cells_geometries_button.press()

    assert errors == ["Vectorization failed: no contours"]
    assert "Cells Modification" not in viewer.layers
    # The rings hidden for editing are shown again
    assert rings.visible
    assert widget._edit_cells_geometries_button.enabled
    assert widget._edition_mode_choice.enabled


def test_fill_cells_holes_fills_only_internal_holes():
    from napari_roxas_ai._edition._cells_layer_editor import fill_cells_holes

    data = np.zeros((30, 30), dtype=np.uint8)
    data[5:15, 5:15] = 1
    data[8:12, 8:12] = 0  # internal hole (donut)
    data[20:28, 20:28] = 1  # cell without hole
    data[0:5, 25:30] = 1
    data[0:2, 27:29] = 0  # notch open to the border: not a hole

    result = fill_cells_holes(data)

    assert result.dtype == data.dtype
    assert np.all(result[5:15, 5:15] == 1)
    assert np.all(result[20:28, 20:28] == 1)
    assert np.all(result[0:2, 27:29] == 0)
    # Background outside the cells stays empty
    assert result.sum() == data.sum() + 16


def test_apply_raster_edits_fills_cell_holes(make_napari_viewer):
    viewer = make_napari_viewer()
    data = np.zeros((40, 40), dtype=np.uint8)
    data[5:20, 5:20] = 1
    cells_layer = Workspace.of(viewer).add_labels(Kind.CELLS, data, name="sample.cells")

    widget = CellsLayerEditorWidget(viewer)
    widget._edition_mode_choice.value = "Raster"
    widget._edit_cells_geometries()

    # Erase the cell interior to create a donut-shaped cell
    edit_layer = viewer.layers["Cells Modification"]
    edited = edit_layer.data.copy()
    edited[9:16, 9:16] = 0
    edit_layer.data = edited

    widget._apply_cells_geometries()

    assert "Cells Modification" not in viewer.layers
    assert np.all(cells_layer.data[5:20, 5:20] == 1)
    assert cells_layer.data.sum() == 15 * 15


@pytest.mark.parametrize("removed", ["sample.cells", "Cells Modification"])
def test_removing_session_layer_cancels_edit_session(make_napari_viewer, qtbot, removed):
    viewer = make_napari_viewer()
    Workspace.of(viewer).add_labels(Kind.CELLS, np.zeros((20, 20), dtype=np.uint8), name="sample.cells")
    widget = CellsLayerEditorWidget(viewer)
    widget.show()
    widget._edition_mode_choice.value = "Raster"
    widget._edit_cells_geometries()
    assert widget._apply_cells_geometries_button.visible

    viewer.layers.remove(removed)
    qtbot.wait(50)

    assert "Cells Modification" not in viewer.layers
    assert widget._edit_cells_geometries_button.visible
    assert not widget._apply_cells_geometries_button.visible
    assert not widget._cancel_cells_geometries_button.visible
    assert not widget._edit_tools.visible


def test_removing_all_layers_during_edit_session(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    Workspace.of(viewer).add_labels(Kind.CELLS, np.zeros((20, 20), dtype=np.uint8), name="sample.cells")
    widget = CellsLayerEditorWidget(viewer)
    widget.show()
    widget._edition_mode_choice.value = "Raster"
    widget._edit_cells_geometries()

    viewer.layers.selection = set(viewer.layers)
    viewer.layers.remove_selected()
    qtbot.wait(50)

    assert len(viewer.layers) == 0
    assert widget._edit_cells_geometries_button.visible
    assert not widget._apply_cells_geometries_button.visible


def test_removing_the_session_layer_removes_its_overlay(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    data = np.zeros((50, 50), dtype=np.uint8)
    data[5:15, 5:15] = 1
    widget, edit_layer = _start_vector_editing(viewer, qtbot, data)
    overlay = viewer.layers["[Cells Modification] - overlay"]

    viewer.layers.selection = {edit_layer}
    viewer.layers.remove_selected()

    qtbot.wait_until(lambda: overlay not in viewer.layers, timeout=2000)
    assert not widget._edit_tools.visible
