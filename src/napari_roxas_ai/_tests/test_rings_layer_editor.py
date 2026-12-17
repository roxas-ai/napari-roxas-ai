import numpy as np
import pandas as pd
import pytest
from napari.layers import Shapes

from napari_roxas_ai._workspace import RINGS, Rings, SCAN
from napari_roxas_ai._jobs import run_to_end
from napari_roxas_ai._tests._sample_state import as_saved, show
from napari_roxas_ai._edition import _rings_layer_editor
from napari_roxas_ai._edition._rings_layer_editor import (
    UNDO_HISTORY_LIMIT,
    RingsLayerEditorWidget,
)
from napari_roxas_ai._utils._rings_geometry import rearrange_coordinates
from napari_roxas_ai._edition._tools import (
    DELETE,
    UNDO,
    VECTOR,
    VERTEX_LASSO,
    SHAPES_TOOLS,
)


def _add_rings_layer(viewer):
    """Add a rings layer with three horizontal ring boundaries, of the open
    sample (opened with the outmost year 2002 if none is), as if loaded: the
    sample is saved."""
    from napari_roxas_ai._workspace import (
        Key,
        Kind,
        Sample,
        SampleMetadata,
        SamplePaths,
        Workspace,
    )

    workspace = Workspace.of(viewer)
    if workspace.sample is None:
        workspace.show(
            Sample(
                SamplePaths("sample"),
                SampleMetadata({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2002}),
            )
        )
    shape = (60, 50)
    features = pd.DataFrame(
        {
            "RBXY": [
                [[10.0, 0.0], [10.0, 25.0], [10.0, 50.0]],
                [[30.0, 0.0], [30.0, 25.0], [30.0, 50.0]],
                [[50.0, 0.0], [50.0, 25.0], [50.0, 50.0]],
            ],
            "YEAR": [2000, 2001, 2002],
            "enabled": [False, True, True],
        }
    )
    layer = show(viewer, RINGS, Rings.of(features, shape))
    # As loaded: saved
    as_saved(workspace.sample)
    return layer


def _toolbar(widget):
    return widget._edit_tools.tools(VECTOR).toolbar


def _undo_enabled(widget):
    """Whether the toolbar's Undo button is enabled."""
    return _toolbar(widget)._buttons[UNDO].isEnabled()


class FakeMouseEvent:
    def __init__(self, position, modifiers=()):
        self.type = "mouse_press"
        self.button = 1
        self.position = position
        self.modifiers = list(modifiers)


def _mouse_drag(layer, positions, modifiers=()):
    """A left-button drag through ``positions`` (world coordinates), with
    the first drag callback of ``layer`` (the active tool's)."""
    event = FakeMouseEvent(positions[0], modifiers)
    drag = layer.mouse_drag_callbacks[0](layer, event)
    next(drag)
    for position in positions[1:]:
        event.type = "mouse_move"
        event.position = position
        next(drag)
    event.type = "mouse_release"
    with pytest.raises(StopIteration):
        next(drag)


def _keymap(layer):
    return {str(key): func for key, func in layer.keymap.items()}


def _lasso_vertices(widget, polygon, modifiers=()):
    """Pick the vertex lasso and lasso the vertices inside ``polygon``."""
    _toolbar(widget)._buttons[VERTEX_LASSO].click()
    edit_layer = widget._viewer.layers["Rings Modification"]
    _mouse_drag(edit_layer, [list(map(float, p)) for p in polygon], modifiers)
    return widget._vertex_lasso.mirror


def _lasso_delete(widget, polygon):
    """Lasso the vertices inside ``polygon``, then the toolbar's Delete."""
    _lasso_vertices(widget, polygon)
    widget._edit_tools.tools(VECTOR).update_actions()
    _toolbar(widget)._buttons[DELETE].click()


def test_ui_visibility_idle_and_editing(make_napari_viewer):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()

    # Idle mode
    assert widget._edit_rings_geometries_button.visible
    assert widget._last_year_row.visible
    assert widget._visual_crossdating_button.visible
    assert not widget._apply_rings_geometries_button.visible
    assert not widget._edit_tools.visible

    # Editing mode
    widget._edit_rings_geometries()
    assert not widget._edit_rings_geometries_button.visible
    assert not widget._visual_crossdating_button.visible
    assert widget._cancel_rings_geometries_button.visible
    assert widget._apply_rings_geometries_button.visible
    # Apply and Cancel side by side, above the tools
    assert widget._session_buttons.visible
    assert widget._edit_tools.visible
    assert not _undo_enabled(widget)  # nothing to undo yet

    # Back to idle mode
    widget._cancel_rings_geometries()
    assert widget._visual_crossdating_button.visible
    assert not widget._edit_tools.visible


def test_undo_lasso_deletion(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    assert isinstance(edit_layer, Shapes)
    original_data = [d.copy() for d in edit_layer.data]

    # Delete all vertices of the middle boundary with a lasso
    _lasso_delete(widget, np.array([[25, -5], [25, 55], [35, 55], [35, -5]], dtype=float))

    assert len(edit_layer.data) == 2
    assert len(widget._undo_stack) == 1
    assert _undo_enabled(widget)

    widget._undo_last_change()

    assert len(edit_layer.data) == 3
    for restored, original in zip(edit_layer.data, original_data):
        np.testing.assert_array_equal(restored, original)
    assert edit_layer.features["YEAR"].tolist() == [2000, 2001, 2002]
    assert not _undo_enabled(widget)


def test_lasso_deletion_overlapping_boundaries(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    # Set non-collinear vertices on boundary 1
    edit_layer.data = [
        edit_layer.data[0],
        np.array([[30.0, 0.0], [35.0, 25.0], [30.0, 50.0]]),
        edit_layer.data[2],
    ]
    # Duplicate boundary 1 (middle boundary) and add it as boundary 3 (topmost)
    pasted_boundary = edit_layer.data[1].copy()
    edit_layer.add([pasted_boundary], shape_type="path")
    assert len(edit_layer.data) == 4

    # Lasso over middle vertex (35, 25)
    _lasso_delete(widget, np.array([[32, 20], [32, 30], [38, 30], [38, 20]], dtype=float))

    # The bottom boundary (index 1) should retain all 3 vertices
    np.testing.assert_array_equal(
        edit_layer.data[1],
        np.array([[30.0, 0.0], [35.0, 25.0], [30.0, 50.0]]),
    )
    # The topmost boundary (index 3) should have lost vertex (35, 25), leaving 2 vertices
    np.testing.assert_array_equal(
        edit_layer.data[3],
        np.array([[30.0, 0.0], [30.0, 50.0]]),
    )


def test_lasso_deletion_multiple_non_overlapping_boundaries(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    edit_layer.data = [
        np.array([[10.0, 0.0], [15.0, 25.0], [10.0, 50.0]]),
        np.array([[30.0, 0.0], [35.0, 25.0], [30.0, 50.0]]),
        np.array([[50.0, 0.0], [55.0, 25.0], [50.0, 50.0]]),
    ]

    # Lasso over middle vertices at x=25 for both boundary 0 (15, 25) and boundary 1 (35, 25)
    _lasso_delete(widget, np.array([[12, 20], [12, 30], [38, 30], [38, 20]], dtype=float))

    # Both boundary 0 and boundary 1 should have their middle vertex deleted
    np.testing.assert_array_equal(
        edit_layer.data[0],
        np.array([[10.0, 0.0], [10.0, 50.0]]),
    )
    np.testing.assert_array_equal(
        edit_layer.data[1],
        np.array([[30.0, 0.0], [30.0, 50.0]]),
    )
    # Boundary 2 is outside lasso and remains unchanged
    np.testing.assert_array_equal(
        edit_layer.data[2],
        np.array([[50.0, 0.0], [55.0, 25.0], [50.0, 50.0]]),
    )


def test_lasso_deletion_clears_interaction_state_and_allows_direct_editing(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    # 5-vertex polyline
    edit_layer.data = [
        np.array([[10.0, 0.0], [12.0, 10.0], [14.0, 20.0], [16.0, 30.0], [18.0, 40.0]])
    ]
    edit_layer.mode = "direct"
    # Simulate selection of vertex 4 (last vertex)
    edit_layer._selected_vertex = 4
    edit_layer._value = (0, 4)

    # Lasso over vertices 3 and 4
    _lasso_delete(widget, np.array([[15.0, 25.0], [15.0, 45.0], [20.0, 45.0], [20.0, 25.0]], dtype=float))

    # Verify vertices were reduced from 5 to 3
    assert len(edit_layer.data[0]) == 3
    # Verify interaction states were reset
    assert edit_layer._value == (None, None)
    assert edit_layer.selected_data == set()

    # Test adding a new vertex onto the edited layer in direct mode does not raise IndexError
    edit_layer.mode = "direct"
    edit_layer.selected_data = {0}
    edit_layer.add([np.array([[30.0, 0.0], [30.0, 50.0]])], shape_type="path")
    assert len(edit_layer.data) == 2


def test_lasso_deletion_rearranges_coordinates_left_to_right(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    # Path with reversed/right-to-left orientation (x descending: 40.0 down to 0.0)
    edit_layer.data = [
        np.array([[18.0, 40.0], [16.0, 30.0], [14.0, 20.0], [12.0, 10.0], [10.0, 0.0]])
    ]
    edit_layer.mode = "direct"

    # Lasso over the left-side vertices (x=0, x=10)
    _lasso_delete(widget, np.array([[8.0, -5.0], [8.0, 15.0], [15.0, 15.0], [15.0, -5.0]], dtype=float))

    # Remaining vertices should be rearranged from left to right (x ascending)
    remaining_shape = edit_layer.data[0]
    assert len(remaining_shape) == 3
    assert remaining_shape[0][1] < remaining_shape[-1][1]
    assert remaining_shape[0][1] == 20.0
    assert remaining_shape[-1][1] == 40.0


def test_vertex_removal_and_middle_insertion_maintains_local_proximity(
    make_napari_viewer, qtbot
):
    import napari.layers.shapes._shapes_mouse_bindings as smb

    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    # Initialize a 5-vertex boundary from left (x=0) to right (x=40)
    edit_layer.data = [
        np.array([[10.0, 0.0], [12.0, 10.0], [14.0, 20.0], [16.0, 30.0], [18.0, 40.0]])
    ]
    edit_layer.selected_data = {0}
    edit_layer._scale_factor = 1.0

    class DummyEvent:
        def __init__(self, pos):
            self.position = pos
            self.pos = pos

    # 1. Delete terminal vertex at right tail (x=40.0) using vertex_remove
    edit_layer.mode = "vertex_remove"
    smb.vertex_remove(edit_layer, DummyEvent((18.0, 40.0)))
    assert len(edit_layer.data[0]) == 4
    assert edit_layer.data[0][-1][1] == 30.0

    # 2. Add a new vertex in the middle at (y=15.0, x=15.0) using vertex_insert mode
    edit_layer.mode = "vertex_insert"
    for cb in edit_layer.mouse_drag_callbacks:
        cb(edit_layer, DummyEvent((15.0, 15.0)))

    # Verify 5 vertices, inserted locally between x=10.0 and x=20.0 (not at tail)
    shape = edit_layer.data[0]
    assert len(shape) == 5
    assert shape[2][1] == 15.0
    assert shape[3][1] == 20.0
    assert shape[4][1] == 30.0

    # 3. Test drawing a path that loops backward in X does not raise TypeError
    edit_layer.mode = "add_path"
    edit_layer.add(
        [np.array([[50.0, 10.0], [50.0, 50.0], [50.0, 20.0], [50.0, 80.0]])],
        shape_type="path",
    )
    assert len(edit_layer.data) == 2

    # 4. Test undo restores state before insertion
    widget._undo_last_change()
    widget._undo_last_change()
    assert len(edit_layer.data[0]) == 4
    assert edit_layer.data[0][-1][1] == 30.0

    # 5. Test undo restores state before terminal deletion (5 vertices, right tail x=40.0)
    widget._undo_last_change()
    assert len(edit_layer.data[0]) == 5
    assert edit_layer.data[0][-1][1] == 40.0


def test_mode_switching_restores_direct_and_add_path_behaviors(
    make_napari_viewer, qtbot
):
    import napari.layers.shapes._shapes_mouse_bindings as smb
    from napari.layers.shapes._shapes_mouse_bindings import select as napari_select

    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    edit_layer.data = [
        np.array([[10.0, 0.0], [10.0, 50.0], [10.0, 100.0]]),
        np.array([[30.0, 0.0], [30.0, 50.0], [30.0, 100.0]]),
    ]
    edit_layer.selected_data = {0}

    class DummyEvent:
        def __init__(self, pos):
            self.position = pos
            self.pos = pos

    # 1. In vertex_insert mode, insert vertex in shape 0
    edit_layer.mode = "vertex_insert"
    assert edit_layer.mouse_drag_callbacks[0] == widget._custom_vertex_insert
    for cb in edit_layer.mouse_drag_callbacks:
        cb(edit_layer, DummyEvent((10.0, 25.0)))
    assert len(edit_layer.data[0]) == 4

    # 2. Switch to direct mode: callback should be napari's select, NOT custom_vertex_insert
    edit_layer.mode = "direct"
    assert edit_layer.mouse_drag_callbacks[0] == napari_select
    assert widget._custom_vertex_insert not in edit_layer.mouse_drag_callbacks

    # 3. Switch to add_path mode: callback should NOT be custom_vertex_insert
    edit_layer.mode = "add_path"
    assert widget._custom_vertex_insert not in edit_layer.mouse_drag_callbacks
    # Add a new path: should create a new separate shape
    edit_layer.add(
        [np.array([[50.0, 0.0], [50.0, 50.0], [50.0, 100.0]])],
        shape_type="path",
    )
    assert len(edit_layer.data) == 3
    assert len(edit_layer.data[0]) == 4  # shape 0 was not modified
    assert len(edit_layer.data[1]) == 3  # shape 1 was not modified
    assert len(edit_layer.data[2]) == 3  # new shape added

    # 4. Switch to vertex_remove mode and remove vertex from shape 1
    edit_layer.mode = "vertex_remove"
    edit_layer.selected_data = {1}
    smb.vertex_remove(edit_layer, DummyEvent((30.0, 100.0)))
    assert len(edit_layer.data[1]) == 2


def test_undo_restores_user_edits_in_reverse_order(
    make_napari_viewer
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget._edit_rings_geometries()
    edit_layer = viewer.layers["Rings Modification"]
    original_last_boundary = edit_layer.data[2].copy()

    # Two completed user edits: remove a boundary, then add one
    edit_layer.selected_data = {2}
    edit_layer.remove_selected()
    assert len(edit_layer.data) == 2
    edit_layer.add(
        [np.array([[40.0, 0.0], [40.0, 50.0]])], shape_type="path"
    )
    assert len(edit_layer.data) == 3
    assert len(widget._undo_stack) == 2

    widget._undo_last_change()
    assert len(edit_layer.data) == 2

    widget._undo_last_change()
    assert len(edit_layer.data) == 3
    np.testing.assert_array_equal(edit_layer.data[2], original_last_boundary)
    assert not widget._undo_stack

    # Undo history is cleared at the end of the edit session
    widget._apply_rings_geometries()
    assert widget._undo_current is None


def test_open_visual_crossdating_again_shows_the_same_popup(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    widget = RingsLayerEditorWidget(viewer)

    widget._visual_crossdating_button.clicked.emit()
    names = [n for n in viewer.window.dock_widgets if n.startswith("7 - Visual crossdating")]
    assert len(names) == 1
    crossdating = viewer.window.dock_widgets[names[0]]
    # Its own window once its dock is a popup
    qtbot.waitUntil(lambda: crossdating.native.window() is not viewer.window._qt_window)
    dock = crossdating.native.window()

    # Hidden, then opened again: the same popup is shown again
    dock.hide()
    widget._visual_crossdating_button.clicked.emit()
    assert dock.isVisible()
    assert [n for n in viewer.window.dock_widgets if n.startswith("7 - Visual crossdating")] == names


def test_update_layer_year_leaves_the_sample_unsaved(make_napari_viewer):
    """The new year is saved by Save, which redraws the reference plot;
    the ring boundaries are the same."""
    from napari_roxas_ai._tests._sample_state import redrawn, unsaved
    from napari_roxas_ai._workspace import METADATA, Workspace

    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    workspace = Workspace.of(viewer)
    sample = workspace.sample
    widget = RingsLayerEditorWidget(viewer)

    widget._last_year_spinbox.value = 2010
    widget._update_layer_year()

    assert unsaved(sample) == {METADATA}
    # Without a scan, no annotated image
    assert redrawn(workspace) == {"reference_plot"}


def test_undo_history_keeps_only_last_edits(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    first_snapshot = widget._undo_current
    for i in range(UNDO_HISTORY_LIMIT + 5):
        widget._undo_current = dict(first_snapshot, data=[np.full((2, 2), i)])
        widget._record_undo_step()

    # The oldest edits are dropped from the history
    assert len(widget._undo_stack) == UNDO_HISTORY_LIMIT
    assert widget._undo_stack[0]["data"][0][0, 0] == 5


def test_nudge_selected_rings_fine_and_fast(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    orig_shape_0 = np.array(edit_layer.data[0], copy=True)
    orig_shape_1 = np.array(edit_layer.data[1], copy=True)

    # When no shape is selected, nudging does nothing
    edit_layer.selected_data = set()
    widget._nudge_selected_rings(1.0, 0.0)
    assert np.allclose(edit_layer.data[0], orig_shape_0)
    assert not _undo_enabled(widget)

    # Select only shape 0
    edit_layer.selected_data = {0}

    # Nudge fine (-1 px Y) -> Control-Up
    widget._nudge_selected_rings(-1.0, 0.0)
    assert np.allclose(edit_layer.data[0], orig_shape_0 + [-1.0, 0.0])
    assert np.allclose(edit_layer.data[1], orig_shape_1)
    assert _undo_enabled(widget)

    # Nudge fast (+10 px X) -> Control-Shift-Right
    widget._nudge_selected_rings(0.0, 10.0)
    assert np.allclose(edit_layer.data[0], orig_shape_0 + [-1.0, 10.0])
    assert np.allclose(edit_layer.data[1], orig_shape_1)

    # Undo fast nudge
    widget._undo_last_change()
    assert np.allclose(edit_layer.data[0], orig_shape_0 + [-1.0, 0.0])

    # Undo fine nudge
    widget._undo_last_change()
    assert np.allclose(edit_layer.data[0], orig_shape_0)
    assert not _undo_enabled(widget)


def test_nudge_multiple_selected_rings(
    make_napari_viewer, qtbot
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    edit_layer = viewer.layers["Rings Modification"]
    orig_shape_0 = np.array(edit_layer.data[0], copy=True)
    orig_shape_1 = np.array(edit_layer.data[1], copy=True)

    # Select both shapes 0 and 1
    edit_layer.selected_data = {0, 1}

    # Nudge both shapes (+1 px Y, +10 px X)
    widget._nudge_selected_rings(1.0, 10.0)
    assert np.allclose(edit_layer.data[0], orig_shape_0 + [1.0, 10.0])
    assert np.allclose(edit_layer.data[1], orig_shape_1 + [1.0, 10.0])
    assert edit_layer.selected_data == {0, 1}
    assert _undo_enabled(widget)

    # Undo restores both shapes
    widget._undo_last_change()
    assert np.allclose(edit_layer.data[0], orig_shape_0)
    assert np.allclose(edit_layer.data[1], orig_shape_1)
    assert not _undo_enabled(widget)


def test_rearrange_coordinates():
    # Test None and empty/short sequences
    assert rearrange_coordinates(None) is None
    assert rearrange_coordinates([]) == []
    assert rearrange_coordinates([[1.0, 2.0]]) == [[1.0, 2.0]]

    # Test Python list
    coords_list = [[10.0, 50.0], [20.0, 10.0]]
    result_list = rearrange_coordinates(coords_list)
    assert result_list == [[20.0, 10.0], [10.0, 50.0]]

    # Test NumPy array (must not raise ValueError: ambiguous truth value)
    coords_arr = np.array([[10.0, 50.0], [15.0, 30.0], [20.0, 10.0]])
    result_arr = rearrange_coordinates(coords_arr)
    assert np.array_equal(
        result_arr, np.array([[20.0, 10.0], [15.0, 30.0], [10.0, 50.0]])
    )

    # Test NumPy array already sorted left-to-right
    coords_arr_sorted = np.array([[10.0, 10.0], [15.0, 30.0], [20.0, 50.0]])
    result_sorted = rearrange_coordinates(coords_arr_sorted)
    assert np.array_equal(result_sorted, coords_arr_sorted)


@pytest.mark.parametrize("removed", ["sample.rings", "Rings Modification"])
def test_removing_session_layer_cancels_edit_session(
    make_napari_viewer, qtbot, removed
):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()
    assert widget._is_editing

    viewer.layers.remove(removed)
    qtbot.wait(50)

    assert not widget._is_editing
    assert "Rings Modification" not in viewer.layers
    assert widget._edit_rings_geometries_button.visible
    assert not widget._apply_rings_geometries_button.visible
    assert not widget._edit_tools.visible


def test_the_rings_are_edited_with_their_layer_removed(
    make_napari_viewer, qtbot
):
    """The layer only shows the rings: the sample still has them, and
    applying shows them again."""
    from napari_roxas_ai._workspace import Kind, Workspace

    viewer = make_napari_viewer()
    rings_layer = _add_rings_layer(viewer)
    sample = Workspace.of(viewer).sample
    image_shape = sample.content(RINGS).image_shape
    show(viewer, SCAN, np.zeros(image_shape, dtype=np.uint8))
    as_saved(sample)  # removing a layer asks nothing
    viewer.layers.remove(rings_layer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()

    widget._edit_rings_geometries()
    assert widget._is_editing
    assert len(Workspace.of(viewer).find(Kind.RINGS_EDIT).data) == 3
    widget._apply_rings_geometries()

    assert len(sample.content(RINGS).boundaries) == 3
    assert Workspace.of(viewer).find(Kind.RINGS) is not None


def test_removing_all_layers_during_edit_session(make_napari_viewer, qtbot):
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()

    viewer.layers.selection = set(viewer.layers)
    viewer.layers.remove_selected()
    qtbot.wait(50)

    assert "Rings Modification" not in viewer.layers
    assert not widget._is_editing
    assert widget._edit_rings_geometries_button.visible


def test_a_closed_editor_ignores_a_new_sample(make_napari_viewer, qtbot):
    from qtpy.QtCore import QCoreApplication, QEvent

    from napari_roxas_ai._workspace import Workspace

    viewer = make_napari_viewer()
    widget = RingsLayerEditorWidget(viewer)
    # Closed: its Qt objects are deleted, the Python widget lives on
    widget.native.deleteLater()
    QCoreApplication.sendPostedEvents(None, QEvent.Type.DeferredDelete)

    _add_rings_layer(viewer)  # a new sample: the workspace changes
    Workspace.of(viewer).close()


# -- The tools panel of the ring editor --


# 3 vertices per ring (straight rings are simplified to 2 when edited)
BENT_RINGS = [
    np.array([[10.0, 0.0], [15.0, 25.0], [10.0, 50.0]]),
    np.array([[30.0, 0.0], [35.0, 25.0], [30.0, 50.0]]),
    np.array([[50.0, 0.0], [55.0, 25.0], [50.0, 50.0]]),
]


def _editing(make_napari_viewer):
    """An edit session on BENT_RINGS (the start of its undo history)."""
    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()
    edit_layer = viewer.layers["Rings Modification"]
    edit_layer.data = [ring.copy() for ring in BENT_RINGS]
    widget._reset_undo_history(edit_layer)
    return viewer, widget, edit_layer


def test_ring_toolbar_offers_only_path_tools(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)

    offered = _toolbar(widget).tools - {VERTEX_LASSO}
    assert offered == {
        "pan_zoom",
        "select",
        "direct",
        "vertex_insert",
        "vertex_remove",
        "add_path",
        "add_polyline",
    }
    assert offered <= set(SHAPES_TOOLS)

    # Modes not offered (e.g. picked with napari's shortcuts) are switched back
    _toolbar(widget)._buttons["direct"].click()
    for mode in ("transform", "add_polygon", "add_rectangle"):
        edit_layer.mode = mode
        assert edit_layer.mode == "direct"


def test_vertex_lasso_selects_vertices_of_the_active_rings(
    make_napari_viewer, qtbot
):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    mirror = widget._vertex_lasso.mirror
    # Shown only while the vertex lasso is in use
    assert not mirror.visible

    # The rings stay the active layer (their shortcuts and controls)
    _lasso_vertices(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])
    assert mirror.visible
    # One point per ring vertex, which knows its vertex
    assert len(mirror.layer.data) == sum(len(d) for d in edit_layer.data)
    assert mirror.layer.features["shape"].tolist() == [0, 0, 0, 1, 1, 1, 2, 2, 2]
    assert viewer.layers.selection.active is edit_layer
    assert mirror.selected == {4}  # (35, 25) of the middle ring
    assert edit_layer.selected_data == set()
    assert _toolbar(widget).checked == VERTEX_LASSO
    qtbot.wait(10)  # the tool stays checked once the active layer settled
    assert _toolbar(widget).checked == VERTEX_LASSO

    # Shift adds to the selection
    _mouse_drag(
        edit_layer, [[52, 20], [52, 30], [58, 30], [58, 20]], ["Shift"]
    )
    assert mirror.selected == {4, 7}

    # Another tool: the vertices hidden, their selection cleared
    _toolbar(widget)._buttons["direct"].click()
    assert mirror.selected == set()
    assert not mirror.visible


def test_shortcuts_work_while_the_vertex_lasso_is_in_use(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    mirror = _lasso_vertices(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])

    # napari's Shapes shortcuts (the rings are active): e.g. 4 for direct
    edit_layer.mode = "direct"
    assert _toolbar(widget).checked == "direct"
    assert not mirror.visible

    # The lasso's own key, bound on the rings
    _keymap(edit_layer)["S"](edit_layer)
    assert _toolbar(widget).checked == VERTEX_LASSO
    assert mirror.visible


@pytest.mark.parametrize("key", ["3", "Delete", "Backspace"])
def test_delete_keys_delete_the_lassoed_vertices(make_napari_viewer, key):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    mirror = _lasso_vertices(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])

    _keymap(edit_layer)[key](edit_layer)

    assert len(edit_layer.data) == 3  # the rings stay
    np.testing.assert_array_equal(edit_layer.data[1], [[30, 0], [30, 50]])
    assert mirror.selected == set()
    assert len(widget._undo_stack) == 1

    # Not bound once the lasso is put away (napari's delete of rings again)
    _toolbar(widget)._buttons["select"].click()
    assert key not in _keymap(edit_layer)



def test_delete_keys_follow_napari_preferences(make_napari_viewer):
    from napari.settings import get_settings

    shortcuts = get_settings().shortcuts
    previous = dict(shortcuts.shortcuts)
    try:
        shortcuts.shortcuts = {
            **previous,
            "napari:delete_selected_shapes": ["K"],
        }
        viewer, widget, edit_layer = _editing(make_napari_viewer)
        mirror = _lasso_vertices(
            widget, [[32, 20], [32, 30], [38, 30], [38, 20]]
        )
        keymap = _keymap(edit_layer)
        assert "3" not in keymap

        keymap["K"](edit_layer)

        np.testing.assert_array_equal(edit_layer.data[1], [[30, 0], [30, 50]])
        assert mirror.selected == set()

        _toolbar(widget)._buttons["select"].click()
        assert "K" not in _keymap(edit_layer)
    finally:
        shortcuts.shortcuts = previous

def test_dragging_lassoed_vertices_moves_the_ring_vertices(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    mirror = _lasso_vertices(widget, [[25, 20], [25, 55], [58, 55], [58, 20]])
    assert mirror.selected == {4, 5, 7, 8}

    # A drag from a selected vertex: written live, one undo step
    event = FakeMouseEvent([35.0, 25.0])
    drag = edit_layer.mouse_drag_callbacks[0](edit_layer, event)
    next(drag)
    event.type = "mouse_move"
    event.position = [37.0, 24.0]
    next(drag)
    np.testing.assert_allclose(edit_layer.data[1][1], [37, 24])
    assert len(widget._undo_stack) == 0  # the drag is in progress
    event.position = [38.0, 23.0]
    next(drag)
    event.type = "mouse_release"
    with pytest.raises(StopIteration):
        next(drag)

    np.testing.assert_allclose(edit_layer.data[1][1:], [[38, 23], [33, 48]])
    np.testing.assert_allclose(edit_layer.data[2][1:], [[58, 23], [53, 48]])
    np.testing.assert_array_equal(edit_layer.data[0], BENT_RINGS[0])
    # The selection stays, the drag is one undo step
    assert mirror.selected == {4, 5, 7, 8}
    assert edit_layer.mode == "select"
    assert len(widget._undo_stack) == 1

    widget._undo_last_change()
    np.testing.assert_array_equal(edit_layer.data[1], BENT_RINGS[1])
    np.testing.assert_array_equal(edit_layer.data[2], BENT_RINGS[2])
    # The mirror follows the restored rings
    np.testing.assert_array_equal(mirror.layer.data[4], [35, 25])


def test_lasso_deleting_a_whole_ring_drops_its_row(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    _lasso_delete(widget, [[25, -5], [25, 55], [38, 55], [38, -5]])

    assert len(edit_layer.data) == 2
    assert edit_layer.features["YEAR"].tolist() == [2000, 2002]
    # The mirror is rebuilt for the remaining rings
    mirror = widget._vertex_lasso.mirror.layer
    assert mirror.features["shape"].tolist() == [0, 0, 0, 1, 1, 1]


@pytest.mark.parametrize("end", ["_apply_rings_geometries", "_cancel_rings_geometries"])
def test_session_end_removes_the_session_layers(make_napari_viewer, end):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    outline = viewer.layers["[Rings Modification] - overlay"]
    session_layers = [widget._vertex_lasso.mirror.layer, outline]
    assert all(layer in viewer.layers for layer in session_layers)
    assert widget._edit_tools.visible

    getattr(widget, end)()

    assert not any(layer in viewer.layers for layer in session_layers)
    assert widget._vertex_lasso.mirror is None
    assert not widget._edit_tools.visible


def test_vertex_removed_by_napari_after_the_lasso(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    mirror = _lasso_vertices(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])
    _toolbar(widget)._buttons["vertex_remove"].click()
    assert not mirror.visible

    # A vertex removed with napari's tool: the hidden vertices (fewer now)
    # don't break napari, and are shown up to date with the lasso again
    edit_layer.data = [BENT_RINGS[0], BENT_RINGS[1][[0, 2]], BENT_RINGS[2]]
    _toolbar(widget)._buttons[VERTEX_LASSO].click()
    assert len(mirror.layer.data) == 8
    assert mirror.layer.features["shape"].tolist() == [0, 0, 0, 1, 1, 2, 2, 2]


@pytest.mark.parametrize("remove", ["remove", "remove_selected"])
def test_removing_the_session_layer_removes_its_overlays(
    make_napari_viewer, qtbot, remove
):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    _toolbar(widget)._buttons[VERTEX_LASSO].click()
    overlays = [
        viewer.layers["[Rings Modification] - overlay"],
        viewer.layers["[Rings Modification] - vertices"],
    ]

    if remove == "remove":
        viewer.layers.remove(edit_layer)
    else:
        viewer.layers.selection = {edit_layer}
        viewer.layers.remove_selected()

    qtbot.wait_until(
        lambda: not any(layer in viewer.layers for layer in overlays),
        timeout=2000,
    )
    assert not widget._is_editing


@pytest.mark.parametrize(
    ("tool", "selected"),
    [
        ("vertex_insert", {1, 2}),
        ("vertex_remove", {1, 2}),
        ("direct", {1, 2}),
        ("select", {1, 2}),
        ("add_path", set()),  # napari clears it for its drawing modes
    ],
)
def test_lassoed_rings_stay_selected_in_the_next_tool(
    make_napari_viewer, tool, selected
):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    _lasso_vertices(widget, [[32, 20], [32, 30], [58, 30], [58, 20]])
    assert widget._vertex_lasso.mirror.selected == {4, 7}

    _toolbar(widget)._buttons[tool].click()

    assert edit_layer.mode == tool
    assert edit_layer.selected_data == selected


def test_lassoed_rings_stay_selected_after_napari_shortcuts(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    _lasso_vertices(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])

    edit_layer.mode = "vertex_remove"  # e.g. napari's 1

    assert edit_layer.selected_data == {1}


def test_rings_of_deleted_vertices_stay_selected_in_the_next_tool(
    make_napari_viewer,
):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    # The whole first ring and a vertex of the third: the first is dropped,
    # the third is the second ring now
    _lasso_delete(widget, [[5, -5], [5, 55], [18, 55], [18, -5]])
    _mouse_drag(edit_layer, [[52.0, 20.0], [52.0, 30.0], [58.0, 30.0], [58.0, 20.0]])
    _keymap(edit_layer)["Delete"](edit_layer)
    assert len(edit_layer.data) == 2
    assert widget._vertex_lasso.mirror.selected == set()

    _toolbar(widget)._buttons["vertex_insert"].click()

    assert edit_layer.selected_data == {1}


def test_deleted_rings_are_forgotten_once_changed_elsewhere(make_napari_viewer):
    viewer, widget, edit_layer = _editing(make_napari_viewer)
    _lasso_delete(widget, [[32, 20], [32, 30], [38, 30], [38, 20]])

    widget._undo_last_change()
    _toolbar(widget)._buttons["vertex_insert"].click()

    assert edit_layer.selected_data == set()


def test_update_layer_year_sets_the_year_on_the_sample(
    make_napari_viewer, monkeypatch, tmp_path
):
    from napari_roxas_ai._workspace import Key, Sample, SamplePaths, Workspace

    viewer = make_napari_viewer()
    paths = SamplePaths(str(tmp_path / "sample"))
    sample = run_to_end(Sample.read(paths))
    Workspace.of(viewer).show(sample)
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)

    widget._last_year_spinbox.value = 2010
    widget._update_layer_year()

    assert sample.metadata[Key.RINGS_OUTMOST_COMPLETE_YEAR] == 2010


def test_year_spinbox_follows_the_sample(make_napari_viewer):
    """A year set elsewhere (e.g. crossdating) shows in the editor."""
    from napari_roxas_ai._workspace import Key, Workspace

    viewer = make_napari_viewer()
    _add_rings_layer(viewer)
    widget = RingsLayerEditorWidget(viewer)
    assert widget._last_year_spinbox.value == 2002

    Workspace.of(viewer).sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 1990})

    assert widget._last_year_spinbox.value == 1990


def test_rings_drawn_from_scratch_are_made_from_the_scan(make_napari_viewer):
    from napari_roxas_ai._workspace import (
        SCAN,
        Key,
        Kind,
        Sample,
        SamplePaths,
        Workspace,
    )
    from napari_roxas_ai._workspace.files import RINGS, Rings

    viewer = make_napari_viewer()
    workspace = Workspace.of(viewer)
    workspace.show(run_to_end(Sample.read(SamplePaths("sample"))))
    show(viewer, SCAN, np.zeros((60, 50), dtype=np.uint8))
    widget = RingsLayerEditorWidget(viewer)
    widget.show()
    widget._edit_rings_geometries()
    viewer.layers["Rings Modification"].data = [BENT_RINGS[0].copy()]

    widget._apply_rings_geometries()

    sample = workspace.sample
    assert workspace.find(Kind.RINGS) is not None
    assert sample.metadata[Key.BUILT_FROM]["rings"] == {
        "scan": sample.fingerprint(SCAN)
    }
    assert sample.fingerprint(RINGS) == RINGS.fingerprint(
        Rings.of(workspace.find(Kind.RINGS).features)
    )
