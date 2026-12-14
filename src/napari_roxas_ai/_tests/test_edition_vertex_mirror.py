from contextlib import contextmanager

import numpy as np
import pytest

from napari_roxas_ai._edition._tools import SelectionOutline, VertexMirror
from napari_roxas_ai._edition._tools.custom_tools._vertex_mirror import (
    UNSELECTED_FACE,
)
from napari_roxas_ai._edition._tools.custom_tools.vertex_lasso import topmost

PATHS = [
    np.array([[10, 0], [12, 20], [10, 40]], dtype=float),
    np.array([[30, 0], [30, 40]], dtype=float),
]


@pytest.fixture
def setup(make_napari_viewer):
    viewer = make_napari_viewer()
    shapes = viewer.add_shapes(
        [p.copy() for p in PATHS],
        shape_type="path",
        name="rings",
        features={"year": [2001, 2002]},
    )
    writes = []

    @contextmanager
    def undoable():
        yield
        writes.append([np.asarray(d).copy() for d in shapes.data])

    normalized = []

    def normalize(vertices):
        normalized.append(len(vertices))
        return vertices[::-1]

    mirror = VertexMirror(
        viewer, shapes, undoable=undoable, normalize=normalize
    )
    assert not mirror.layer.visible  # hidden until shown (by its tool)
    mirror.visible = True
    yield viewer, shapes, mirror, writes, normalized
    if mirror.layer in viewer.layers:
        mirror.remove()


def test_points_mirror_the_vertices(setup):
    viewer, shapes, mirror, _, _ = setup
    points = mirror.layer

    assert points.name == "[rings] - vertices"
    assert viewer.layers.index(points) == viewer.layers.index(shapes) + 1
    np.testing.assert_array_equal(points.data, np.concatenate(PATHS))
    assert points.features["shape"].tolist() == [0, 0, 0, 1, 1]
    assert points.features["vertex"].tolist() == [0, 1, 2, 0, 1]
    assert str(points.symbol[0]) == "disc"


def test_mirror_is_hidden_until_shown_and_never_active(setup, qtbot):
    viewer, shapes, mirror, _, _ = setup
    points = mirror.layer
    viewer.layers.selection.active = shapes
    mirror.visible = False

    assert not points.visible
    points.visible = True  # e.g. the user's eye button
    assert not points.visible

    mirror.visible = True
    assert points.visible
    points.visible = False
    assert points.visible

    # Selected in the layer list: the shapes instead (once settled)
    viewer.layers.selection.active = points
    qtbot.wait(10)
    assert viewer.layers.selection.active is shapes


def test_selected_vertices_are_filled_with_the_highlight_color(setup):
    _, _, mirror, _, _ = setup
    points = mirror.layer
    highlight = mirror._highlight_color()

    mirror.selected = {1, 4, 99}  # out of range: dropped

    assert mirror.selected == {1, 4}
    np.testing.assert_allclose(points.face_color[[1, 4]], [highlight] * 2)
    np.testing.assert_allclose(
        points.face_color[[0, 2, 3]], [UNSELECTED_FACE] * 3
    )


def test_point_under_a_position(setup):
    _, _, mirror, _, _ = setup
    half = mirror._size() / 2

    assert mirror.at([12, 20]) == 1
    assert mirror.at([12 + 0.6 * half, 20 - 0.6 * half]) == 1
    assert mirror.at([12 + 0.8 * half, 20 - 0.8 * half]) is None  # disc
    assert mirror.at([12 + 1.1 * half, 20]) is None
    assert mirror.at([12, 20], indices={0, 4}) is None


def test_moved_points_move_their_vertices_live_in_one_undo_step(setup):
    _, shapes, mirror, writes, normalized = setup

    with mirror.editing():
        mirror.move({1, 4}, (2.0, 3.0))
        np.testing.assert_array_equal(shapes.data[0][1], [14, 23])
        # From where the edit started (e.g. a drag since its press)
        mirror.move({1, 4}, (3.0, 4.0))
        np.testing.assert_array_equal(shapes.data[0][1], [15, 24])
        np.testing.assert_array_equal(shapes.data[1][1], [33, 44])
        assert writes == []  # the edit is in progress

    np.testing.assert_array_equal(shapes.data[0][[0, 2]], PATHS[0][[0, 2]])
    assert len(writes) == 1
    assert normalized == []  # only shapes that lost vertices
    assert shapes.features["year"].tolist() == [2001, 2002]


def test_unchanged_points_write_nothing(setup):
    _, _, mirror, writes, _ = setup

    with mirror.editing():
        mirror.move({0}, (0.0, 0.0))

    assert writes == []


def test_deleted_points_delete_their_vertices(setup):
    _, shapes, mirror, writes, normalized = setup
    mirror.selected = {1}

    mirror.delete({1})

    np.testing.assert_array_equal(shapes.data[0], PATHS[0][[2, 0]])  # normalized
    assert normalized == [2]
    assert len(writes) == 1
    # The points follow the new vertices, the selection is cleared
    assert len(mirror.layer.data) == 4
    assert mirror.layer.features["shape"].tolist() == [0, 0, 1, 1]
    assert mirror.selected == set()


def test_shapes_deleted_from_are_remembered_by_their_new_index(setup):
    _, shapes, mirror, _, _ = setup
    shapes.data = [(p.copy(), "path") for p in (PATHS[1], *PATHS)]
    assert mirror.edited_shapes == set()

    # The first path dropped (1 vertex left), a vertex of the second taken
    mirror.delete({0, 3})

    assert len(shapes.data) == 2
    assert mirror.edited_shapes == {0}
    # Forgotten once the shapes change elsewhere
    shapes.data = [(PATHS[0].copy(), "path")]
    assert mirror.edited_shapes == set()


def test_paths_below_two_vertices_are_deleted_with_their_features(setup):
    _, shapes, mirror, writes, _ = setup

    mirror.delete({3})

    assert len(shapes.data) == 1
    np.testing.assert_array_equal(shapes.data[0], PATHS[0])
    assert shapes.features["year"].tolist() == [2001]
    assert len(writes) == 1
    np.testing.assert_array_equal(mirror.layer.data, PATHS[0])


def test_changed_shapes_rebuild_the_points(setup):
    _, shapes, mirror, writes, _ = setup
    mirror.selected = {0}

    # e.g. the editor's undo
    shapes.data = [(PATHS[1].copy(), "path")]

    np.testing.assert_array_equal(mirror.layer.data, PATHS[1])
    assert mirror.layer.features["shape"].tolist() == [0, 0]
    assert mirror.selected == set()
    assert writes == []  # not written back


def test_hidden_mirror_is_rebuilt_once_shown(setup):
    _, shapes, mirror, _, _ = setup
    points = mirror.layer
    mirror.visible = False

    # Fewer vertices while hidden (e.g. napari's vertex remove): napari
    # doesn't slice hidden layers, the points are rebuilt once shown
    shapes.data = [(PATHS[1].copy(), "path")]
    mirror.selected = set()  # restyled (no out of date view of the points)
    assert len(points.data) == 5

    mirror.visible = True
    np.testing.assert_array_equal(points.data, PATHS[1])
    mirror.selected = {1}
    assert mirror.selected == {1}


def test_mirror_and_outline_keep_their_order_above_the_shapes(setup):
    viewer, shapes, mirror, _, _ = setup
    outline = SelectionOutline.add(viewer, shapes)
    try:
        layers = viewer.layers
        i = layers.index(shapes)
        assert layers.index(mirror.layer) == i + 1
        assert layers.index(outline.layer) == i + 2
        assert mirror.layer.name != outline.layer.name
    finally:
        outline.remove()


def test_removed_mirror_stops_syncing(setup):
    viewer, shapes, mirror, _, _ = setup
    points = mirror.layer

    mirror.remove()

    assert points not in viewer.layers
    shapes.data = [(PATHS[1].copy(), "path")]
    assert len(points.data) == 5


def test_topmost_keeps_the_vertex_of_the_highest_shape():
    points = np.array([[0, 0], [0, 0], [5, 5], [0, 0.0001]], dtype=float)
    shapes = np.array([0, 2, 1, 1])

    # (0, 0) is shared by shapes 0, 1 (within tolerance) and 2: shape 2 wins
    assert topmost({0, 1, 2, 3}, points, shapes) == {1, 2}
    # Among the hit points only: shape 2 was not hit, shape 1 wins
    assert topmost({0, 3}, points, shapes) == {3}
