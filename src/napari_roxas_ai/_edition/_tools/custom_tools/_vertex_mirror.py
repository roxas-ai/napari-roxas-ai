from collections.abc import Callable, Iterable
from contextlib import ExitStack, contextmanager, nullcontext

import numpy as np
import pandas as pd
from napari.layers import Points
from napari.layers.base import ActionType
from napari.settings import get_settings

from .._companion import CompanionLayer

# Size of napari's vertex markers (Shapes direct mode), in screen pixels
VERTEX_SIZE = 10

_DONE = (ActionType.CHANGED, ActionType.ADDED, ActionType.REMOVED)

UNSELECTED_FACE = (1.0, 1.0, 1.0, 1.0)


class VertexMirror:
    """
    The vertices of a Shapes layer shown as the points of a Points layer,
    with a selection of them: napari can't select several vertices of
    shapes at once.

    The Points layer only shows them: it is a companion of the shapes layer
    (``CompanionLayer``), never the active layer, hidden until shown
    (``visible``) by the tool that uses it. The tool selects (``selected``),
    moves (``move``) and deletes (``delete``) vertices through the mirror,
    which writes them into the shapes:

    - Shapes -> points: every completed change of the shapes (an edit, the
      editor's undo, ...) rebuilds the points (and clears the selection);
      while hidden, once shown again: napari doesn't slice a hidden layer,
      changing its points would leave its view of them out of date.
    - Points -> shapes: moved points move their vertices, live; deleted
      points delete them. A shape left with fewer than ``min_vertices`` is
      deleted; a shape that lost vertices goes through ``normalize`` (e.g.
      reordering its vertices). Each edit (``editing``: a whole drag, a
      delete) runs in ``undoable``, a context manager of the editor (one
      undo step).

    Each point knows its vertex: the ``shape`` and ``vertex`` features.
    The points are discs in napari's vertex marker size and colors;
    selected ones are filled with the highlight color (napari highlights
    the active layer only).

    Added to the viewer by the tool using it for an edit session, removed
    when it ends (``remove``).
    """

    def __init__(
        self,
        viewer,
        shapes_layer,
        *,
        undoable: Callable | None = None,
        normalize: Callable[[np.ndarray], np.ndarray] | None = None,
        min_vertices: int = 2,
    ):
        self._viewer = viewer
        self._shapes = shapes_layer
        self._undoable = undoable or nullcontext
        self._normalize = normalize
        self._min_vertices = min_vertices
        self._syncing = False
        # The shapes changed while hidden: rebuilt once shown
        self._stale = True
        self._selected: set[int] = set()
        # The shapes the last delete took vertices from (until the shapes
        # change elsewhere)
        self._edited: set[int] = set()
        # The edit in progress (``editing``): the points where it started,
        # in ``undoable`` from its first write on
        self._edit: ExitStack | None = None
        self._edit_start: np.ndarray | None = None
        self._edit_written = False
        self._scale = np.asarray(shapes_layer.scale[-2:], dtype=float)
        self._highlight = get_settings().appearance.highlight

        self._layer = Points(
            ndim=2,
            scale=self._scale,
            translate=shapes_layer.translate[-2:],
            symbol="disc",
            face_color="white",  # UNSELECTED_FACE
            border_color=self._highlight_color(),
            border_width=0.1,
            border_width_is_relative=True,
            size=self._size(),
            opacity=1,
            features=pd.DataFrame({"shape": [], "vertex": []}),
        )
        self._companion = CompanionLayer(
            viewer,
            self._layer,
            shapes_layer,
            suffix="vertices",
            visible=False,
        )
        shapes_layer.events.data.connect(self._on_shapes_data)
        viewer.camera.events.zoom.connect(self._update_style)
        self._highlight.events.highlight_color.connect(self._update_style)

    @property
    def layer(self) -> Points:
        return self._layer

    @property
    def shapes_layer(self):
        return self._shapes

    @property
    def visible(self) -> bool:
        return self._companion.visible

    @visible.setter
    def visible(self, visible: bool) -> None:
        self._companion.visible = visible
        if visible and self._stale:
            self.rebuild()

    @property
    def edited_shapes(self) -> set[int]:
        """The shapes (indices) the last ``delete`` took vertices from and
        that are left; forgotten once the shapes change elsewhere."""
        return set(self._edited)

    @property
    def selected(self) -> set[int]:
        """The selected points (indices into ``layer.data``)."""
        return set(self._selected)

    @selected.setter
    def selected(self, indices: Iterable[int]) -> None:
        count = len(self._layer.data)
        self._selected = {int(i) for i in indices if 0 <= int(i) < count}
        self._style_selection()

    def at(self, position, indices: Iterable[int] | None = None) -> int | None:
        """
        The point under ``position`` (data coordinates), within its marker,
        among ``indices`` (default: all points). The nearest one; None if
        there is none.
        """
        points = np.asarray(self._layer.data, dtype=float)
        candidates = np.arange(len(points)) if indices is None else indices
        candidates = np.asarray(sorted(candidates), dtype=int)
        if not len(candidates):
            return None
        offsets = points[candidates] - np.asarray(position)[-2:]
        distance = np.linalg.norm(offsets, axis=1)  # disc markers
        nearest = int(np.argmin(distance))
        if distance[nearest] > self._size() / 2:
            return None
        return int(candidates[nearest])

    def rebuild(self) -> None:
        """Mirror the current vertices of the shapes (clears the selection);
        while hidden, once shown."""
        if not self.visible:
            self._stale = True
            return
        self._stale = False
        points, shape_index, vertex_index = [], [], []
        for s, vertices in enumerate(self._shapes.data):
            vertices = np.asarray(vertices, dtype=float)[:, -2:]
            points.append(vertices)
            shape_index += [s] * len(vertices)
            vertex_index += list(range(len(vertices)))
        data = np.concatenate(points) if points else np.empty((0, 2))
        with self._sync():
            self._layer.data = data
            self._layer.features = pd.DataFrame(
                {"shape": shape_index, "vertex": vertex_index}
            )
            self._layer.size = self._size()
        self.selected = set()

    def remove(self) -> None:
        self._end_edit()
        self._shapes.events.data.disconnect(self._on_shapes_data)
        self._viewer.camera.events.zoom.disconnect(self._update_style)
        self._highlight.events.highlight_color.disconnect(self._update_style)
        self._companion.release()

    # -- Edits --

    @contextmanager
    def editing(self):
        """One edit (e.g. a drag): its writes are one undo step, made when
        it ends. Nothing recorded if nothing changed."""
        if self._edit is not None:
            yield  # within an edit already
            return
        self._edit = ExitStack()
        self._edit_start = np.array(self._layer.data, dtype=float, copy=True)
        self._edit_written = False
        try:
            yield
        finally:
            self._end_edit()

    def move(self, indices: Iterable[int], offset) -> None:
        """
        Move the ``indices`` points by ``offset`` (data units), written live
        into their vertices. Within ``editing``, from where they were when
        the edit started (e.g. the offset of a drag since its press).
        """
        indices = sorted(indices)
        if not indices:
            return
        with self.editing():
            data = self._layer.data
            data[indices] = self._edit_start[indices] + np.asarray(offset)
            self._layer.refresh()
            self._write_shapes()

    def delete(self, indices: Iterable[int]) -> None:
        """Delete the ``indices`` points and their vertices (one undo step)."""
        indices = set(indices)
        if not indices:
            return
        shape_of = self._layer.features["shape"].to_numpy()
        touched = {int(shape_of[i]) for i in indices}
        with self._sync():
            self._layer.selected_data = indices
            self._layer.remove_selected()
        with self.editing():
            kept = self._write_shapes()
        self.rebuild()
        if kept is not None:
            # Their indices once deleted shapes are gone
            self._edited = {
                new for new, old in enumerate(kept) if old in touched
            }

    # -- Sync --

    @contextmanager
    def _sync(self):
        """Changes made here: not synced back."""
        self._syncing = True
        try:
            yield
        finally:
            self._syncing = False

    def _on_shapes_data(self, event) -> None:
        if not self._syncing and getattr(event, "action", None) in _DONE:
            self._edited = set()
            self.rebuild()

    def _end_edit(self) -> None:
        edit, self._edit = self._edit, None
        self._edit_start = None
        if edit is not None:
            edit.close()

    def _write_shapes(self) -> list[int] | None:
        """
        Write the points into the vertices of the shapes. Returns the shapes
        kept (their former indices, in order), None if nothing changed.
        """
        shapes = self._shapes
        features = self._layer.features
        points = np.asarray(self._layer.data, dtype=float)
        shape_of = np.asarray(features["shape"], dtype=int)
        vertex_of = np.asarray(features["vertex"], dtype=int)
        order = np.lexsort((vertex_of, shape_of))

        new_data, keep = [], []
        changed = False
        for s, old in enumerate(shapes.data):
            old = np.asarray(old, dtype=float)
            vertices = points[order][shape_of[order] == s]
            if len(vertices) == len(old):
                if np.allclose(vertices, old[:, -2:]):
                    new_data.append(old)
                    keep.append(s)
                    continue
            else:
                if len(vertices) < self._min_vertices:
                    changed = True  # the shape is deleted
                    continue
                if self._normalize is not None:
                    vertices = np.asarray(self._normalize(vertices), float)
            changed = True
            new_data.append(vertices)
            keep.append(s)

        if not changed:
            return None

        # The edit's undo step, from its first write on
        if self._edit is not None and not self._edit_written:
            self._edit.enter_context(self._undoable())
            self._edit_written = True
        undoable = nullcontext if self._edit is not None else self._undoable
        shape_types = [shapes.shape_type[s] for s in keep]
        kept_features = shapes.features.iloc[keep].reset_index(drop=True)
        with self._sync(), undoable():
            shapes.data = list(zip(new_data, shape_types))
            shapes.features = kept_features
        return keep

    # -- Style --

    def _size(self) -> float:
        """napari's vertex marker size (screen pixels) in data units."""
        scale = float(np.mean(np.abs(self._scale))) or 1.0
        zoom = float(self._viewer.camera.zoom) or 1.0
        return VERTEX_SIZE / (zoom * scale)

    def _highlight_color(self) -> np.ndarray:
        return np.asarray(self._highlight.highlight_color, dtype=float)

    def _style_selection(self) -> None:
        count = len(self._layer.data)
        if not count:
            return
        faces = np.tile(np.asarray(UNSELECTED_FACE, dtype=float), (count, 1))
        if self._selected:
            faces[sorted(self._selected)] = self._highlight_color()
        self._layer.face_color = faces

    def _update_style(self, _event=None) -> None:
        if len(self._layer.data):
            self._layer.size = self._size()
        self._layer.current_size = self._size()
        self._layer.border_color = self._highlight_color()
        self._style_selection()
