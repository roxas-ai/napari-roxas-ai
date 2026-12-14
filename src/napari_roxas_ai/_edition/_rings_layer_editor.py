from collections import deque
from typing import TYPE_CHECKING, Optional, ContextManager
from contextlib import contextmanager

import cv2
import napari.layers
import numpy as np
import pandas as pd
from magicgui.widgets import Container, PushButton, SpinBox
from napari.layers.base import ActionType
from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._job_runner import JobButton, JobHandle
from napari_roxas_ai._saving import start_saving
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._utils import make_rings_colormap
from napari_roxas_ai._writer._writer import save_layers_annotated_image
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present
from napari_roxas_ai._utils._callback_manager import (
    register_layer_callback,
    unregister_layer_callback,
)

from ._tools import (
    DELETE,
    UNDO,
    VECTOR,
    VERTEX_LASSO,
    EditToolsPanel,
    VertexLassoTool,
    shapes_page,
)

if TYPE_CHECKING:
    import napari

settings = SettingsManager()

# Maximum number of edits kept in the undo history (older edits are dropped)
UNDO_HISTORY_LIMIT = 50

CROSSDATING_WIDGET_NAME = "7 - Visual crossdating"

# The ring editor's toolbar: paths only, and the vertex lasso
RINGS_LAYOUT = [
    [
        "pan_zoom",
        None,
        "select",
        "direct",
        VERTEX_LASSO,
        None,
        "vertex_insert",
        "vertex_remove",
        None,
        "add_path",
        "add_polyline",
        None,
        DELETE,
        UNDO,
    ]
]


def rearrange_coordinates(coords: list) -> list:
    """
    Rearrange coordinates from left to right if needed.
    Args:
        coords (list): List of coordinates.
    Returns:
        list: Rearranged coordinates.
    """
    if coords is None or len(coords) < 2:
        return coords

    if coords[0][1] > coords[-1][1]:
        coords = coords[::-1]
    return coords


def _project_point_to_segment(
    p: np.ndarray, a: np.ndarray, b: np.ndarray
) -> tuple[float, float]:
    """
    Project point p onto segment [a, b].
    Returns:
        tuple[float, float]: (t, dist) where t is the projection location
        and dist is the Euclidean distance from p to the closest point on the segment.
    """
    ab = b - a
    ap = p - a
    denom = float(np.dot(ab, ab))
    if denom < 1e-12:
        return 0.0, float(np.linalg.norm(ap))
    t = float(np.dot(ap, ab) / denom)
    t_clamped = np.clip(t, 0.0, 1.0)
    proj = a + t_clamped * ab
    dist = float(np.linalg.norm(p - proj))
    return t, dist


def _get_local_vertex_insertion_index(
    vertices: np.ndarray, click_point: np.ndarray
) -> tuple[int, float]:
    """
    Determine the insertion index for click_point along polyline vertices using
    local vertex proximity (only checking segments adjacent to the closest vertex).
    """
    p = np.asarray(click_point)
    verts = np.asarray(vertices)
    n = len(verts)
    if n < 2:
        return n, 0.0

    dists_to_verts = np.linalg.norm(verts - p, axis=1)
    k = int(np.argmin(dists_to_verts))

    if k == 0:
        t, dist = _project_point_to_segment(p, verts[0], verts[1])
        insert_ind = 0 if t < 0 else 1
    elif k == n - 1:
        t, dist = _project_point_to_segment(p, verts[n - 2], verts[n - 1])
        insert_ind = n if t > 1 else n - 1
    else:
        t_left, dist_left = _project_point_to_segment(p, verts[k - 1], verts[k])
        t_right, dist_right = _project_point_to_segment(p, verts[k], verts[k + 1])
        if dist_left < dist_right:
            insert_ind = k
            dist = dist_left
        else:
            insert_ind = k + 1
            dist = dist_right

    return insert_ind, dist


def outside_rings_deletion(
    rings_table: pd.DataFrame, shape: tuple
) -> pd.DataFrame:
    """
    Delete rings that are outside the rings raster.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        shape (tuple): Shape of the image (height, width).
    Returns:
        pd.DataFrame: Updated rings table with only valid rings.
    """

    # Check if any point of the ring is inside the mask
    for i, coords in rings_table["RBXY"].items():
        coords = np.array(coords)
        is_any_valid = np.any(
            (coords[:, 0] >= 0)
            & (coords[:, 0] <= shape[0])
            & (coords[:, 1] >= 0)
            & (coords[:, 1] <= shape[1])
        )
        if not is_any_valid:
            rings_table.drop(i, inplace=True)
    return rings_table


def horizontal_rings_completion(coords: list, width: int) -> list:
    """
    This function takes a list of coordinates and a width, and ensures that the
    coordinates start at (x, 0) and end at (x, width).
    This allows to have complete rings across the entire width of the image.
    Straight lines to the edges is not the best approximation, but it allows to avoid crossing rings resulting from other interpolations.
    Args:
        coords (list): List of coordinates.
        width (int): Width of the image.
    Returns:
        list: Completed coordinates.
    """
    if hasattr(coords, "tolist"):
        coords = coords.tolist()

    if not coords:
        return []

    if coords[0][1] > 0:
        coords = [[coords[0][0], 0]] + coords
    if coords[-1][1] < width:
        coords = coords + [[coords[-1][0], width]]
    return coords


def horizontal_rings_clipping(coords: list, shape: tuple) -> list:
    """
    Clip the coordinates of the rings to the image shape.
    This ensures that all ring boundary vertices stay within the image boundaries.

    Args:
        coords (list): List of coordinates (y, x).
        shape (tuple): Shape of the image (height, width).
    Returns:
        list: Clipped coordinates.
    """
    if not coords:
        return []

    coords = np.array(coords)

    # Find the indices of points that are at or beyond the left (x<=0) and right (x>=width) boundaries
    width = shape[1]
    left_points = np.where(coords[:, 1] <= 0)[0]
    right_points = np.where(coords[:, 1] >= width)[0]

    # Safety check: if no points are at or beyond boundaries, use the full range.
    # This can happen after a lasso-delete operation removes vertices near the image edges,
    # leaving only internal points. We must avoid IndexError by checking if boundary indices exist.
    start_idx = left_points[-1] if len(left_points) > 0 else 0
    end_idx = right_points[0] + 1 if len(right_points) > 0 else len(coords)

    # Slice the coordinates to only include the relevant range within the boundaries
    coords = coords[start_idx:end_idx]

    # Final safeguard: Ensure we don't operate on empty arrays and clip everything precisely to [0, shape]
    if len(coords) > 0:
        coords[:, 0] = np.clip(coords[:, 0], 0, shape[0])
        coords[:, 1] = np.clip(coords[:, 1], 0, shape[1])

    return coords.tolist()


def calculate_polygon_area(coords: list, width: int) -> int:
    """
    This function calculates the number of pixels that would be drawn
    for a polygon defined by the given coordinates using the Shoelace formula.
    Args:
        coords (list): List of coordinates.
        width (int): Width of the canvas.
    Returns:
        int: Number of pixels that would be drawn for the polygon.
    """
    if hasattr(coords, "tolist"):
        coords = coords.tolist()

    if not coords:
        return 0

    coords = np.array([[0, 0]] + coords + [[0, width]])
    x, y = coords[:, 0], coords[:, 1]
    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return int(area)


def rasterize_rings(
    rings_table: pd.DataFrame, image_shape: tuple
) -> np.ndarray:
    """
    Rasterize the rings from the rings table into a 2D array.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        image_shape (tuple): Shape of the image (height, width).
    Returns:
        np.ndarray: Rasterized rings as a 2D array.
    """

    rings_raster = np.ones(image_shape) * settings.get(
        "rasterization.uncomplete_ring_value"
    )
    previous_boundary = np.flip(
        np.array([[0, 0], [0, image_shape[1]]]).round().astype("int32"), axis=1
    )[::-1]

    for _i, row in rings_table.iterrows():
        coords = np.flip(
            np.array(row["RBXY"]).round().astype("int32"),
            axis=1,
        )
        value = (
            row["YEAR"]
            if row["enabled"]
            else settings.get("rasterization.uncomplete_ring_value")
        )
        cv2.fillPoly(
            rings_raster, [np.vstack([previous_boundary, coords])], value
        )
        previous_boundary = coords[::-1]
    return rings_raster.astype("int32")


def update_rings_geometries(
    rings_table: pd.DataFrame, last_year: int, image_shape: tuple
) -> tuple:
    """
    Update the rings table with the new geometries and rasterize the rings.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        last_year (int): Year of the last complete ring.
        image_shape (tuple): Shape of the image (height, width).
    Returns:
        tuple: Updated rings table, rasterized rings, and colormap.
    """

    # Defensive check: if table is empty or missing RBXY, ensure it has the required structure
    if rings_table is None or rings_table.empty or "RBXY" not in rings_table.columns:
        # If RBXY is missing, we can't do much, so initialize with a dummy if totally empty
        if rings_table is None or rings_table.empty:
            rings_table = pd.DataFrame(
                {"RBXY": [[[0, 0], [0, image_shape[1] - 1]]]}
            )
        else:
            # Table has some data but not RBXY? Should not happen with new workers, but just in case
            if "RBXY" not in rings_table.columns:
                rings_table["RBXY"] = [
                    [[0, 0], [0, image_shape[1] - 1]]
                ] * len(rings_table)

    # Rearrange coordinates from left to right if needed
    rings_table["RBXY"] = rings_table["RBXY"].apply(rearrange_coordinates)

    # Ensure rings are inside the image
    rings_table = outside_rings_deletion(rings_table, image_shape)

    # Ensure complete rings
    rings_table["RBXY"] = rings_table["RBXY"].apply(
        lambda x: horizontal_rings_completion(x, image_shape[1])
    )

    # Clip rings to the image dimensions
    rings_table["RBXY"] = rings_table["RBXY"].apply(
        lambda x: horizontal_rings_clipping(x, image_shape)
    )

    # Sort new rings chronologically by using the area of the polygon formed with the ring and the image top edge
    rings_table["cells_above"] = rings_table["RBXY"].apply(
        lambda x: calculate_polygon_area(x, image_shape[1])
    )
    rings_table = (
        rings_table.sort_values(by="cells_above", ascending=True)
        .reset_index(drop=True)
        .rename_axis("id")
    )

    # Remove dummy boundary (at row 0) if other boundaries exist
    if len(rings_table) > 1:
        first_ring_coords = np.asarray(rings_table.iloc[0]["RBXY"])
        # If all points in the first boundary are at row 0 (within a small tolerance)
        if np.all(first_ring_coords[:, 0] <= 1e-3):
            rings_table = (
                rings_table.iloc[1:]
                .reset_index(drop=True)
                .rename_axis("id")
            )

    rings_table["YEAR"] = [
        a + 1 for a in range(last_year - len(rings_table), last_year)
    ]

    # Disable rings (strictly enforce that ONLY the first ring is uncomplete/disabled)
    rings_table["enabled"] = True
    rings_table.loc[0, "enabled"] = False

    # Rings_rasterization
    rings_raster = rasterize_rings(rings_table, image_shape)

    # Build a new colormap
    unique_rings_raster_values = np.unique(rings_raster)
    colormap = make_rings_colormap(unique_rings_raster_values)

    return rings_table, rings_raster, colormap


def interpolate_row_at_col(coords_rc: list, col_query: float) -> float:
    # used to place the YEAR label vertically centered *inside* a ring at the left margin:
    # take each ring boundary polyline, compute its row-position at a fixed column (near the left edge),
    # then the ring center is halfway between boundary i and i+1 at that same column.
    pts = np.asarray(coords_rc, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < 2:
        return float("nan")

    rows = pts[:, 0]
    cols = pts[:, 1]

    order = np.argsort(cols)
    cols = cols[order]
    rows = rows[order]

    if col_query <= cols[0]:
        return float(rows[0])
    if col_query >= cols[-1]:
        return float(rows[-1])

    j = int(np.searchsorted(cols, col_query) - 1)
    c0, c1 = float(cols[j]), float(cols[j + 1])
    r0, r1 = float(rows[j]), float(rows[j + 1])

    if c1 == c0:
        return float(r0)

    t = (col_query - c0) / (c1 - c0)
    return float(r0 + t * (r1 - r0))


class RingsLayerEditorWidget(Container):
    @property
    def _input_layer(self) -> Optional["napari.layers.Labels"]:
        """Get the single valid ring layer currently in the viewer."""
        valid_layers = self._get_valid_layers()
        return valid_layers[0] if valid_layers else None

    @property
    def _scan_layer(self) -> Optional["napari.layers.Image"]:
        """Get the single valid scan layer currently in the viewer."""
        scan_extension = settings.get("file_extensions.scan_file_extension")[0]
        for layer in self._viewer.layers:
            if isinstance(layer, napari.layers.Image) and layer.name.endswith(
                scan_extension
            ):
                return layer
        return None

    def _get_rings_data(self, source_layer: "napari.layers.Layer") -> pd.DataFrame:
        """
        Extract RBXY, YEAR, and enabled status from a layer.
        Handles both Labels (via features) and Shapes (via data/features).
        """
        if source_layer is None:
            return pd.DataFrame()

        # Extract features/data based on layer type
        if hasattr(source_layer, "features") and source_layer.features is not None:
            df = source_layer.features.copy()
        else:
            df = pd.DataFrame()

        # Handle RBXY extraction
        if "RBXY" not in df.columns:
            if isinstance(source_layer, napari.layers.Shapes):
                affine = getattr(source_layer, "affine", None)
                scale = np.array(
                    getattr(source_layer, "scale", [1.0, 1.0])[-2:], dtype=float
                )
                if affine is not None and not np.allclose(
                    affine.affine_matrix, np.eye(3)
                ):
                    # Conjugate affine matrix by scale to convert from world to data coordinates
                    S = np.diag(np.append(scale, 1.0))
                    S_inv = np.diag(np.append(1.0 / scale, 1.0))
                    data_affine_matrix = S_inv @ affine.affine_matrix @ S
                    from napari.utils.transforms import Affine

                    data_affine = Affine(affine_matrix=data_affine_matrix)
                    df["RBXY"] = [
                        data_affine(coords).tolist()
                        for coords in source_layer.data
                    ]
                else:
                    df["RBXY"] = [coords.tolist() for coords in source_layer.data]
            else:
                return pd.DataFrame()

        # Handle YEAR assignment if missing
        if "YEAR" not in df.columns:
            n = len(df)
            last_year = 9999
            if source_layer.metadata and "rings_outmost_complete_year" in source_layer.metadata:
                last_year = int(source_layer.metadata["rings_outmost_complete_year"])
            df["YEAR"] = list(range(last_year - n + 1, last_year + 1))

        # Handle enabled status
        if "enabled" not in df.columns:
            df["enabled"] = True

        return df

    def _set_ui_editing_mode(self, editing: bool) -> None:
        """Toggle UI visibility for editing/idle states."""
        self._is_editing = editing
        self._edit_rings_geometries_button.visible = not editing
        self._last_year_row.visible = not editing
        self._save_all_layers_button.visible = not editing
        self._visual_crossdating_button.visible = not editing

        self._cancel_rings_geometries_button.visible = editing
        self._apply_rings_geometries_button.visible = editing
        self._update_undo_button_state()

        self._update_edit_button_state()

    def _update_edit_button_state(self, *args) -> None:
        """Update the enabled state and tooltip of the Edit Rings button."""
        if self._is_editing or "Rings Modification" in self._viewer.layers:
            return
        if "Cells Modification" in self._viewer.layers:
            self._edit_rings_geometries_button.enabled = False
            self._edit_rings_geometries_button.tooltip = (
                "Please apply or cancel active cell edits before editing rings."
            )
        else:
            self._edit_rings_geometries_button.enabled = True
            self._edit_rings_geometries_button.tooltip = None

    def _abort_editing_mode(self, message: str) -> None:
        """Leave editing mode cleanly when an edit session cannot be started/finished.

        Without this the UI would stay in "editing" state (Apply/Cancel buttons
        shown) while the .cells/.rings layers remain hidden, leaving the user stuck.
        """
        show_info(message)
        self._edit_tools.end_editing()
        self._set_ui_editing_mode(False)
        self._restore_original_visibility()

    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__(labels=False)
        self._viewer = viewer
        prevent_duplicate_dock_if_already_present(self, viewer, "6 - Edit rings")
        self.settings = SettingsManager()

        self._layer_callback = None
        self._is_editing = False
        self._is_updating = False  # Global lock for scenegraph modifications
        
        # Debounce timer for Rings Years updates to prevent scenegraph collisions during editing
        self._years_update_timer = QTimer()
        self._years_update_timer.setSingleShot(True)
        self._years_update_timer.timeout.connect(self._update_rings_years_layer)

        # Stores visibility of .cells and .rings layers before editing to restore them later
        self._layer_visibility_states = {}

        # --- UNDO STATE ---
        # Snapshots of the "Rings Modification" layer taken before each completed edit
        self._undo_stack = deque(maxlen=UNDO_HISTORY_LIMIT)
        # Snapshot of the current (last committed) state of the edit layer
        self._undo_current = None
        # Suppresses snapshot recording during programmatic modifications
        self._undo_recording_paused = False

        # --- UI WIDGETS ---
        # Create spinbox for the user-facing "Last Complete Ring Year".
        # We enforce a limit of -100,000 as requested, while internal buffers go further.
        year_value = 9999
        if self._input_layer and "rings_outmost_complete_year" in self._input_layer.metadata:
            year_value = self._input_layer.metadata["rings_outmost_complete_year"]

        self._last_year_spinbox = SpinBox(
            value=max(-100000, min(9999, int(year_value))),
            label="Last Complete Ring Year:",
            min=-100000,
            max=9999,
            step=1,
        )

        self._last_year_update_button = PushButton(
            text="Update Year"
        )
        self._last_year_update_button.changed.connect(self._update_layer_year)

        # Create a button to create the rings working layer
        self._edit_rings_geometries_button = PushButton(
            text="Edit Ring Boundaries"
        )
        self._edit_rings_geometries_button.changed.connect(
            self._edit_rings_geometries
        )

        # Create a button to cancel the changes
        self._cancel_rings_geometries_button = PushButton(
            text="Cancel Ring Changes", visible=False
        )
        self._cancel_rings_geometries_button.changed.connect(
            self._cancel_rings_geometries
        )

        # Create a button to apply the changes
        self._apply_rings_geometries_button = PushButton(
            text="Apply Ring Changes", visible=False
        )
        self._apply_rings_geometries_button.changed.connect(
            self._apply_rings_geometries
        )

        # Create a button to save all layers (shows the save's progress)
        self._save_all_layers_button = JobButton(
            text="Save All Layers", start=self._save_all_layers
        )

        # Create a button to open the visual crossdating widget
        self._visual_crossdating_button = PushButton(
            text="Perform Visual Crossdating"
        )
        self._visual_crossdating_button.changed.connect(
            self._open_visual_crossdating
        )

        # Apply and Cancel side by side (confirming button first)
        self._session_buttons = Container(
            widgets=[
                self._apply_rings_geometries_button,
                self._cancel_rings_geometries_button,
            ],
            layout="horizontal",
            labels=False,
        )
        self._session_buttons.margins = (0, 0, 0, 0)

        # The tools of the edit session: napari's path tools and the vertex
        # lasso (its edits are undone as one step each, the rings it changes
        # reordered); its Undo button runs the undo of the edit session
        self._vertex_lasso = VertexLassoTool(
            viewer,
            undoable=self._vertex_edit,
            normalize=lambda vertices: np.asarray(
                rearrange_coordinates(np.asarray(vertices).tolist()), float
            ),
        )
        self._edit_tools = EditToolsPanel(
            viewer,
            {
                VECTOR: shapes_page(
                    RINGS_LAYOUT,
                    [self._vertex_lasso],
                    actions={DELETE: self._vertex_lasso.delete},
                    action_states=self._vertex_lasso.action_states,
                )
            },
            visible=False,
        )
        self._edit_tools.set_undo(self._undo_last_change)

        self._last_year_row = Container(
            widgets=[
                self._last_year_spinbox,
                self._last_year_update_button,
            ],
            layout="horizontal",
        )

        self.extend(
            [
                self._edit_rings_geometries_button,
                self._last_year_row,
                self._save_all_layers_button,
                self._visual_crossdating_button,
                # Session buttons above the tools: they stay in place when
                # the tools panel changes size (tool options)
                self._session_buttons,
                self._edit_tools,
            ]
        )

        self._viewer.layers.events.inserted.connect(self._on_layer_change)
        self._viewer.layers.events.removed.connect(self._on_layer_change)

        # --- INITIALIZATION ---
        self._connect_layer_callback()
        self._update_edit_button_state()
        # Ensure 'Rings Years' layer is initialized if a rings layer already exists.
        # A small delay ensures that napari has finished its initial layer setup.
        # Use a slightly longer delay and immediate follow-up to ensure visibility.
        self._years_update_timer.start(500)
        QTimer.singleShot(1000, lambda: self._years_update_timer.start(10))

    def _save_all_layers(self) -> JobHandle | None:
        """Save the unsaved layers; editing is locked meanwhile."""
        handle = start_saving(self._viewer.layers, only_unsaved=True)
        if handle is None:
            return None  # nothing to save (reported to the user)

        self._edit_rings_geometries_button.enabled = False
        handle.connect(
            on_finished=lambda _: self._update_edit_button_state()
        )
        return handle

    def _open_visual_crossdating(self) -> None:
        """Open the visual crossdating widget, a popup window."""
        from napari_roxas_ai._utils._floating_dock import show_popup

        already_open = any(
            name.startswith(CROSSDATING_WIDGET_NAME)
            for name in self._viewer.window.dock_widgets
        )
        try:
            dock_widget, _ = self._viewer.window.add_plugin_dock_widget(
                "napari-roxas-ai", CROSSDATING_WIDGET_NAME
            )
        except Exception as e:  # noqa: BLE001
            show_warning(f"Could not open the visual crossdating widget: {e}")
            return

        # A new widget makes its dock a popup itself; an already open one
        # (maybe hidden) is shown again
        if already_open:
            show_popup(dock_widget)

    # --- UNDO ---

    def _get_edit_layer(self) -> Optional["napari.layers.Shapes"]:
        """Get the 'Rings Modification' layer of the current edit session."""
        if "Rings Modification" in self._viewer.layers:
            return self._viewer.layers["Rings Modification"]
        return None

    def _snapshot_edit_layer(self, layer: "napari.layers.Shapes") -> dict:
        """Capture everything needed to restore the edit layer to its current state."""
        return {
            "data": [np.array(d, copy=True) for d in layer.data],
            "shape_type": list(layer.shape_type),
            "edge_color": np.array(layer.edge_color, copy=True),
            "edge_width": list(layer.edge_width),
            "features": layer.features.copy(),
        }

    @staticmethod
    def _snapshots_equal(a: dict, b: dict) -> bool:
        """Compare the geometries and features of two snapshots."""
        if len(a["data"]) != len(b["data"]):
            return False
        if not all(
            np.array_equal(da, db) for da, db in zip(a["data"], b["data"])
        ):
            return False
        return a["features"].equals(b["features"])

    def _reset_undo_history(
        self, layer: Optional["napari.layers.Shapes"] = None
    ) -> None:
        """Clear the undo history and use the given layer state as starting point."""
        self._undo_stack = deque(maxlen=UNDO_HISTORY_LIMIT)
        self._undo_current = (
            self._snapshot_edit_layer(layer) if layer is not None else None
        )
        self._update_undo_button_state()

    def _record_undo_step(self) -> None:
        """Store the last committed state if the edit layer has changed since."""
        layer = self._get_edit_layer()
        if layer is None or self._undo_current is None:
            return
        new_snapshot = self._snapshot_edit_layer(layer)
        if not self._snapshots_equal(new_snapshot, self._undo_current):
            self._undo_stack.append(self._undo_current)
        self._undo_current = new_snapshot
        self._update_undo_button_state()

    @contextmanager
    def _undoable_operation(self) -> ContextManager[None]:
        """Group several programmatic modifications into a single undo step."""
        self._undo_recording_paused = True
        try:
            yield
        finally:
            self._undo_recording_paused = False
            self._record_undo_step()

    @contextmanager
    def _vertex_edit(self) -> ContextManager[None]:
        """A write of the vertex mirror into the rings: one undo step, then
        the year labels follow the rings."""
        with self._undoable_operation():
            yield
        self._years_update_timer.start(100)

    def _on_edit_layer_data_change(self, event=None) -> None:
        """Record an undo step once a user edit of the edit layer is completed."""
        if self._undo_recording_paused:
            return
        # Only completed actions are recorded: the "-ing" events are not emitted
        # for every edit (e.g. not for vertex moves in direct mode).
        if getattr(event, "action", None) not in (
            ActionType.CHANGED,
            ActionType.ADDED,
            ActionType.REMOVED,
        ):
            return

        self._record_undo_step()

    def _custom_vertex_insert(self, layer, event) -> None:
        """
        Insert a vertex into a selected ring path using local vertex proximity.
        Finds the closest vertex on the ring boundary and evaluates only the
        immediate neighboring segments, preventing unintended connections to distant tails.
        """
        if not layer.selected_data or not layer.data:
            return

        coordinates = layer.world_to_data(event.position)
        coord = np.array([coordinates[i] for i in layer._slice_input.displayed])

        best_shape_idx = None
        best_insert_ind = None
        min_dist = float("inf")

        for index in layer.selected_data:
            if index >= len(layer._data_view.shapes):
                continue
            shape = layer._data_view.shapes[index]
            from napari.layers.shapes._shapes_models import Path as ShapePath

            if not isinstance(shape, ShapePath):
                continue
            vertices = layer._data_view.displayed_vertices[
                layer._data_view.displayed_vertices_to_shape_num == index
            ]
            if len(vertices) < 2:
                continue
            insert_ind, dist = _get_local_vertex_insertion_index(vertices, coord)
            if dist < min_dist:
                min_dist = dist
                best_shape_idx = index
                best_insert_ind = insert_ind

        if best_shape_idx is None:
            from napari.layers.shapes._shapes_mouse_bindings import (
                vertex_insert as napari_vertex_insert,
            )

            napari_vertex_insert(layer, event)
            return

        index = best_shape_idx
        ind = best_insert_ind
        vertices = layer._data_view.shapes[index].data

        layer.events.data(
            value=layer.data,
            action=ActionType.CHANGING,
            data_indices=(index,),
            vertex_indices=((ind,),),
        )
        vertices = np.insert(vertices, ind, [coordinates], axis=0)
        with layer.events.set_data.blocker():
            layer._data_view.edit(index, vertices, new_type=None)
        layer.events.data(
            value=layer.data,
            action=ActionType.CHANGED,
            data_indices=(index,),
            vertex_indices=((ind,),),
        )
        layer.refresh()

    def _update_undo_button_state(self) -> None:
        """Enable the undo button only if there is something to undo."""
        self._edit_tools.set_undo_enabled(
            self._is_editing and bool(self._undo_stack)
        )
        # Lets the unsaved changes guard know whether the session has edits
        layer = self._get_edit_layer()
        if layer is not None:
            layer.metadata["_is_dirty"] = bool(self._undo_stack)

    def _undo_last_change(self) -> None:
        """Restore the edit layer to the state before the last change."""
        layer = self._get_edit_layer()
        if not self._is_editing or layer is None or not self._undo_stack:
            show_info("Nothing to undo")
            return

        snapshot = self._undo_stack.pop()
        self._undo_recording_paused = True
        try:
            if hasattr(layer, "_mouse_drag_gen"):
                layer._mouse_drag_gen.clear()
            layer.selected_data = set()
            layer._selected_vertex = None
            layer._value = (None, None)
            layer._is_moving = False
            layer._drag_box = None
            layer.data = list(zip(snapshot["data"], snapshot["shape_type"]))
            if snapshot["data"]:
                layer.edge_color = snapshot["edge_color"]
                layer.edge_width = snapshot["edge_width"]
            layer.features = snapshot["features"].copy()
            layer.refresh()
        finally:
            self._undo_recording_paused = False

        self._undo_current = snapshot
        self._update_undo_button_state()
        # (the vertex mirror follows the restored rings by itself)
        self._years_update_timer.start(100)

    def _nudge_selected_rings(self, dy: float, dx: float) -> None:
        """
        Nudge the entirety of all currently selected ring boundaries by (dy, dx).
        """
        if not self._is_editing:
            return
        layer = self._get_edit_layer()
        if layer is None:
            return

        if not layer.selected_data:
            return

        selected_indices = set(layer.selected_data)
        new_data = []
        for i, shape_coords in enumerate(layer.data):
            if i in selected_indices:
                shifted = np.array(shape_coords, copy=True, dtype=np.float64) + np.array(
                    [dy, dx], dtype=np.float64
                )
                new_data.append(shifted)
            else:
                new_data.append(shape_coords)

        with self._undoable_operation():
            layer.data = list(zip(new_data, layer.shape_type))
            layer.selected_data = selected_indices
            layer.refresh()

        self._years_update_timer.start(100)

    @contextmanager
    def _pause_rendering(self) -> ContextManager[None]:
        """
        Context manager to batch layer additions/removals.

        Uses napari's own batching, so the scenegraph update is deferred while
        layers are added or removed. On exit napari collects the OpenGL
        resources of the removed layers, waits for the GPU to finish and only
        then rebuilds the scenegraph. Skipping that step leaves dangling
        resources that crash some Windows drivers with an access violation
        in glDrawArrays.
        """
        with self._viewer.layers.batched_update():
            yield

    def _on_layer_change(self, event=None):
        """Called when layers are added/removed in the viewer.
        Ensures persistent 'Rings Years' labels stay in sync with the current layers.
        """
        # Guard against recursive updates from "Rings Years" itself
        if event is not None and hasattr(event, "value") and event.value is not None:
            if getattr(event.value, "name", "") == "Rings Years":
                return

        self._update_edit_button_state()

        # Always trigger years update when layer list changes
        self._years_update_timer.start(50)

        # Cancel the edit session when the layer it was started from or its
        # working layer is removed (apply/cancel remove it while _is_updating)
        if (
            self._is_editing
            and not self._is_updating
            and getattr(event, "type", None) == "removed"
            and (
                event.value is getattr(self, "_current_input_layer", None)
                or event.value.name == "Rings Modification"
            )
        ):
            # Deferred: removing layers while napari is still removing the
            # selected ones makes napari fail on the already removed layers
            QTimer.singleShot(0, self._cancel_if_editing)
            return

        if self._is_editing:
            return

        if not self._get_valid_layers():
            self._disconnect_layer_callback()
            self._last_year_spinbox.value = 9999
            return

        self._connect_layer_callback()

    def _cancel_if_editing(self) -> None:
        if self._is_editing:
            self._cancel_rings_geometries()

    def _deferred_remove_layer(self, name: str) -> None:
        """
        Safely remove a layer by name in the next event loop iteration.

        Direct removal of layers during complex event emissions (like inside a button 
        click handler that also modifies layer data) can lead to Tracebacks in 
        Napari's evented list or Vispy's scenegraph manager.
        
        Using QTimer.singleShot(50, ...) ensures the removal happens when the current
        processing cycle is complete and the GUI event loop is idle.
        """
        def _rm():
            if name in self._viewer.layers:
                try:
                    # Before removing, we hide the layer to stop Vispy from 
                    # trying to draw it while it's being purged from the list.
                    self._viewer.layers[name].visible = False
                    self._viewer.layers.remove(name)
                except Exception:
                    # Catch all to prevent crashes if the layer was already 
                    # removed by another concurrent event.
                    pass

        QTimer.singleShot(50, _rm)

    def _get_valid_layers(self, widget=None) -> list:
        """Get layers that are both Labels type and match the rings file extension."""
        rings_extension = settings.get("file_extensions.rings_file_extension")[
            0
        ]
        valid_layers = []

        for layer in self._viewer.layers:
            if isinstance(layer, napari.layers.Labels) and layer.name.endswith(
                rings_extension
            ):
                valid_layers.append(layer)

        return valid_layers

    def _connect_layer_callback(self):
        """Connect callback to the currently selected layer."""
        # Clean up any previous callback first
        self._disconnect_layer_callback()

        if self._input_layer is not None:
            # Connect to the layer's events using the shared callback manager
            self._layer_callback = register_layer_callback(
                self._input_layer, self, self._on_layer_data_change
            )
            self._update_year_spinbox()
            self._years_update_timer.start(50)

    def _disconnect_layer_callback(self):
        """Disconnect callback from the previously selected layer."""
        if (
            self._input_layer is not None
            and self._layer_callback is not None
        ):
            unregister_layer_callback(self._input_layer, self)
            self._layer_callback = None

    def _on_layer_data_change(self, event=None):
        """Called when the data in the selected layer changes."""
        # Only respond to data, metadata, or features changes
        if (
            event.type == "data"
            or event.type == "metadata"
            or event.type == "features"
        ):

            # Update the spinbox value
            self._update_year_spinbox()
            # Defer updating years layer to avoid scenegraph issues during event emission
            self._years_update_timer.start(50)


    def _update_layer_year(self) -> None:
        """Update the metadata and features year of the current layer."""
        if self._input_layer:
            layer = self._input_layer
            new_outmost_year = self._last_year_spinbox.value

            # ATOMIC-LIKE UPDATE WITH EVENT BLOCKER:
            # We block events during the update to prevent feedback loops with other widgets
            # (like the crossdating plotter) while the data is in an intermediate state.
            with layer.events.blocker():
                layer.metadata["rings_outmost_complete_year"] = new_outmost_year
                new_rings_table, new_rings_raster, new_colormap = (
                    update_rings_geometries(
                        rings_table=layer.features,
                        last_year=new_outmost_year,
                        image_shape=layer.data.shape,
                    )
                )
                layer.data = new_rings_raster
                layer.features = new_rings_table
                layer.colormap = new_colormap
                layer.metadata["_is_dirty"] = True

            # Manually trigger events after the update is complete and consistent
            layer.events.metadata()
            layer.events.features()
            layer.events.data()

            # Redraw the annotated image with the new ring years
            save_layers_annotated_image(
                self._viewer.layers, layer.metadata.get("sample_stem_path")
            )
            show_info(f"Year successfully updated to {new_outmost_year}")

    def _edit_rings_geometries(self) -> None:
        """Run the segmentation analysis in a separate thread."""
        if "Cells Modification" in self._viewer.layers:
            show_warning("Please apply or cancel active cell edits before editing rings.")
            return

        # Get the selected input layer
        input_layer = self._input_layer
        
        # If no rings layer exists, we need at least a scan layer to determine dimensions
        scan_layer = None
        if not input_layer:
            scan_layer = self._scan_layer
            if not scan_layer:
                QMessageBox.warning(
                    None, 
                    "Error", 
                    "No valid rings or scan layer found.\n"
                    "Please load a .scan image first to add rings manually."
                )
                return

        # --- LAYER VISIBILITY MANAGEMENT ---
        # Hide .cells, .rings, and .cwt_circles layers to reduce clutter during ring boundary editing.
        # Store their original visibility state to restore it when editing is finished.
        self._layer_visibility_states = {}
        for layer in self._viewer.layers:
            if (
                layer.name.endswith(".cells")
                or layer.name.endswith(".rings")
                or layer.name.endswith(".cwt_circles")
            ):
                self._layer_visibility_states[layer.name] = layer.visible
                layer.visible = False

        # --- UI UPDATE ---
        self._set_ui_editing_mode(True)

        # The layer the session is based on: the rings layer, or the scan
        # layer when rings are drawn from scratch
        self._current_input_layer = input_layer or scan_layer

        # If there is already an edit session open, remove old helper layers first
        if "Rings Modification" in self._viewer.layers:
            self._deferred_remove_layer("Rings Modification")

        # Build a DF in the same logical order as the annotated export
        if input_layer:
            df = input_layer.features.copy()
        else:
            # No rings layer: create a dummy table to enable editing
            df = pd.DataFrame(
                {
                    "RBXY": [[ [0.0, 0.0], [0.0, scan_layer.data.shape[1]-1] ]],
                    "YEAR": [9999],
                    "enabled": [False],
                }
            )

        # Prefer YEAR ordering; otherwise fall back to cells_above if present
        if "YEAR" in df.columns:
            df = df.sort_values("YEAR").reset_index(drop=True)
        elif "cells_above" in df.columns:
            df = df.sort_values("cells_above").reset_index(drop=True)

        # Do NOT drop disabled rings; the top "uncomplete" boundary is required
        # to preserve the red/uncomplete region after rasterization.
        if "enabled" in df.columns:
            df["enabled"] = df["enabled"].fillna(True)

        if df.empty or "RBXY" not in df.columns or "YEAR" not in df.columns:
            self._abort_editing_mode("No valid rings to edit")
            return

        # Simplify boundary coordinates using cv2.approxPolyDP if tolerance is > 0
        simplified_boundary_lines = []
        keep_rows = []
        tolerance = settings.get("vectorization.rings_tolerance")
        for i, coords in enumerate(df["RBXY"].tolist()):
            if not isinstance(coords, (list, tuple)) or len(coords) < 2:
                continue

            if tolerance > 0:
                approx = cv2.approxPolyDP(
                    np.array(coords, dtype=np.float32),
                    epsilon=tolerance,
                    closed=False,
                )
                approx = np.squeeze(approx)
            else:
                approx = np.array(coords, dtype=np.float32)

            if approx.ndim != 2 or approx.shape[0] < 2:
                continue

            simplified_boundary_lines.append(rearrange_coordinates(approx.tolist()))
            keep_rows.append(i)

        # Ensure features rows match the number of shapes
        df = df.iloc[keep_rows].reset_index(drop=True)
        if df.empty:
            self._abort_editing_mode("No valid rings to edit")
            return

        # Determine scale
        layer_scale = input_layer.scale if input_layer else scan_layer.scale

        # Create the editable Shapes layer
        shapes_layer = self._viewer.add_shapes(
            simplified_boundary_lines,
            shape_type="path",
            edge_color=settings.get("vectorization.rings_edge_color"),
            edge_width=settings.get("vectorization.rings_edge_width"),
            opacity=1,
            name="Rings Modification",
            scale=layer_scale,
            features={
                "YEAR": df["YEAR"].tolist(),
                "enabled": (
                    df["enabled"].fillna(True).tolist()
                    if "enabled" in df.columns
                    else [True] * len(df)
                ),
            },
        )

        self._update_rings_years_layer()

        self._viewer.layers.selection.active = shapes_layer

        # Track the edit session history for undo (button and Ctrl/Cmd+Z)
        self._reset_undo_history(shapes_layer)
        shapes_layer.events.data.connect(self._on_edit_layer_data_change)

        self._edit_tools.edit(VECTOR, shapes_layer)
        shapes_layer._drag_modes[shapes_layer._modeclass.VERTEX_INSERT] = (
            self._custom_vertex_insert
        )

        # Fine-positioning controls (1 px fine with Ctrl+Arrow, 10 px with Ctrl+Shift+Arrow)
        shapes_layer.bind_key(
            "Control-Up",
            lambda _layer: self._nudge_selected_rings(-1.0, 0.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Down",
            lambda _layer: self._nudge_selected_rings(1.0, 0.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Left",
            lambda _layer: self._nudge_selected_rings(0.0, -1.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Right",
            lambda _layer: self._nudge_selected_rings(0.0, 1.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Shift-Up",
            lambda _layer: self._nudge_selected_rings(-10.0, 0.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Shift-Down",
            lambda _layer: self._nudge_selected_rings(10.0, 0.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Shift-Left",
            lambda _layer: self._nudge_selected_rings(0.0, -10.0),
            overwrite=True,
        )
        shapes_layer.bind_key(
            "Control-Shift-Right",
            lambda _layer: self._nudge_selected_rings(0.0, 10.0),
            overwrite=True,
        )

        self._update_year_spinbox()

    def _restore_original_visibility(self) -> None:
        """
        Restore the original visibility state of layers that were hidden during editing.
        Also ensures that the current input rings layer is visible.
        """
        try:
            # First, restore states from the saved dictionary
            for layer_name, visible in self._layer_visibility_states.items():
                if layer_name in self._viewer.layers:
                    self._viewer.layers[layer_name].visible = visible
            
            # Explicitly ensure the current input layer (.rings) is visible
            # since it was definitely hidden by _edit_rings_geometries
            input_layer = self._input_layer
            if input_layer is not None:
                input_layer.visible = True
                # Force events to ensure UI and Vispy are updated
                input_layer.events.visible()
                input_layer.events.data()

            self._layer_visibility_states = {}
            
            # Force a canvas update to ensure the restored layers are redrawn
            qt_viewer = getattr(self._viewer.window, "_qt_viewer", None)
            
            if qt_viewer is not None and hasattr(qt_viewer, "canvas"):
                canvas = qt_viewer.canvas
                if canvas is not None:
                    if hasattr(canvas, "update"):
                        canvas.update()
                    elif hasattr(canvas, "native") and hasattr(canvas.native, "update"):
                        canvas.native.update()
        except Exception:
            pass

    def _cancel_rings_geometries(self) -> None:
        """Cancel the changes made to the input layer and cleanup the edit session."""
        if self._is_updating:
            return
        self._is_updating = True

        try:
            with self._pause_rendering():
                # Cleanup temporary modification and selection layers
                # We hide them first to stop Vispy rendering before they are removed.
                self._edit_tools.end_editing()
                if "Rings Modification" in self._viewer.layers:
                    self._viewer.layers["Rings Modification"].visible = False
                    self._viewer.layers.remove("Rings Modification")
                self._reset_undo_history()

            # Reset UI widgets visibility and state (outside pause)
            self._set_ui_editing_mode(False)

            # Defer visibility restoration slightly to let scenegraph settle from removals
            QTimer.singleShot(100, self._restore_original_visibility)

            show_info("Rings changes cancelled")
            self._years_update_timer.start(200)

        except Exception as e:
            show_info(f"Error cancelling ring changes: {str(e)}")
        finally:
            self._is_updating = False

    def _apply_rings_geometries(self) -> None:
        """Apply the changes to the input layer and finish the edit session."""
        if self._is_updating:
            return
        self._is_updating = True

        try:
            with self._pause_rendering():
                if "Rings Modification" not in self._viewer.layers:
                    self._abort_editing_mode("No editing layer found")
                    return

                layer = self._viewer.layers["Rings Modification"]
                layer.visible = False # Hide immediately to stop rendering

                # Prepare the new geometries for rasterization
                rings_table = self._get_rings_data(layer)
                self._edit_tools.end_editing()

                # Cleanup temporary edit layers.
                # Explicit hiding before removal prevents Vispy from drawing partially purged states.
                self._viewer.layers.remove("Rings Modification")
                self._reset_undo_history()

                input_layer = self._input_layer
                if input_layer is None:
                    # If we don't have a rings layer, we must have a scan layer
                    scan_layer = self._scan_layer
                    if not scan_layer:
                        self._abort_editing_mode(
                            "No valid rings or scan layer found to apply changes"
                        )
                        return

                    # Initialize a new rings layer based on scan layer dimensions
                    rings_extension = settings.get("file_extensions.rings_file_extension")[0]
                    rings_layer_name = f"{scan_layer.name.split('.')[0]}{rings_extension}"
                    
                    # Create empty data and default metadata
                    data_shape = scan_layer.data.shape[:2]
                    empty_data = np.zeros(data_shape, dtype=np.int32)
                    
                    # Copy sample metadata from scan layer
                    rings_metadata = {}
                    if scan_layer.metadata:
                        for k, v in scan_layer.metadata.items():
                            if k.startswith(("sample_", "spatial_resolution", "meas_geometry")):
                                rings_metadata[k] = v
                    
                    rings_metadata["rings_outmost_complete_year"] = self._last_year_spinbox.value
                    
                    # Add new Labels layer to viewer
                    input_layer = self._viewer.add_labels(
                        empty_data,
                        name=rings_layer_name,
                        scale=scan_layer.scale,
                        metadata=rings_metadata,
                        features=pd.DataFrame(),
                    )
                    
                    # Connect callback and ensure it's selected
                    self._connect_layer_callback()
                    self._viewer.layers.selection.active = input_layer

                # Update the rings layer with the new geometries
                new_rings_table, new_rings_raster, new_colormap = (
                    update_rings_geometries(
                        rings_table=rings_table,
                        last_year=input_layer.metadata[
                            "rings_outmost_complete_year"
                        ],
                        image_shape=input_layer.data.shape,
                    )
                )

                # Update the rings layer with the new geometries
                input_layer.data = new_rings_raster
                input_layer.features = new_rings_table
                input_layer.colormap = new_colormap
                input_layer.metadata["_is_dirty"] = True

            # UI Update (outside pause)
            self._set_ui_editing_mode(False)

            # Defer visibility restoration slightly to let scenegraph settle from removals
            QTimer.singleShot(100, self._restore_original_visibility)

            # Defer updating years layer to ensure all other layer removals/modifications are settled
            self._years_update_timer.start(400)
            show_info("Ring boundaries successfully updated")

        except Exception as e:
            show_info(f"Error applying ring changes: {str(e)}")
        finally:
            self._is_updating = False

    def _update_year_spinbox(self) -> None:
        """Update the year spinbox value based on the selected layer."""
        if self._input_layer:
            layer = self._input_layer
            if "rings_outmost_complete_year" in layer.metadata:
                year = layer.metadata["rings_outmost_complete_year"]
                # Clip value to spinbox range to prevent ValueError
                self._last_year_spinbox.value = max(
                    self._last_year_spinbox.min,
                    min(self._last_year_spinbox.max, int(year)),
                )

    def _update_rings_years_layer(self) -> None:
        """
        Update or recreate the persistent 'Rings Years' points layer.
        This layer displays the year labels for each ring boundary at the left margin.
        It automatically tracks whether the viewer is in standard mode (Labels layer)
        or editing mode (Shapes layer).
        """
        # Global lock: prevents background updates from colliding with 
        # UI-driven layer modifications (like Apply/Cancel).
        if self._is_updating:
            return
            
        try:
            self._is_updating = True
            # Wrap in a rendering pause context to ensure the Vispy scenegraph 
            # is stable while we modify the 'Rings Years' layer.
            with self._pause_rendering():
                self._do_update_rings_years_layer()
        except Exception:
            # Silent failure for visual feedback layer to avoid crashing the main UI
            # if a race condition still occurs during the update.
            pass
        finally:
            self._is_updating = False

    def _do_update_rings_years_layer(self) -> None:
        """Actual implementation of Rings Years update."""
        if not hasattr(self, "_viewer") or self._viewer is None:
            return

        # Determine the source of geometry data
        source_layer = None
        if "Rings Modification" in self._viewer.layers:
            source_layer = self._viewer.layers["Rings Modification"]
        else:
            source_layer = self._input_layer

        if source_layer is None:
            valid_layers = self._get_valid_layers()
            if valid_layers:
                source_layer = valid_layers[0]

        if source_layer is None:
            if "Rings Years" in self._viewer.layers:
                self._deferred_remove_layer("Rings Years")
            return

        try:
            df = self._get_rings_data(source_layer)
            if df.empty:
                if "Rings Years" in self._viewer.layers:
                    self._deferred_remove_layer("Rings Years")
                return

            if "RBXY" not in df.columns:
                if "Rings Years" in self._viewer.layers:
                    self._deferred_remove_layer("Rings Years")
                return

            # Placement logic for labels
            scale = source_layer.scale if hasattr(source_layer, "scale") else [1.0, 1.0]
            sx = float(scale[1])
            x_left = 10.0 / sx

            y_on_left = []
            for coords in df["RBXY"].tolist():
                try:
                    y = interpolate_row_at_col(coords, x_left)
                    y_on_left.append(y)
                except Exception:
                    y_on_left.append(0.0)

            centers_r = []
            for i in range(len(y_on_left)):
                upper = y_on_left[i - 1] if i > 0 else 0.0
                centers_r.append(0.5 * (upper + y_on_left[i]))

            years = [str(int(y)) for y in df["YEAR"].tolist()]

            # The geometry source may be the "Rings Modification" Shapes layer,
            # whose .data is a list of paths and therefore has no .shape.
            # Fall back to the rings (or scan) raster layer for the image height.
            raster_layer = self._input_layer or self._scan_layer
            if raster_layer is not None:
                h = int(raster_layer.data.shape[0])
                centers_r = [max(0, min(h - 1, r)) for r in centers_r]
            else:
                centers_r = [max(0, r) for r in centers_r]

            points_rc = np.column_stack([
                np.array(centers_r, dtype=float),
                np.full(len(df), x_left, dtype=float),
            ])
        except Exception:
            self._years_update_timer.start(500)
            return

        # Check if we can update in-place to avoid flickering
        if "Rings Years" in self._viewer.layers:
            years_layer = self._viewer.layers["Rings Years"]
            # Only update in-place if the number of points is the same
            if len(years_layer.data) == len(points_rc):
                years_layer.data = points_rc
                years_layer.features = {"YEAR": years}
                years_layer.scale = scale
                
                # Refresh text properties
                if hasattr(years_layer, "text"):
                    years_layer.text.visible = True
                    try:
                        years_layer.text.refresh(years_layer.features)
                    except TypeError:
                        years_layer.text.refresh()
                years_layer.refresh()
                return

        # Fallback: remove and recreate the layer if in-place update is not possible.
        # The new layer would become the active one: the layer worked on (e.g.
        # the rings or their vertex mirror) is made active again.
        active = self._viewer.layers.selection.active
        if "Rings Years" in self._viewer.layers:
            self._viewer.layers.remove("Rings Years")

        # Defer the addition to ensure it happens in a clean event cycle
        def _add_years_layer():
            try:
                if "Rings Years" in self._viewer.layers:
                    return

                self._viewer.add_points(
                    points_rc,
                    name="Rings Years",
                    size=1,
                    opacity=1.0,
                    border_width=0,
                    face_color=[0, 0, 0, 0],
                    border_color=[0, 0, 0, 0],
                    scale=scale,
                    features={"YEAR": years},
                    text={
                        "string": "{YEAR}",
                        "anchor": "upper_left",
                        "translation": [0, 0],
                        "size": 14,
                        "color": "black",
                        "blending": "translucent",
                        "visible": True,
                    },
                )

                years_layer = self._viewer.layers["Rings Years"]
                years_layer.editable = False
                years_layer.visible = True

                # Position years layer: top-most, but below editing layers if they exist
                layers = self._viewer.layers
                try:
                    years_index = layers.index(years_layer)
                    target_idx = len(layers) - 1

                    editing_layers = ["Rings Modification"]
                    for layer_name in editing_layers:
                        if layer_name in layers:
                            # If an editing layer exists, position years just below it
                            target_idx = layers.index(layer_name) - 1
                            break

                    if years_index != target_idx and target_idx >= 0:
                        layers.move(years_index, target_idx)
                except (ValueError, IndexError):
                    pass

                years_layer.refresh()
                if active is not None and active in layers:
                    layers.selection.active = active
            except Exception:
                pass

        QTimer.singleShot(50, _add_years_layer)
