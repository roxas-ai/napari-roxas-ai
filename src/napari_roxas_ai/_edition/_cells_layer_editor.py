import sys
from collections import defaultdict, deque
from contextlib import contextmanager
from typing import TYPE_CHECKING, ContextManager, Optional

import cv2
import napari.layers
import numpy as np
import pandas as pd
from magicgui.widgets import (
    CheckBox,
    ComboBox,
    Container,
    PushButton,
)
from napari.components._viewer_mouse_bindings import dims_scroll
from napari.layers.base._base_constants import ActionType
from napari.utils.notifications import show_info, show_warning
from PIL import Image
from qtpy.QtCore import QTimer
from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._job_runner import JobButton, JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._napari_patches import (
    apply_shapes_patches,
    disable_view_culling,
    enable_view_culling,
)
from napari_roxas_ai._saving import start_saving
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present

from ._operations import vectorize_cells

# Faster Shapes editing for large cell layers (napari internals, version-guarded)
apply_shapes_patches()

if TYPE_CHECKING:
    import napari

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

settings = SettingsManager()

# Maximum number of edits kept in the undo history (older edits are dropped)
UNDO_HISTORY_LIMIT = 50

# Maximum brush size (in pixels) in raster editing mode
MAX_BRUSH_SIZE = 100
# Keyboard modifier for the brush size (mouse wheel) and tool switch (double-click)
# shortcuts: the CTRL key, which Qt reports as "Meta" on macOS ("Control" is Cmd there)
BRUSH_SHORTCUT_MODIFIER = "Meta" if sys.platform == "darwin" else "Control"


def fill_cells_holes(cells_raster: np.ndarray) -> np.ndarray:
    """
    Fill internal holes of the cells in a binary cells raster.

    Uses the same approach as the measurements (``SampleMeasurer``): external
    contours only (``cv2.RETR_EXTERNAL``) drawn filled, so a cell edited into a
    donut-like shape is displayed exactly as it is measured. Existing cell
    pixels keep their value, hole pixels are set to 1, the dtype is preserved.
    """
    contours, _ = cv2.findContours(
        (cells_raster > 0).astype("uint8"),
        cv2.RETR_EXTERNAL,
        cv2.CHAIN_APPROX_SIMPLE,
    )
    filled = np.zeros(cells_raster.shape, dtype="uint8")
    if contours:
        cv2.drawContours(filled, contours, -1, 1, thickness=cv2.FILLED)

    result = cells_raster.copy()
    result[(filled > 0) & (cells_raster == 0)] = 1
    return result


class CellsLayerEditorWidget(Container):
    @property
    def _input_layer(self) -> Optional["napari.layers.Labels"]:
        """Get the single valid cells layer currently in the viewer."""
        valid_layers = self._get_valid_layers()
        return valid_layers[0] if valid_layers else None

    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__(labels=False)
        self._viewer = viewer
        prevent_duplicate_dock_if_already_present(self, viewer, "5 - Edit cells")
        self.settings = SettingsManager()

        # Stores visibility of .rings and Rings Year layers before editing to restore them later
        self._layer_visibility_states = {}

        # True while an edit session ("Cells Modification" layer) is open
        self._is_editing = False
        self._is_updating = False

        # --- UNDO STATE ---
        # Snapshots of the vector "Cells Modification" layer taken before each completed edit
        # (in raster mode, the undo history of the labels layer itself is used)
        self._undo_stack = deque(maxlen=UNDO_HISTORY_LIMIT)
        # Snapshot of the current (last committed) state of the vector edit layer
        self._undo_current = None
        # Suppresses snapshot recording during programmatic modifications
        self._undo_recording_paused = False

        # Unrounded brush size, so that small (trackpad) wheel steps accumulate
        self._brush_size_target = None
        # Whether napari's dims slider scrolling is disabled for the raster edit session
        self._dims_scroll_disabled = False

        # --- LASSO SELECTION UI ---
        self._lasso_selection_checkbox = CheckBox(
            label="Lasso Select",
            value=False,
            visible=False,
        )
        self._lasso_selection_checkbox.changed.connect(
            lambda val: self._toggle_lasso_selection_mode(val)
        )

        self._delete_lasso_cells_button = PushButton(
            text="Delete Selected Cells",
            visible=False,
        )
        self._delete_lasso_cells_button.changed.connect(
            self._execute_lasso_deletion
        )

        # Horizontal row for lasso selection controls
        self._lasso_container = Container(
            widgets=[
                self._lasso_selection_checkbox,
                self._delete_lasso_cells_button,
            ],
            layout="horizontal",
            labels=False,
            visible=False,
        )
        self._lasso_container.visible = False

        if hasattr(self._lasso_container.native, "layout"):
            layout = self._lasso_container.native.layout()
            if layout is not None:
                layout.setContentsMargins(0, 0, 0, 0)
                layout.setSpacing(10)

        # Create a button to create the cells working layer (shows the
        # progress of the vectorization in vector mode)
        self._edit_cells_geometries_button = JobButton(
            text="Edit Cells",
            start=self._edit_cells_geometries,
            cancellable=False,
        )

        # Create an edition mode combo box
        self._edition_mode_combo = ComboBox(
            label="Editing Mode",
            choices=["Vector", "Raster"],
            value="Vector",
        )
        self._edition_mode_row = Container(
            widgets=[self._edition_mode_combo],
            layout="horizontal",
            labels=True,
        )
        if hasattr(self._edition_mode_row.native, "layout"):
            layout = self._edition_mode_row.native.layout()
            if layout is not None:
                layout.setContentsMargins(0, 0, 0, 0)

        # Create a button to save all layers (shows the save's progress)
        self._save_all_layers_button = JobButton(
            text="Save All Layers", start=self._save_all_layers
        )

        # Create a button to cancel the changes
        self._cancel_cells_geometries_button = PushButton(
            text="Cancel Cell Changes", visible=False
        )
        self._cancel_cells_geometries_button.changed.connect(
            self._cancel_cells_geometries
        )

        # Create a button to apply the changes
        self._apply_cells_geometries_button = PushButton(
            text="Apply Cell Changes", visible=False
        )
        self._apply_cells_geometries_button.changed.connect(
            self._apply_cells_geometries
        )

        # Create a button to undo the last change of the edit session
        self._undo_button = PushButton(
            text="Undo Last Change", visible=False
        )
        self._undo_button.changed.connect(self._undo_last_change)

        # Append the widgets to the container
        self.extend(
            [
                self._lasso_container,
                self._edit_cells_geometries_button,
                self._edition_mode_row,
                self._save_all_layers_button,
                self._cancel_cells_geometries_button,
                self._apply_cells_geometries_button,
                self._undo_button,
            ]
        )

        self._viewer.layers.events.inserted.connect(self._update_edit_button_state)
        self._viewer.layers.events.removed.connect(self._update_edit_button_state)
        self._viewer.layers.events.removed.connect(self._on_layer_removed)
        self._update_edit_button_state()

    # NOTE: this sets the private attribute `canvas._pause_scene_graph` of napari
    # 0.7.1 (pinned in pyproject.toml). Re-check it when upgrading napari: if the
    # attribute disappears, the pause silently becomes a no-op.
    # `viewer.layers.batched_update()` (public API) was tried instead, but it
    # crashed (OpenGL access violation) on the second Apply on a Windows machine.
    @contextmanager
    def _pause_rendering(self) -> ContextManager[None]:
        """Context manager to pause Vispy rendering during layer additions/removals."""
        canvas = None
        try:
            qt_viewer = getattr(self._viewer.window, "_qt_viewer", None)
            if qt_viewer is None and hasattr(self._viewer.window, "_qt_window"):
                qt_viewer = getattr(
                    self._viewer.window._qt_window, "_qt_viewer", None
                )

            if (
                qt_viewer is not None
                and hasattr(qt_viewer, "canvas")
                and qt_viewer.canvas is not None
            ):
                canvas = qt_viewer.canvas
                canvas._pause_scene_graph = True
            yield
        finally:
            if canvas is not None:
                canvas._pause_scene_graph = False
                if hasattr(canvas, "update"):
                    canvas.update()
                elif hasattr(canvas, "native") and hasattr(canvas.native, "update"):
                    canvas.native.update()

    def _on_layer_removed(self, event) -> None:
        """Cancel the edit session when its input or working layer is removed."""
        if (
            self._is_editing
            and not self._is_updating
            and (
                event.value is self.input_layer
                or event.value.name == "Cells Modification"
            )
        ):
            # Deferred: removing layers while napari is still removing the
            # selected ones makes napari fail on the already removed layers
            QTimer.singleShot(0, self._cancel_if_editing)

    def _cancel_if_editing(self) -> None:
        if self._is_editing:
            self._cancel_cells_geometries()

    def _update_edit_button_state(self, *args) -> None:
        """Update the enabled state and tooltip of the Edit Cells button."""
        if "Cells Modification" in self._viewer.layers:
            return
        if "Rings Modification" in self._viewer.layers:
            self._edit_cells_geometries_button.enabled = False
            self._edit_cells_geometries_button.tooltip = (
                "Please apply or cancel active ring edits before editing cells."
            )
        else:
            self._edit_cells_geometries_button.enabled = True
            self._edit_cells_geometries_button.tooltip = None

    def _get_valid_layers(self, widget=None):
        """Get layers that are both Labels type and match the cells file extension."""
        cells_extension = settings.get("file_extensions.cells_file_extension")[
            0
        ]
        valid_layers = []

        for layer in self._viewer.layers:
            if isinstance(layer, napari.layers.Labels) and layer.name.endswith(
                cells_extension
            ):
                valid_layers.append(layer)

        return valid_layers

    def _deferred_remove_layer(self, name: str) -> None:
        """Safely remove a layer by name in the next event loop iteration."""
        def _rm():
            if name in self._viewer.layers:
                try:
                    self._viewer.layers[name].visible = False
                    self._viewer.layers.remove(name)
                except Exception:
                    pass

        QTimer.singleShot(50, _rm)

    def _toggle_lasso_selection_mode(self, enabled: bool) -> None:
        """
        Toggle the lasso selection mode.
        When enabled, a temporary yellow shapes layer is created to allow users
        to draw polygons defining areas for cell deletion.
        """
        self._delete_lasso_cells_button.visible = enabled
        self._delete_lasso_cells_button.enabled = True

        if enabled:
            scale = [1.0, 1.0]
            try:
                if "Cells Modification" in self._viewer.layers:
                    scale = self._viewer.layers["Cells Modification"].scale
                elif self._input_layer is not None:
                    scale = self._input_layer.scale
            except Exception:
                pass

            if "Lasso Selection" not in self._viewer.layers:
                self._viewer.add_shapes(
                    name="Lasso Selection",
                    shape_type="polygon",
                    edge_color="yellow",
                    face_color=[1, 1, 0, 0.3],
                    edge_width=5,
                    scale=scale,
                )

            if "Lasso Selection" in self._viewer.layers:
                lasso_layer = self._viewer.layers["Lasso Selection"]
                self._viewer.layers.selection.active = lasso_layer
                lasso_layer.mode = "add_polygon_lasso"

            self._delete_lasso_cells_button.visible = True
            show_info("Lasso Mode: Draw polygons and click 'Delete Selected Cells' (or press 'Delete' / 'Backspace')")
        else:
            if "Lasso Selection" in self._viewer.layers:
                self._deferred_remove_layer("Lasso Selection")

            if "Cells Modification" in self._viewer.layers:
                try:
                    edit_layer = self._viewer.layers["Cells Modification"]
                    if isinstance(edit_layer, napari.layers.Shapes):
                        if hasattr(edit_layer, "_mouse_drag_gen"):
                            edit_layer._mouse_drag_gen.clear()
                        edit_layer.selected_data = set()
                        edit_layer._selected_vertex = None
                        edit_layer._value = (None, None)
                        edit_layer._is_moving = False
                        edit_layer._drag_box = None
                        edit_layer.mode = "direct"
                    self._viewer.layers.selection.active = edit_layer
                except (ValueError, KeyError, IndexError):
                    pass
            self._delete_lasso_cells_button.visible = False

        # Bind the Delete key (and Backspace for macOS) to our custom handler
        def _delete_selected(viewer):
            if not self._cancel_cells_geometries_button.visible:
                return

            if self._lasso_selection_checkbox.value:
                if "Lasso Selection" in self._viewer.layers:
                    self._viewer.layers["Lasso Selection"].selected_data = set()
                self._execute_lasso_deletion()
                return

        self._viewer.bind_key("Delete", _delete_selected, overwrite=True)
        self._viewer.bind_key("Backspace", _delete_selected, overwrite=True)

    def _execute_lasso_deletion(self) -> None:
        """
        Deletes any cells in 'Cells Modification' that have at least one vertex
        inside or on the boundary of any lasso polygon.
        """
        if not self._lasso_selection_checkbox.value:
            return

        self._delete_lasso_cells_button.enabled = False

        if "Lasso Selection" not in self._viewer.layers:
            return

        lasso_layer = self._viewer.layers["Lasso Selection"]
        if len(lasso_layer.data) == 0:
            show_info("No lasso polygon drawn")
            self._lasso_selection_checkbox.value = False
            return

        if "Cells Modification" not in self._viewer.layers:
            return

        edit_layer = self._viewer.layers["Cells Modification"]
        if not isinstance(edit_layer, napari.layers.Shapes):
            return

        try:
            lasso_shapes = [
                shape for shape in lasso_layer.data if len(shape) >= 3
            ]

            if not lasso_shapes:
                show_info("No valid lasso polygons found")
                return

            cell_shapes = edit_layer.data
            if not cell_shapes:
                return

            # Compute bounding box of all lasso polygons (coordinates in (row, col) / (y, x))
            all_lasso_pts = np.concatenate(lasso_shapes, axis=0)
            min_r = int(np.floor(np.min(all_lasso_pts[:, 0]))) - 1
            max_r = int(np.ceil(np.max(all_lasso_pts[:, 0]))) + 1
            min_c = int(np.floor(np.min(all_lasso_pts[:, 1]))) - 1
            max_c = int(np.ceil(np.max(all_lasso_pts[:, 1]))) + 1

            height = max_r - min_r + 1
            width = max_c - min_c + 1

            # Rasterize each lasso polygon into the local bounding box binary mask.
            # cv2.drawContours/fillPoly expects (x, y) = (col, row).
            # Each polygon is filled individually so overlapping lassos union (OR operation)
            # rather than toggling via even-odd rule.
            mask = np.zeros((height, width), dtype=np.uint8)
            lasso_cv_contours = [
                np.round(
                    np.column_stack((poly[:, 1] - min_c, poly[:, 0] - min_r))
                ).astype(np.int32)
                for poly in lasso_shapes
            ]
            for poly_cnt in lasso_cv_contours:
                cv2.fillPoly(mask, [poly_cnt], 1)
                cv2.drawContours(mask, [poly_cnt], -1, 1, 1)

            remaining_shapes = []
            deleted_count = 0

            for cell_shape in cell_shapes:
                # cell_shape is an Nx2 array of (row, col) vertices
                v_rows = np.round(cell_shape[:, 0]).astype(int) - min_r
                v_cols = np.round(cell_shape[:, 1]).astype(int) - min_c

                # Check which vertices fall within the mask bounding box
                in_bounds = (
                    (v_rows >= 0)
                    & (v_rows < height)
                    & (v_cols >= 0)
                    & (v_cols < width)
                )

                if np.any(in_bounds):
                    valid_rows = v_rows[in_bounds]
                    valid_cols = v_cols[in_bounds]
                    if np.any(mask[valid_rows, valid_cols] > 0):
                        deleted_count += 1
                        continue

                remaining_shapes.append(cell_shape)

            if hasattr(edit_layer, "_mouse_drag_gen"):
                edit_layer._mouse_drag_gen.clear()
            edit_layer.selected_data = set()
            edit_layer._selected_vertex = None
            edit_layer._value = (None, None)
            edit_layer._is_moving = False
            edit_layer._drag_box = None
            edit_layer.data = remaining_shapes
            edit_layer.refresh()
            if deleted_count > 0:
                show_info(f"Deleted {deleted_count} cell(s)")
            else:
                show_info("No cells touched or included in the lasso area")

            # Clear the lasso polygons
            lasso_layer.data = []
        except Exception as e:
            show_info(f"Error during cell deletion: {str(e)}")
        finally:
            self._lasso_selection_checkbox.value = False
            if self._edition_mode == "Vector":
                self._lasso_container.visible = True

    # --- UNDO ---

    def _get_edit_layer(self) -> Optional["napari.layers.Layer"]:
        """Get the 'Cells Modification' layer of the current edit session."""
        if "Cells Modification" in self._viewer.layers:
            return self._viewer.layers["Cells Modification"]
        return None

    @staticmethod
    def _snapshot_edit_layer(layer: "napari.layers.Shapes") -> dict:
        """Capture everything needed to restore the vector edit layer to its current state."""
        return {
            "data": [np.array(d, copy=True) for d in layer.data],
            "shape_type": list(layer.shape_type),
        }

    @staticmethod
    def _snapshots_equal(a: dict, b: dict) -> bool:
        """Compare the geometries of two snapshots."""
        if len(a["data"]) != len(b["data"]):
            return False
        return all(
            np.array_equal(da, db) for da, db in zip(a["data"], b["data"])
        )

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
        """Store the last committed state if the vector edit layer has changed since."""
        layer = self._get_edit_layer()
        if not isinstance(layer, napari.layers.Shapes) or self._undo_current is None:
            return
        new_snapshot = self._snapshot_edit_layer(layer)
        if not self._snapshots_equal(new_snapshot, self._undo_current):
            self._undo_stack.append(self._undo_current)
        self._undo_current = new_snapshot
        self._update_undo_button_state()

    def _on_edit_layer_data_change(self, event=None) -> None:
        """Record an undo step once a user edit of the vector edit layer is completed."""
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

    def _update_undo_button_state(self, event=None) -> None:
        """Enable the undo button only if there is something to undo."""
        layer = self._get_edit_layer()
        if isinstance(layer, napari.layers.Labels):
            can_undo = bool(layer._undo_history)
        else:
            can_undo = layer is not None and bool(self._undo_stack)
        self._undo_button.enabled = can_undo
        # Lets the unsaved changes guard know whether the session has edits
        if layer is not None:
            layer.metadata["_is_dirty"] = can_undo

    def _undo_last_change(self) -> None:
        """Restore the edit layer to the state before the last change."""
        layer = self._get_edit_layer()
        if layer is None:
            show_info("Nothing to undo")
            return

        if isinstance(layer, napari.layers.Labels):
            # Raster mode: use the paint history of the labels layer
            if not layer._undo_history:
                show_info("Nothing to undo")
                return
            layer.undo()
            self._update_undo_button_state()
            return

        if not self._undo_stack:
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
            layer.refresh()
        finally:
            self._undo_recording_paused = False

        self._undo_current = snapshot
        self._update_undo_button_state()

    # --- RASTER EDITING SHORTCUTS ---

    @staticmethod
    def _has_brush_shortcut_modifier(event) -> bool:
        """Check whether the CTRL key is held during a mouse event."""
        return BRUSH_SHORTCUT_MODIFIER in event.modifiers

    def _setup_raster_shortcuts(self, layer: "napari.layers.Labels") -> None:
        """
        Add the raster editing shortcuts to the labels edit layer:
        - CTRL+mouse wheel: adjust the brush size (up to MAX_BRUSH_SIZE pixels)
        - CTRL+double-click: toggle between the eraser and the brush tool
        """
        self._brush_size_target = None

        # CTRL+clicks are reserved for the shortcuts: they must not paint or erase,
        # otherwise the first click of a CTRL+double-click would erase a brush spot.
        def _wrap_draw(draw):
            def _draw_without_shortcut_modifier(layer, event):
                if self._has_brush_shortcut_modifier(event):
                    return
                yield from draw(layer, event)

            return _draw_without_shortcut_modifier

        layer._drag_modes = {
            mode: (
                _wrap_draw(callback) if mode in ("paint", "erase") else callback
            )
            for mode, callback in layer._drag_modes.items()
        }

        layer.mouse_wheel_callbacks.append(self._on_raster_mouse_wheel)
        # napari scrolls the dims slider on "Control"+wheel (CTRL on Windows/Linux):
        # for 2D data this only triggers a costly reslicing of all layers on every
        # wheel step, so it is disabled during the raster edit session
        if dims_scroll in self._viewer.mouse_wheel_callbacks:
            self._viewer.mouse_wheel_callbacks.remove(dims_scroll)
            self._dims_scroll_disabled = True
        layer.mouse_double_click_callbacks.append(
            self._on_raster_double_click
        )

        # Allow brush sizes up to MAX_BRUSH_SIZE in the layer controls slider
        try:
            controls = self._viewer.window._qt_viewer.controls.widgets[layer]
            controls._brush_size_slider_control.brush_size_slider.setMaximum(
                MAX_BRUSH_SIZE
            )
        except (AttributeError, KeyError):
            pass

    def _restore_dims_scroll(self) -> None:
        """Restore napari's dims slider scrolling after the raster edit session."""
        if self._dims_scroll_disabled:
            if dims_scroll not in self._viewer.mouse_wheel_callbacks:
                self._viewer.mouse_wheel_callbacks.append(dims_scroll)
            self._dims_scroll_disabled = False

    def _on_raster_mouse_wheel(self, layer, event) -> None:
        """Adjust the brush size with CTRL+mouse wheel while painting or erasing."""
        if layer.mode not in ("paint", "erase"):
            return
        if not self._has_brush_shortcut_modifier(event):
            return

        delta = event.delta[1] if event.delta[1] else event.delta[0]
        if not delta:
            return

        # Resync with the slider if the brush size was changed elsewhere
        if (
            self._brush_size_target is None
            or round(self._brush_size_target) != layer.brush_size
        ):
            self._brush_size_target = float(layer.brush_size)

        # Proportional steps: fine control for small brushes, fast for large ones
        step = max(1.0, 0.15 * self._brush_size_target)
        self._brush_size_target = float(
            np.clip(self._brush_size_target + delta * step, 1, MAX_BRUSH_SIZE)
        )
        layer.brush_size = round(self._brush_size_target)
        event.handled = True

    def _on_raster_double_click(self, layer, event) -> None:
        """Toggle between the eraser and the brush tool with CTRL+double-click."""
        if not self._has_brush_shortcut_modifier(event):
            return
        if layer.mode == "erase":
            layer.mode = "paint"
            event.handled = True
        elif layer.mode == "paint":
            layer.mode = "erase"
            event.handled = True

    def _restore_original_visibility(self) -> None:
        """
        Restore the original visibility state of layers that were hidden during editing.
        """
        try:
            for layer_name, visible in self._layer_visibility_states.items():
                if layer_name in self._viewer.layers:
                    self._viewer.layers[layer_name].visible = visible
            self._layer_visibility_states = {}
        except Exception:
            pass

    def _save_all_layers(self) -> JobHandle | None:
        """Save the unsaved layers; editing is locked meanwhile."""
        handle = start_saving(self._viewer.layers, only_unsaved=True)
        if handle is None:
            return None  # nothing to save (reported to the user)

        controls = (
            self._edit_cells_geometries_button,
            self._edition_mode_combo,
            self._edition_mode_row,
        )
        for control in controls:
            control.enabled = False

        def restore(_handle) -> None:
            for control in controls:
                control.enabled = True
            self._update_edit_button_state()

        handle.connect(on_finished=restore)
        return handle

    def _edit_cells_geometries(self) -> JobHandle | None:
        """
        Start editing, when in vector mode, returns a JobHandle
        """
        if "Rings Modification" in self._viewer.layers:
            show_warning("Please apply or cancel active ring edits before editing cells.")
            return

        # Get the selected input layer
        input_layer = self._input_layer
        if not input_layer:
            QMessageBox.warning(None, "Error", "No cells layer found in the viewer")
            return

        # --- LAYER VISIBILITY MANAGEMENT ---
        # Hide .rings, Rings Year, and .cwt_circles layers to reduce clutter during cell editing.
        # Store their original visibility state to restore it when editing is finished.
        self._layer_visibility_states = {}
        for layer in self._viewer.layers:
            if (
                layer.name.endswith(".rings")
                or layer.name.startswith("Rings Year")
                or layer.name.endswith(".cwt_circles")
            ):
                self._layer_visibility_states[layer.name] = layer.visible
                layer.visible = False

        self._edition_mode = self._edition_mode_combo.value
        self.input_layer = input_layer

        sample_name = self.input_layer.metadata.get("sample_name")
        sample_stem_path = self.input_layer.metadata.get("sample_stem_path")

        if self._edition_mode == "Raster":
            # Update button visibility
            self._edition_mode_combo.visible = False
            self._edition_mode_row.visible = False
            self._edit_cells_geometries_button.visible = False
            self._save_all_layers_button.visible = False
            self._cancel_cells_geometries_button.visible = True
            self._apply_cells_geometries_button.visible = True
            self._lasso_container.visible = False

            colormap = defaultdict(lambda: [0, 0, 0, 0])
            colormap[1] = self.settings.get("vectorization.cells_face_color")

            # Create working layer with a copy - original layer stays untouched
            work_layer = self._viewer.add_labels(
                self.input_layer.data.copy(),
                name="Cells Modification",
                scale=self.input_layer.scale,
                colormap=colormap,
                metadata={
                    "sample_name": sample_name,
                    "sample_stem_path": sample_stem_path,
                },
            )
            if sample_name is not None:
                work_layer.metadata["sample_name"] = sample_name
            if sample_stem_path is not None:
                work_layer.metadata["sample_stem_path"] = sample_stem_path

            self._setup_raster_shortcuts(work_layer)
            self._is_editing = True

            # Track the edit session history for undo (button and Ctrl/Cmd+Z)
            self._reset_undo_history()
            work_layer.events.paint.connect(self._update_undo_button_state)
            work_layer.bind_key(
                "Control-Z", lambda _layer: self._undo_last_change(), overwrite=True
            )
            self._undo_button.visible = True
            self._update_undo_button_state()

        elif self._edition_mode == "Vector":
            # Disable controls while the cells are vectorized
            controls = (
                self._edit_cells_geometries_button,
                self._edition_mode_combo,
                self._edition_mode_row,
                self._save_all_layers_button,
            )
            for control in controls:
                control.enabled = False

            tolerance = float(settings.get("vectorization.cells_tolerance") or 0)

            def _on_vectorization_finished(cells_polygons):
                work_layer = napari.layers.Shapes(
                    cells_polygons,
                    shape_type="polygon",
                    face_color=settings.get("vectorization.cells_face_color"),
                    edge_color=settings.get("vectorization.cells_edge_color"),
                    edge_width=settings.get("vectorization.cells_edge_width"),
                    opacity=1,
                    name="Cells Modification",
                    scale=self.input_layer.scale,
                    ndim=2,
                    metadata={
                        "sample_name": sample_name,
                        "sample_stem_path": sample_stem_path,
                    },
                )
                self._viewer.add_layer(work_layer)
                # Only the cells near the view are drawn and uploaded
                enable_view_culling(work_layer)
                self._is_editing = True
                if sample_name is not None:
                    work_layer.metadata["sample_name"] = sample_name
                if sample_stem_path is not None:
                    work_layer.metadata["sample_stem_path"] = sample_stem_path

                # Update button visibility for vector editing
                self._edition_mode_combo.visible = False
                self._edition_mode_row.visible = False
                self._edit_cells_geometries_button.visible = False
                self._save_all_layers_button.visible = False
                self._cancel_cells_geometries_button.visible = True
                self._apply_cells_geometries_button.visible = True

                self._lasso_container.visible = True
                self._lasso_selection_checkbox.visible = True
                self._lasso_selection_checkbox.value = False
                self._delete_lasso_cells_button.visible = False

                # Track the edit session history for undo (button and Ctrl/Cmd+Z)
                self._reset_undo_history(work_layer)
                work_layer.events.data.connect(self._on_edit_layer_data_change)
                work_layer.bind_key(
                    "Control-Z",
                    lambda _layer: self._undo_last_change(),
                    overwrite=True,
                )
                self._undo_button.visible = True
                self._update_undo_button_state()

            def _on_vectorization_errored(_error):
                # The error itself is shown by the runner
                self._restore_original_visibility()

            def _restore_controls(_handle):
                for control in controls:
                    control.enabled = True

            return get_runner().submit(
                Job(
                    "Vectorization",
                    vectorize_cells,
                    args=(self.input_layer.data, tolerance),
                    tags={JobTag.VECTORIZATION},
                ),
                on_result=_on_vectorization_finished,
                on_error=_on_vectorization_errored,
                on_finished=_restore_controls,
            )

        else:
            QMessageBox.warning(None, "Error", "Unknown edition mode selected")
            return

    def _cancel_cells_geometries(self) -> None:
        """Cancel the changes made to the input layer."""
        if self._is_updating:
            return
        self._is_updating = True
        try:
            # Ended first, so removing the working layer below does not re-trigger
            self._is_editing = False
            if self._lasso_selection_checkbox.value:
                self._lasso_selection_checkbox.value = False

            self._lasso_container.visible = False
            self._delete_lasso_cells_button.visible = False

            with self._pause_rendering():
                if "Lasso Selection" in self._viewer.layers:
                    self._viewer.layers["Lasso Selection"].visible = False
                    self._viewer.layers.remove("Lasso Selection")

                # Remove the working layer - original layer was never modified
                if "Cells Modification" in self._viewer.layers:
                    work_layer = self._viewer.layers["Cells Modification"]
                    disable_view_culling(work_layer)
                    work_layer.visible = False
                    self._viewer.layers.remove("Cells Modification")
                self._reset_undo_history()

            # Reset the button visibility
            self._edition_mode_combo.visible = True
            self._edition_mode_row.visible = True
            self._edit_cells_geometries_button.visible = True
            self._save_all_layers_button.visible = True
            self._cancel_cells_geometries_button.visible = False
            self._apply_cells_geometries_button.visible = False
            self._undo_button.visible = False

            self._restore_dims_scroll()
            self._restore_original_visibility()

            # Show confirmation message
            show_info("Cell changes cancelled")
        finally:
            self._is_updating = False

    def _apply_cells_geometries(self) -> None:
        """Apply the changes to the input layer."""
        if self._is_updating:
            return
        self._is_updating = True
        try:
            # Ended first, so removing the working layer below does not cancel
            self._is_editing = False
            if self._lasso_selection_checkbox.value:
                self._lasso_selection_checkbox.value = False

            self._lasso_container.visible = False
            self._delete_lasso_cells_button.visible = False

            if "Cells Modification" not in self._viewer.layers:
                return

            work_layer = self._viewer.layers["Cells Modification"]

            if getattr(self, "_edition_mode", None) == "Raster":
                new_cells_raster = work_layer.data
                disable_view_culling(work_layer)
                work_layer.visible = False

                with self._pause_rendering():
                    self._viewer.layers.remove("Cells Modification")

                    if "Lasso Selection" in self._viewer.layers:
                        self._viewer.layers["Lasso Selection"].visible = False
                        self._viewer.layers.remove("Lasso Selection")

                    # Fill holes inside edited cells so the displayed cells match the
                    # measurements, which fill cell interiors from their external contours.
                    new_cells_raster = fill_cells_holes(new_cells_raster)

                    self._reset_undo_history()

                    # Remove any cwt_circles layers from viewer since cell shapes changed
                    cwt_layers = [
                        l for l in self._viewer.layers if l.name.endswith(".cwt_circles")
                    ]
                    for cwt_l in cwt_layers:
                        cwt_l.visible = False
                        self._viewer.layers.remove(cwt_l)
                        if cwt_l.name in self._layer_visibility_states:
                            del self._layer_visibility_states[cwt_l.name]

                    # Update the cells layer with the new geometries
                    self.input_layer.data = new_cells_raster
                    self.input_layer.features = pd.DataFrame()
                    self.input_layer.metadata["_is_dirty"] = True

            elif getattr(self, "_edition_mode", None) == "Vector":
                # Recover new shapes data from the viewer
                new_cells_shapes = work_layer.data
                new_cells_shapes = [
                    shape[:, ::-1].round().astype("int")
                    for shape in new_cells_shapes
                ]
                disable_view_culling(work_layer)
                work_layer.visible = False

                with self._pause_rendering():
                    self._viewer.layers.remove("Cells Modification")

                    if "Lasso Selection" in self._viewer.layers:
                        self._viewer.layers["Lasso Selection"].visible = False
                        self._viewer.layers.remove("Lasso Selection")

                    # Rasterize the new shapes. Each polygon is filled individually so
                    # overlapping polygons are combined (OR) instead of being toggled
                    # by the even-odd rule (XOR) of filling all contours at once.
                    new_cells_raster = np.zeros_like(self.input_layer.data).astype(
                        "uint8"
                    )
                    for shape in new_cells_shapes:
                        cv2.drawContours(new_cells_raster, [shape], -1, 1, -1)

                    # Fill holes inside edited cells so the displayed cells match the
                    # measurements, which fill cell interiors from their external contours.
                    new_cells_raster = fill_cells_holes(new_cells_raster)

                    self._reset_undo_history()

                    # Remove any cwt_circles layers from viewer since cell shapes changed
                    cwt_layers = [
                        l for l in self._viewer.layers if l.name.endswith(".cwt_circles")
                    ]
                    for cwt_l in cwt_layers:
                        cwt_l.visible = False
                        self._viewer.layers.remove(cwt_l)
                        if cwt_l.name in self._layer_visibility_states:
                            del self._layer_visibility_states[cwt_l.name]

                    # Update the cells layer with the new geometries
                    self.input_layer.data = new_cells_raster
                    self.input_layer.features = pd.DataFrame()
                    self.input_layer.metadata["_is_dirty"] = True

            # Reset the button visibility
            self._edition_mode_combo.visible = True
            self._edition_mode_row.visible = True
            self._edit_cells_geometries_button.visible = True
            self._save_all_layers_button.visible = True
            self._cancel_cells_geometries_button.visible = False
            self._apply_cells_geometries_button.visible = False
            self._undo_button.visible = False

            self._restore_dims_scroll()
            self._restore_original_visibility()

            # Show confirmation message
            show_info("Cells shapes successfully updated")
        finally:
            self._is_updating = False
