import sys
from collections import defaultdict, deque
from typing import TYPE_CHECKING, Optional

import cv2
import napari.layers
import numpy as np
import pandas as pd
from magicgui.widgets import (
    Container,
    PushButton,
    RadioButtons,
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
    enable_view_culling,
)
from napari_roxas_ai._saving import start_saving
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present

from ._operations import vectorize_cells
from ._tools import (
    VECTOR,
    EditToolsPanel,
    LassoSelectTool,
    LineSelectTool,
    SelectionOutline,
)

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
        # The outline of the lasso/line select tools (vector edit session)
        self._selection_outline = None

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

        # Create a button to create the cells working layer (shows the
        # progress of the vectorization in vector mode)
        self._edit_cells_geometries_button = JobButton(
            text="Edit Cells",
            start=self._edit_cells_geometries,
            cancellable=False,
        )

        # The edition mode: two options, side by side
        self._edition_mode_choice = RadioButtons(
            # (shown text, value)
            choices=[
                ("Vector Mode", "Vector"),
                ("Raster (Pixel) Mode", "Raster"),
            ],
            value="Vector",
            orientation="horizontal",
        )
        # Radio buttons are a group box, which napari's theme draws framed
        self._edition_mode_choice.native.setStyleSheet(
            "QGroupBox { border: none; margin: 0px; background: transparent; }"
        )
        self._edition_mode_row = Container(
            widgets=[self._edition_mode_choice],
            layout="horizontal",
            labels=False,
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

        # Apply and Cancel side by side (confirming button first)
        self._session_buttons = Container(
            widgets=[
                self._apply_cells_geometries_button,
                self._cancel_cells_geometries_button,
            ],
            layout="horizontal",
            labels=False,
        )
        self._session_buttons.margins = (0, 0, 0, 0)

        # The tools of the edit session (napari's tools and ours, with options);
        # its Undo button runs the undo of the edit session
        self._edit_tools = EditToolsPanel(viewer, visible=False)
        self._edit_tools.set_undo(self._undo_last_change)
        # Lasso and line selection: the hit cells become napari's selection
        self._edit_tools.set_custom_tools(
            VECTOR, [LassoSelectTool(viewer), LineSelectTool(viewer)]
        )

        # Append the widgets to the container
        self.extend(
            [
                # First the mode, then edit
                self._edition_mode_row,
                self._edit_cells_geometries_button,
                self._save_all_layers_button,
                # Session buttons above the tools: they stay in place when
                # the tools panel changes size (tool, edit mode)
                self._session_buttons,
                self._edit_tools,
            ]
        )

        self._viewer.layers.events.inserted.connect(self._update_edit_button_state)
        self._viewer.layers.events.removed.connect(self._update_edit_button_state)
        self._viewer.layers.events.removed.connect(self._on_layer_removed)
        self._update_edit_button_state()

    def _on_layer_removed(self, event) -> None:
        """Cancel the edit session when its input or working layer is removed."""
        if self._is_editing and (
            event.value is self.input_layer
            or event.value.name == "Cells Modification"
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
        self._edit_tools.set_undo_enabled(can_undo)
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
            self._edition_mode_choice,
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

        self._edition_mode = self._edition_mode_choice.value
        self.input_layer = input_layer

        sample_name = self.input_layer.metadata.get("sample_name")
        sample_stem_path = self.input_layer.metadata.get("sample_stem_path")

        if self._edition_mode == "Raster":
            # Update button visibility
            self._edition_mode_choice.visible = False
            self._edition_mode_row.visible = False
            self._edit_cells_geometries_button.visible = False
            self._save_all_layers_button.visible = False
            self._cancel_cells_geometries_button.visible = True
            self._apply_cells_geometries_button.visible = True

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
            self._edit_tools.edit_pixels(work_layer)
            self._edit_tools.visible = True

            # Track the edit session history for undo (button and Ctrl/Cmd+Z)
            self._reset_undo_history()
            work_layer.events.paint.connect(self._update_undo_button_state)
            work_layer.bind_key(
                "Control-Z", lambda _layer: self._undo_last_change(), overwrite=True
            )
            self._update_undo_button_state()

        elif self._edition_mode == "Vector":
            # Disable controls while the cells are vectorized
            controls = (
                self._edit_cells_geometries_button,
                self._edition_mode_choice,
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
                self._selection_outline = SelectionOutline.add(
                    self._viewer, work_layer
                )
                self._edit_tools.edit_vectors(work_layer)
                self._edit_tools.visible = True
                if sample_name is not None:
                    work_layer.metadata["sample_name"] = sample_name
                if sample_stem_path is not None:
                    work_layer.metadata["sample_stem_path"] = sample_stem_path

                # Update button visibility for vector editing
                self._edition_mode_choice.visible = False
                self._edition_mode_row.visible = False
                self._edit_cells_geometries_button.visible = False
                self._save_all_layers_button.visible = False
                self._cancel_cells_geometries_button.visible = True
                self._apply_cells_geometries_button.visible = True


                # Track the edit session history for undo (button and Ctrl/Cmd+Z)
                self._reset_undo_history(work_layer)
                work_layer.events.data.connect(self._on_edit_layer_data_change)
                work_layer.bind_key(
                    "Control-Z",
                    lambda _layer: self._undo_last_change(),
                    overwrite=True,
                )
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

    def _remove_selection_outline(self) -> None:
        if self._selection_outline is not None:
            self._selection_outline.remove()
            self._selection_outline = None

    def _cancel_cells_geometries(self) -> None:
        """Cancel the changes made to the input layer."""
        # Ended first, so removing the working layer below does not re-trigger
        self._is_editing = False
        self._edit_tools.end_editing()
        self._edit_tools.visible = False
        self._remove_selection_outline()


        # Remove the working layer - original layer was never modified
        if "Cells Modification" in self._viewer.layers:
            self._viewer.layers.remove("Cells Modification")
        self._reset_undo_history()

        # Reset the button visibility
        self._edition_mode_choice.visible = True
        self._edition_mode_row.visible = True
        self._edit_cells_geometries_button.visible = True
        self._save_all_layers_button.visible = True
        self._cancel_cells_geometries_button.visible = False
        self._apply_cells_geometries_button.visible = False

        self._restore_dims_scroll()
        self._restore_original_visibility()

        # Show confirmation message
        show_info("Cell changes cancelled")

    def _apply_cells_geometries(self) -> None:
        """Apply the changes to the input layer."""
        # Ended first, so removing the working layer below does not cancel
        self._is_editing = False
        self._edit_tools.end_editing()
        self._edit_tools.visible = False
        self._remove_selection_outline()


        if getattr(self, "_edition_mode", None) == "Raster":
            new_cells_raster = self._viewer.layers["Cells Modification"].data
            self._viewer.layers.remove("Cells Modification")

        elif getattr(self, "_edition_mode", None) == "Vector":
            # Recover new shapes data from the viewer
            new_cells_shapes = self._viewer.layers["Cells Modification"].data
            new_cells_shapes = [
                shape[:, ::-1].round().astype("int")
                for shape in new_cells_shapes
            ]
            self._viewer.layers.remove("Cells Modification")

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
            self._viewer.layers.remove(cwt_l)
            if cwt_l.name in self._layer_visibility_states:
                del self._layer_visibility_states[cwt_l.name]

        # Update the cells layer with the new geometries
        self.input_layer.data = new_cells_raster
        self.input_layer.features = pd.DataFrame()
        self.input_layer.metadata["_is_dirty"] = True

        # Reset the button visibility
        self._edition_mode_choice.visible = True
        self._edition_mode_row.visible = True
        self._edit_cells_geometries_button.visible = True
        self._save_all_layers_button.visible = True
        self._cancel_cells_geometries_button.visible = False
        self._apply_cells_geometries_button.visible = False

        self._restore_dims_scroll()
        self._restore_original_visibility()

        # Show confirmation message
        show_info("Cells shapes successfully updated")
