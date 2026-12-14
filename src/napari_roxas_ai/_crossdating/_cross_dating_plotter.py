from pathlib import Path
from typing import TYPE_CHECKING, Optional, Union

import napari.layers
import pandas as pd
from magicgui.widgets import Container, PushButton
from napari.utils.notifications import show_info, show_warning
from qtpy.QtCore import Qt
from qtpy.QtWidgets import (
    QDockWidget,
    QHBoxLayout,
    QLabel,
    QSizePolicy,
    QVBoxLayout,
    QWidget,
)

from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._utils._callback_manager import (
    register_layer_callback,
    unregister_layer_callback,
)
from napari_roxas_ai._utils._floating_dock import make_own_dock_popup
from napari_roxas_ai._utils._metadata_keys import NO_REFERENCE_SERIES
from napari_roxas_ai._writer.annotated import (
    TBR_save_layers_annotated_image,
)
from napari_roxas_ai._writer.TBR_layer_metadata import (
    TBR_update_metadata_file,
)

from ._layer_dating import shift_rings_layer_years
from ._analysis._agreement import crossdating_stats
from ._analysis._labels import series_labels
from ._analysis._overlaps import Overlap, find_best_overlaps
from ._analysis._series import ring_width_series, shifted_sample
from ._components._overlap_picker import OverlapPicker
from ._components._reference_picker import ReferencePicker
from ._components._visual import (
    CrossdatingTimeline,
    SeriesArrowKeys,
)
from ._reference._loader import find_crossdating_files, sample_directory
from ._reference._plot_export import reference_plot_path, save_crossdating_plot

if TYPE_CHECKING:
    import napari

settings = SettingsManager()

# Outmost year of a sample that was not dated yet (project convention)
UNDATED_OUTMOST_YEAR = 9999


class CrossDatingPlotterWidget(Container):
    """
    Visual crossdating: shift a sample's ring widths along a reference series
    and apply the match as its dating. Coordinates the rings layer,
    ReferencePicker, CrossdatingTimeline and OverlapPicker.
    """

    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__()
        self._viewer = viewer
        self.plot_df: Optional[pd.DataFrame] = None
        self._layer_callback = None

        self.reference_picker = ReferencePicker()
        self.reference_picker.file_changed.connect(self._on_reference_file_changed)
        self.reference_picker.series_changed.connect(self._on_reference_series_changed)

        self.timeline = CrossdatingTimeline()
        self.timeline.offset_changed.connect(self._on_offset_changed)

        self.overlap_picker = OverlapPicker()
        self.overlap_picker.overlap_picked.connect(self._on_overlap_picked)
        self.overlap_picker.compare_with_changed.connect(self._refresh_overlaps)
        self.overlap_picker.year_entered.connect(self._on_year_entered)

        self._export_plot_button = PushButton(
            text="Export plot",
            tooltip="Save current crossdating plot as an image in the project directory",
        )
        self._export_plot_button.changed.connect(self._export_plot)
        self._apply_changes_button = PushButton(
            text="Apply year",
            tooltip="Shift the ring years of the sample by the offset shown and export the plot",
        )
        self._apply_changes_button.changed.connect(self._apply_offset_to_layer)
        self._apply_and_close_button = PushButton(
            text="Apply && close",
            tooltip="Apply the year, then close this window",
        )
        self._apply_and_close_button.changed.connect(self._apply_and_close)

        # Either the crossdating or why there is nothing to crossdate is
        # shown. Both take the whole height: napari fills a window whose
        # widgets don't with empty space.
        self._content_page = self._build_content_page()
        self._message_page = self._build_message_page()
        for page in (self._content_page, self._message_page):
            page.setSizePolicy(QSizePolicy.Preferred, QSizePolicy.Expanding)
            self.native.layout().addWidget(page, 1)

        # The arrow keys shift the sample series anywhere in this window
        self._arrow_keys = SeriesArrowKeys(self.native, self.timeline)

        self._viewer.layers.events.inserted.connect(self._on_layer_change)
        self._viewer.layers.events.removed.connect(self._on_layer_change)

        self._on_new_input_layer()
        self._show_page()
        make_own_dock_popup(self)

    # ------------------------------------------------------------- layout

    def _build_content_page(self) -> QWidget:
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.addWidget(self._build_top_bar())
        layout.addWidget(self.timeline, 1)
        layout.addWidget(self._build_actions_bar())
        return page

    def _build_message_page(self) -> QWidget:
        """Why there is nothing to crossdate."""
        self._message = QLabel()
        self._message.setWordWrap(True)
        self._message.setAlignment(Qt.AlignmentFlag.AlignCenter)
        page = QWidget()
        layout = QVBoxLayout(page)
        layout.addWidget(self._message)
        return page

    def _show_page(self) -> None:
        """The crossdating if the rings layer can be crossdated, else why not."""
        problem = self._nothing_to_crossdate()
        self._message.setText(problem or "")
        self._content_page.setVisible(problem is None)
        self._message_page.setVisible(problem is not None)

    def _nothing_to_crossdate(self) -> Optional[str]:
        """Why there is nothing to crossdate, if there isn't."""
        layer = self._input_layer
        if layer is None:
            return "Load a rings layer to crossdate it."
        extension = "".join(
            settings.get("file_extensions.crossdating_file_extension")
        )
        reference_file = self.reference_picker.reference_file
        if reference_file is None:
            return (
                f"No crossdating file (*{extension}) found for {layer.name}.\n"
                "It is looked for in the sample's folder and the folders above it."
            )
        if self.reference_picker.series_name is None:
            return f"The crossdating file {Path(reference_file.path).name} has no series."
        if self.plot_df is None:
            # E.g. all its rings are disabled, or no widths were measured
            return f"{layer.name} has no ring widths to plot."
        return None

    def _build_top_bar(self) -> QWidget:
        """The controls above the plot: the reference, the sample's position."""
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 0, 0, 4)
        layout.addWidget(self.reference_picker, 3)
        layout.addWidget(self.overlap_picker, 5)
        return bar

    def _build_actions_bar(self) -> QWidget:
        """Export plot, Apply year and Apply & close side by side, on the right."""
        buttons = (
            self._export_plot_button,
            self._apply_changes_button,
            self._apply_and_close_button,
        )
        for button in buttons:
            button.native.setMinimumWidth(140)
        # The usual last step stands out
        self._apply_and_close_button.native.setStyleSheet(
            "QPushButton { background-color: #2f6fa3; color: white;"
            " font-weight: bold; }"
        )
        bar = QWidget()
        layout = QHBoxLayout(bar)
        layout.setContentsMargins(0, 6, 0, 0)
        layout.addStretch(1)
        for button in buttons:
            layout.addWidget(button.native)
        return bar

    # ---------------------------------------------------------- the layer

    @property
    def _input_layer(self) -> Optional["napari.layers.Labels"]:
        """The rings layer in the viewer, if there is one."""
        rings_extension = settings.get("file_extensions.rings_file_extension")[0]
        for layer in self._viewer.layers:
            if isinstance(layer, napari.layers.Labels) and layer.name.endswith(
                rings_extension
            ):
                return layer
        return None

    def _outmost_year(self) -> int:
        layer = self._input_layer
        if layer is None:
            return UNDATED_OUTMOST_YEAR
        return layer.metadata.get("rings_outmost_complete_year", UNDATED_OUTMOST_YEAR)

    def _on_layer_change(self, event=None):
        """Called when layers are added to or removed from the viewer."""
        if self._input_layer is not None:
            self._on_new_input_layer()
            return
        self._disconnect_layer_callback()
        self.reference_picker.set_files([], "")
        self._clear_plot()

    def _on_new_input_layer(self):
        """Show the rings layer in the viewer against its crossdating files."""
        layer = self._input_layer
        if layer is None:
            self._disconnect_layer_callback()
            return
        self._connect_layer_callback()

        self.timeline.reset_view()
        self.timeline.set_offset(0)

        files = find_crossdating_files(sample_directory(
            layer.metadata, layer.name, settings.get("project_directory")
        ))
        # Reads the first file, which updates the plot. The sample's name, not
        # the layer's: its ".rings" would count when ranking the series names
        self.reference_picker.set_files(
            files,
            layer.metadata.get("sample_name") or layer.name,
            layer.metadata.get("reference_series"),
        )
        if not files:
            self._update_plot()

    def _connect_layer_callback(self):
        self._disconnect_layer_callback()
        if self._input_layer is not None:
            self._layer_callback = register_layer_callback(
                self._input_layer, self, self._on_layer_data_change
            )

    def _disconnect_layer_callback(self):
        if self._input_layer is not None and self._layer_callback is not None:
            unregister_layer_callback(self._input_layer, self)
            self._layer_callback = None

    def _on_layer_data_change(self, event=None):
        """Called when the rings layer's data, metadata or table changes."""
        if event is not None and event.type not in ("data", "metadata", "features"):
            return
        if event is not None and event.type == "metadata":
            # A new outmost year set by the user replaces any alignment that
            # was not applied yet: its offset was relative to the old year
            self.timeline.reset_view()
            self.timeline.set_offset(0)
        self._update_plot()

    # ----------------------------------------------------- the reference

    def _on_reference_file_changed(self, reference_file):
        self.timeline.reset_view()
        self.timeline.set_offset(0)
        self._update_plot()

    def _on_reference_series_changed(self, _series_name: str):
        # The years shown stay, the widths are fitted to the new series
        self.timeline.fit_widths()
        self._update_plot()

    # ------------------------------------------------------------ the plot

    def _build_plot_df(self) -> Optional[pd.DataFrame]:
        """The reference series, the average and the sample's ring widths."""
        layer = self._input_layer
        reference_file = self.reference_picker.reference_file
        series_name = self.reference_picker.series_name
        if layer is None or reference_file is None or series_name is None:
            return None

        features = getattr(layer, "features", None)
        if features is None or features.empty or "YEAR" not in features.columns:
            return None
        if "cells_above" not in features.columns:
            show_info("Cannot plot series: ring widths are not available for this sample.")
            return None
        if not hasattr(layer, "data") or "spatial_resolution" not in layer.metadata:
            return None

        width_series = ring_width_series(
            features,
            self._outmost_year(),
            layer.data.shape[1],
            layer.metadata["spatial_resolution"],
        )
        return reference_file.plot_df(series_name, width_series)

    def _update_plot(self):
        """Plot the current data and find its best overlaps."""
        self.plot_df = self._build_plot_df()
        # Without a single width of the sample there is nothing to crossdate
        if (
            self.plot_df is None
            or self.plot_df.empty
            or not self.plot_df["layer_series"].notna().any()
        ):
            self._clear_plot()
            return
        self.timeline.set_series(
            self.plot_df["reference_series"],
            self.plot_df["average"],
            self.plot_df["layer_series"],
        )
        self._refresh_labels()
        self._refresh_overlaps()
        self._show_last_ring_year()
        self._show_page()

    def _clear_plot(self):
        self.plot_df = None
        self.timeline.clear_series()
        self.overlap_picker.set_overlaps([])
        self.overlap_picker.set_year(None)
        self._show_page()

    def _refresh_labels(self):
        """Legend with the agreement of the sample at its current offset."""
        if self.plot_df is None:
            return
        offset = self.timeline.offset
        layer = self._input_layer
        sample_name = (layer.metadata.get("sample_name") or layer.name) if layer else "Sample"
        self.timeline.set_labels(*series_labels(
            sample_name,
            str(self.reference_picker.series_name),
            shifted_sample(self.plot_df, offset),
            crossdating_stats(self.plot_df, offset),
        ))

    def _on_offset_changed(self, _offset: int):
        self._refresh_labels()
        self._sync_overlap_selection()
        self._show_last_ring_year()

    # ------------------------------------------------- the last ring year

    def _show_last_ring_year(self):
        """Show the year the sample's last ring is at with the current offset."""
        if self.plot_df is None or self._input_layer is None:
            self.overlap_picker.set_year(None)
            return
        self.overlap_picker.set_year(self._outmost_year() + self.timeline.offset)

    def _on_year_entered(self, year: int):
        """Move the sample so that its last ring is at `year`."""
        if self.plot_df is None or self._input_layer is None:
            return
        # The view stays, widened where the series sticks out of it
        self.timeline.set_offset(year - self._outmost_year())

    # -------------------------------------------------------- the overlaps

    def _refresh_overlaps(self, *_):
        """Offer the best overlaps of the sample; it stays put until one is picked."""
        if self.plot_df is None:
            self.overlap_picker.set_overlaps([])
            return
        self.overlap_picker.set_overlaps(find_best_overlaps(
            self.plot_df,
            count=len(self.overlap_picker.option_buttons),
            use_mean=self.overlap_picker.use_mean,
        ))
        self._sync_overlap_selection()

    def _sync_overlap_selection(self):
        """Check the overlap the sample series is at, if any."""
        outmost_year = self._outmost_year()
        offset = self.timeline.offset
        for index, overlap in enumerate(self.overlap_picker.overlaps):
            if overlap.offset_for(outmost_year) == offset:
                self.overlap_picker.set_selected(index)
                return
        self.overlap_picker.set_selected(None)

    def _on_overlap_picked(self, overlap: Overlap):
        """
        Shift the sample series to an overlap. The view stays, widened where
        the series sticks out of it.
        """
        if self._input_layer is None:
            return
        self.timeline.set_offset(overlap.offset_for(self._outmost_year()))

    # ------------------------------------------------------ apply / export

    def _apply_offset_to_layer(self):
        """Apply the offset to the sample's dating and export the plot."""
        layer = self._input_layer
        if layer is None:
            return
        offset = self.timeline.offset
        # The sample stays where it is shown, now dated there without an
        # offset: so do the years shown
        shown = self.timeline.x_window
        # Back to no offset first: the layer's events below redraw the plot
        # with the shifted years
        self.timeline.set_offset(0, show_years=shown)
        if shift_rings_layer_years(self._viewer, layer, offset) is not None:
            self.timeline.set_offset(0, show_years=shown)
        self._update_plot()

        self._sync_rings_editor_year()
        self._export_plot()
        # Redraw the annotated image with the shifted ring years
        annotated_path = TBR_save_layers_annotated_image(
            self._viewer.layers, layer.metadata.get("sample_stem_path")
        )
        if annotated_path is not None:
            show_info(f"Annotated image exported to: {annotated_path}")

    def _apply_and_close(self):
        """Apply the offset, then close the window as its close button does."""
        self._apply_offset_to_layer()
        dock = self.native.parentWidget()
        while dock is not None and not isinstance(dock, QDockWidget):
            dock = dock.parentWidget()
        if dock is not None:
            # What napari's close button (x) calls
            dock.destroyOnClose()

    def _sync_rings_editor_year(self):
        """Show the new outmost year in the rings editor, if it is open."""
        from napari_roxas_ai._edition._rings_layer_editor import (
            RingsLayerEditorWidget,
        )

        for widget in self._viewer.window.dock_widgets.values():
            if isinstance(widget, RingsLayerEditorWidget):
                widget._update_year_spinbox()
            elif hasattr(widget, "_magic_widget") and isinstance(
                widget._magic_widget, RingsLayerEditorWidget
            ):
                widget._magic_widget._update_year_spinbox()

    def _export_plot(self):
        layer = self._input_layer
        if layer is None:
            show_info("Export plot failed: no rings layer selected")
            return

        # Project directory is the anchor for relative stems
        proj = settings.get("project_directory")
        project_dir = Path(proj).resolve() if isinstance(proj, str) and proj else None

        # Prefer: project_dir / sample_stem_path.parent
        out_dir = None
        stem = layer.metadata.get("sample_stem_path")
        if project_dir is not None and isinstance(stem, str) and stem.strip():
            stem_path = Path(stem)
            # Expected relative (e.g. "02_5/MEN.FICU_RAL16A_02_5"), absolute
            # handled defensively
            out_dir = stem_path.parent if stem_path.is_absolute() else (project_dir / stem_path).parent

        if out_dir is None:
            layer_file = layer.metadata.get("file_path") or layer.metadata.get("path")
            if isinstance(layer_file, str) and layer_file:
                out_dir = Path(layer_file).resolve().parent
            elif project_dir is not None:
                out_dir = project_dir
            else:
                out_dir = Path.cwd()

        sample_name = layer.metadata.get("sample_name") or layer.name
        try:
            out_path = self.save_crossdating_plot_image(out_dir, sample_name)
        except (OSError, ValueError) as e:
            show_warning(f"Export plot failed: {e}")
            return
        if out_path is None:
            show_info("Export plot failed: plot not ready")
            return

        # The exported plot is what the metadata entry stands for, so this is
        # the only place that writes it
        self._store_reference_series()
        show_info(f"Plot exported to: {out_path}")

    def save_crossdating_plot_image(
        self, out_dir: Union[str, Path], sample_name: str
    ) -> Optional[Path]:
        """Save the crossdating plot as a JPG."""
        series_name = self.reference_picker.series_name
        if self.plot_df is None or self.plot_df.empty or series_name is None:
            return None
        layer = self._input_layer
        image_id = (layer.metadata.get("sample_name") or layer.name) if layer is not None else sample_name
        return save_crossdating_plot(
            self.plot_df,
            series_name,
            image_id,
            reference_plot_path(out_dir, sample_name),
            total_offset=self.timeline.offset,
        )

    def _sample_metadata_path(self) -> Optional[Path]:
        """Path of the input layer's metadata file, resolved as the writer does."""
        layer = self._input_layer
        if layer is None:
            return None

        metadata_file_extension = "".join(
            settings.get("file_extensions.metadata_file_extension")
        )
        stem = layer.metadata.get("sample_stem_path")
        if isinstance(stem, str) and stem.strip():
            proj = settings.get("project_directory")
            if isinstance(proj, str) and proj:
                return Path(f"{(Path(proj).resolve() / stem)}{metadata_file_extension}")

        # Fallback: next to the layer's own file
        layer_file = layer.metadata.get("file_path")
        sample_name = layer.metadata.get("sample_name")
        if isinstance(layer_file, str) and layer_file and sample_name:
            return Path(layer_file).parent / f"{sample_name}{metadata_file_extension}"
        return None

    def _store_reference_series(self) -> None:
        """
        Write the reference series of the exported plot to the sample's
        metadata file.

        Only on export: it documents a checked crossdating, unlike the series
        preselected on opening. Written directly, so it is kept even if the
        layer isn't saved.
        """
        layer = self._input_layer
        if layer is None:
            return

        value = self.reference_picker.series_name or NO_REFERENCE_SERIES
        if layer.metadata.get("reference_series") == value:
            return  # nothing changed, skip the file write
        layer.metadata["reference_series"] = value

        path = self._sample_metadata_path()
        if path is None or not path.exists():
            return
        try:
            TBR_update_metadata_file(
                str(path),
                {
                    "sample_name": layer.metadata.get("sample_name"),
                    "reference_series": value,
                },
                ("reference_series",),
            )
        except OSError as e:
            print(f"[crossdating] Could not store reference_series: {e}")
