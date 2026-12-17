from typing import TYPE_CHECKING

from magicgui.widgets import (
    CheckBox,
    Container,
    PushButton,
)
from napari.utils.notifications import show_info
from napari_roxas_ai._job_runner import JobButton, JobHandle
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._settings._settings_widget import SettingsWidget
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present
from napari_roxas_ai._workspace import CELLS, RINGS, Key, Workspace
from ._actions import start_measuring


settings = SettingsManager()

if TYPE_CHECKING:
    import napari


class SingleSampleMeasurementsWidget(Container):
    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__()

        self._viewer = viewer
        prevent_duplicate_dock_if_already_present(
            self, viewer, "9A - Measure cells & rings (individual image)"
        )

        # Cells measurement checkbox
        self._measure_cells_checkbox = CheckBox(
            value=True, label="Measure Cells"
        )

        # Rings measurement checkbox
        self._measure_rings_checkbox = CheckBox(
            value=True, label="Measure Rings"
        )

        # Button to open settings focused on measurements
        self._check_settings_button = PushButton(text="Check Settings")
        self._check_settings_button.changed.connect(self._open_settings)

        # Create a button to launch the analysis (shows its progress; the
        # measured layers are written at the end, so it cannot be cancelled)
        self._run_analysis_button = JobButton(
            text="Measure", start=self._run_analysis, cancellable=False
        )

        # Append the widgets to the container
        self.extend(
            [
                self._measure_cells_checkbox,
                self._measure_rings_checkbox,
                self._check_settings_button,
                self._run_analysis_button,
            ]
        )

    def _open_settings(self):
        """Open SettingsWidget as a floating window centered on the active screen with measurements expanded."""
        SettingsWidget.open_floating(self._viewer, section_name="measurements")

    def _run_analysis(self) -> JobHandle | None:
        """Measure the open sample; None when nothing was started."""
        measure_cells = self._measure_cells_checkbox.value
        measure_rings = self._measure_rings_checkbox.value
        if not measure_cells and not measure_rings:
            show_info("Please select at least one measurement (cells or rings).")
            return None

        # What the open sample holds (shown or not)
        sample = Workspace.of(self._viewer).sample
        if sample is None:
            show_info("No image is open. Please load one first.")
            return None
        if measure_cells and sample.content(CELLS) is None:
            show_info(
                f"{sample.name} has no cells. Segment them first or uncheck "
                "'Measure Cells'."
            )
            return None
        if measure_rings and sample.content(RINGS) is None:
            show_info(
                f"{sample.name} has no rings. Segment them first or uncheck "
                "'Measure Rings'."
            )
            return None

        if measure_cells and measure_rings:
            measurement = "both"
        elif measure_cells:
            measurement = "cells"
        else:
            measurement = "rings"

        # Scale and sample type: from the open sample
        spatial_resolution = sample.metadata.get(Key.SPATIAL_RESOLUTION)
        sample_type = sample.metadata.get(Key.SAMPLE_TYPE)
        if spatial_resolution is None or sample_type is None:
            show_info(
                f"The metadata of {sample.name} has no spatial resolution "
                "or sample type."
            )
            return None
        config = {
            "pixels_per_um": spatial_resolution,
            "cluster_dbl_cwt_threshold": settings.get(
                "measurements.cluster_dbl_cwt_threshold"
            ),
            "smoothing_kernel_size": settings.get(
                "measurements.cells_smoothing_kernel_size"
            ),
            "relwidth_cwt_integration": settings.get(
                "measurements.relwidth_cwt_integration"
            ),
            "tangential_angle": settings.get(
                "measurements.cells_tangential_angle"
            ),
            "lower_limit_cwt_iqr_multiplier": settings.get(
                "measurements.lower_limit_cwt_iqr_multiplier"
            ),
            "upper_limit_cwt_iqr_multiplier": settings.get(
                "measurements.upper_limit_cwt_iqr_multiplier"
            ),
            "opposite_cwt_ratio_limit": settings.get(
                "measurements.opposite_cwt_ratio_limit"
            ),
            "opposite_cwt_percentile_exception": settings.get(
                "measurements.opposite_cwt_percentile_exception"
            ),
            "adjacent_cwt_ratio_limit": settings.get(
                "measurements.adjacent_cwt_ratio_limit"
            ),
            "sample_interval": settings.get(
                "cwt_visualization.sample_interval", 25
            ),
            "sample_type": sample_type,
        }

        return start_measuring(measurement, config, sample)
