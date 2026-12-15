import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._job_runner import _runner
from napari_roxas_ai._tests._sample_state import as_saved, states, unsaved
from napari_roxas_ai._workspace import (
    Data,
    Key,
    Kind,
    Measurements,
    FileState,
    Sample,
    SamplePaths,
    Workspace,
    files,
)
from napari_roxas_ai._measurements import (
    SingleSampleMeasurementsWidget,
    _single_sample_measurements,
)


def test_single_sample_measurements_widget_structure(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = SingleSampleMeasurementsWidget(viewer)

    # Ensure no sample dropdown / combo box exists
    assert not hasattr(widget, "_input_sample_combo")

    # Ensure measurement option spinboxes do not exist on the widget
    assert not hasattr(widget, "_cluster_dbl_cwt_threshold")
    assert not hasattr(widget, "_smoothing_kernel_size")
    assert not hasattr(widget, "_relwidth_cwt_integration")
    assert not hasattr(widget, "_cells_measurements_settings")

    # Ensure the expected widgets are in the container
    assert widget[0] == widget._measure_cells_checkbox
    assert widget[1] == widget._measure_rings_checkbox
    assert widget[2] == widget._check_settings_button
    assert widget[3] == widget._run_analysis_button
    assert widget._check_settings_button.text == "Check Settings"
    assert widget._run_analysis_button.text == "Measure"
    assert len(widget) == 4


def test_single_sample_measurements_open_settings(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = SingleSampleMeasurementsWidget(viewer)

    # Test the actual _open_settings method adds/shows the dock widget and sets it floating
    widget._check_settings_button.changed(True)
    assert "ZZ – Settings" in viewer.window._dock_widgets or "ZZ – Settings" in getattr(viewer.window, "dock_widgets", {})


def test_single_sample_measurements_layer_resolution(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = SingleSampleMeasurementsWidget(viewer)

    # Initially no layers
    assert widget._cells_layer is None
    assert widget._rings_layer is None
    assert widget._scan_layer is None

    # Add cells, rings, and scan layers
    cells_data = np.zeros((20, 20), dtype=np.uint8)
    rings_data = np.zeros((20, 20), dtype=np.uint8)
    scan_data = np.zeros((20, 20), dtype=np.uint8)

    cells_layer = Workspace.of(viewer).add_labels(Kind.CELLS, cells_data, name="sample_1.cells")
    rings_layer = Workspace.of(viewer).add_labels(Kind.RINGS, rings_data, name="sample_1.rings")
    scan_layer = Workspace.of(viewer).add_image(Kind.SCAN, scan_data, name="sample_1.scan")

    assert widget._cells_layer == cells_layer
    assert widget._rings_layer == rings_layer
    assert widget._scan_layer == scan_layer


def test_single_sample_measurements_run_analysis_missing_layers(make_napari_viewer):
    viewer = make_napari_viewer()
    widget = SingleSampleMeasurementsWidget(viewer)

    with patch("napari_roxas_ai._measurements._single_sample_measurements.show_info") as mock_show_info:
        widget._run_analysis()
        mock_show_info.assert_called_with(
            "Cells layer not found in the viewer. Please load the cells layer first or uncheck 'Measure Cells'."
        )


# --- Measuring ---

OPERATIONS = "napari_roxas_ai._measurements._operations"
WIDGET = "napari_roxas_ai._measurements._single_sample_measurements"
RINGS_TABLE = pd.DataFrame({"RBXY": [[[0, 0], [0, 9]]], "YEAR": [2020]})
CELLS_TABLE = pd.DataFrame({"CA": [12.0]})


def kept(file, measured: pd.DataFrame) -> pd.DataFrame:
    """A measured table as the sample keeps it: as its file does."""
    return file.format(measured, "sample_1")
CWT_DATA = {
    "circles": [
        {
            "cell_id": 1,
            "wall": "pith",
            "center_yx": [5.0, 5.0],
            "radius_px": 2.0,
            "radius_um": 2.0,
            "status": "included",
        }
    ]
}


@pytest.fixture
def project(tmp_path, monkeypatch):
    """Point the project directory (settings singleton) to a temp dir."""
    settings = _single_sample_measurements.settings
    original_get = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda key, *args: (
            str(tmp_path) if key == "project_directory" else original_get(key, *args)
        ),
    )
    return tmp_path


@pytest.fixture
def no_project(monkeypatch):
    """No project directory in the settings."""
    settings = _single_sample_measurements.settings
    original_get = settings.get
    monkeypatch.setattr(
        settings,
        "get",
        lambda key, *args: (
            None if key == "project_directory" else original_get(key, *args)
        ),
    )


@pytest.fixture
def measuring(monkeypatch):
    """Replace the analysis; record what it gets."""
    calls = {"measure": [], "config": []}

    def fake_measure_sample(config, measurement, cells_array, rings_table=None):
        calls["measure"].append(measurement)
        calls["config"].append(config)
        cells = CELLS_TABLE if measurement in ("both", "cells") else pd.DataFrame()
        rings = RINGS_TABLE if measurement in ("both", "rings") else pd.DataFrame()
        cleaned = cells_array if measurement != "rings" else None
        cwt = dict(CWT_DATA) if measurement != "rings" else None
        return cells, rings, cleaned, cwt

    monkeypatch.setattr(f"{OPERATIONS}.measure_sample", fake_measure_sample)
    return calls


SEGMENTED = {"cells": {"scan": "scan"}, "rings": {"scan": "scan"}}


def add_sample_layer(viewer, directory, kind, **features):
    """A layer of the sample "sample_1" in ``directory``, with its metadata
    file (its cells and rings as segmentation records them); the sample is
    open."""
    metadata = {
        "sample_name": "sample_1",
        "spatial_resolution": 1.0,
        "sample_type": "conifer",
    }
    (directory / "sample_1.metadata.json").write_text(
        json.dumps({**metadata, "built_from": SEGMENTED})
    )
    workspace = Workspace.of(viewer)
    if workspace.sample is None:
        workspace.sample = Sample(SamplePaths(str(directory / "sample_1")))
    layer = workspace.add_labels(
        Kind(kind),
        np.zeros((10, 10), dtype=np.uint8),
        name=f"sample_1.{kind}",
        metadata={
            **metadata,
            "sample_stem_path": str(directory / "sample_1"),
        },
    )
    if features:
        layer.features = pd.DataFrame(features)
    return layer


def test_measuring_writes_nothing_the_results_are_unsaved(
    make_napari_viewer, sync_runner, project, measuring
):
    viewer = make_napari_viewer()
    add_sample_layer(viewer, project, "cells")
    rings = add_sample_layer(
        viewer, project, "rings", RBXY=[[[0, 0], [0, 9]]], YEAR=[2019]
    )
    sample = Workspace.of(viewer).sample
    as_saved(sample)
    widget = SingleSampleMeasurementsWidget(viewer)

    widget._run_analysis_button.press()

    assert sorted(p.name for p in project.iterdir()) == [
        "sample_1.metadata.json"
    ]
    assert sample.measurements.cells.equals(kept(files.CELLS_TABLE, CELLS_TABLE))
    assert sample.measurements.rings.equals(kept(files.RINGS_TABLE, RINGS_TABLE))
    # The layers keep their geometry only
    assert list(rings.features["YEAR"]) == [2019]
    # The measurements and the run's values; the cleaning changed no cell
    assert unsaved(sample) == {
        Data.CELLS_TABLE,
        Data.RINGS_TABLE,
        Data.CWT,
        Data.METADATA,
    }
    # What they were measured from
    measured_from = {
        "cells": sample.fingerprint(Data.CELLS),
        "rings": sample.fingerprint(Data.RINGS),
        "spatial_resolution": sample.fingerprint(Key.SPATIAL_RESOLUTION),
        "sample_type": sample.fingerprint(Key.SAMPLE_TYPE),
    }
    assert sample.metadata[Key.BUILT_FROM] == {
        **SEGMENTED,
        "cells_table": measured_from,
        "cwt": measured_from,
        "rings_table": measured_from,
    }
    assert sample.metadata[Key.MEAS_CREATED_AT]
    assert isinstance(sample.metadata[Key.CLUSTER_DBL_CWT_THRESHOLD], float)
    assert widget._run_analysis_button.enabled


def test_measured_cells_show_their_cwt_circles(
    make_napari_viewer, sync_runner, project, measuring
):
    viewer = make_napari_viewer()
    cells = add_sample_layer(viewer, project, "cells")
    widget = SingleSampleMeasurementsWidget(viewer)
    widget._measure_rings_checkbox.value = False

    widget._run_analysis_button.press()

    sample = Workspace.of(viewer).sample
    cwt = sample.measurements.cwt
    assert cwt["circles"] == CWT_DATA["circles"]
    assert cwt["sample_name"] == "sample_1"
    circles = Workspace.of(viewer).find(Kind.CWT_CIRCLES)
    assert circles is not None and "cwt_data" not in circles.metadata

    workspace = Workspace.of(viewer)
    assert states(workspace)["cells_table"] is FileState.UNSAVED

    # New cells: the circles stay, out of date with the cells table
    cells.data = np.ones((10, 10), dtype=np.uint8)
    assert workspace.find(Kind.CWT_CIRCLES) is circles
    assert states(workspace)["cells_table"] is FileState.OUTDATED
    assert states(workspace)["cwt"] is FileState.OUTDATED


def test_measuring_the_cells_keeps_the_rings_table(
    make_napari_viewer, sync_runner, project, measuring
):
    viewer = make_napari_viewer()
    add_sample_layer(viewer, project, "cells")
    add_sample_layer(
        viewer, project, "rings", RBXY=[[[0, 0], [0, 9]]], YEAR=[2019]
    )
    sample = Workspace.of(viewer).sample
    rings_table = pd.DataFrame({"YEAR": [2019], "MRW": [1.0]})
    sample.set_measurements(Measurements(rings=rings_table))
    widget = SingleSampleMeasurementsWidget(viewer)
    widget._measure_rings_checkbox.value = False

    widget._run_analysis_button.press()

    assert measuring["measure"] == ["cells"]
    assert sample.measurements.cells.equals(kept(files.CELLS_TABLE, CELLS_TABLE))
    assert sample.measurements.rings is rings_table


def test_measuring_needs_no_project_directory(
    make_napari_viewer, sync_runner, no_project, measuring, tmp_path
):
    viewer = make_napari_viewer()
    add_sample_layer(viewer, tmp_path, "cells")
    widget = SingleSampleMeasurementsWidget(viewer)
    widget._measure_rings_checkbox.value = False

    widget._run_analysis_button.press()

    assert Workspace.of(viewer).sample.measurements.cells.equals(
        kept(files.CELLS_TABLE, CELLS_TABLE)
    )


def test_failed_measurement_reports_and_leaves_the_widget_usable(
    make_napari_viewer, sync_runner, project, monkeypatch
):
    viewer = make_napari_viewer()
    cells = add_sample_layer(viewer, project, "cells")
    add_sample_layer(
        viewer, project, "rings", RBXY=[[[0, 0], [0, 9]]], YEAR=[2019]
    )
    widget = SingleSampleMeasurementsWidget(viewer)

    def failing_measure_sample(*args):
        raise ValueError("no rings found")

    monkeypatch.setattr(f"{OPERATIONS}.measure_sample", failing_measure_sample)
    errors = []
    monkeypatch.setattr(_runner, "show_error", errors.append)

    sample = Workspace.of(viewer).sample
    measurements = sample.measurements

    widget._run_analysis_button.press()

    assert errors == ["Measuring failed: no rings found"]
    assert sample.measurements is measurements
    assert widget._run_analysis_button.enabled


def test_scale_and_sample_type_come_from_the_sample_metadata(
    make_napari_viewer, sync_runner, project, measuring
):
    viewer = make_napari_viewer()
    cells = add_sample_layer(viewer, project, "cells")
    (project / "sample_1.metadata.json").write_text(
        json.dumps({"spatial_resolution": 2.5, "sample_type": "angiosperm"})
    )
    Workspace.of(viewer).sample = Sample(  # reads the rewritten file
        SamplePaths(str(project / "sample_1"))
    )
    cells.metadata["spatial_resolution"] = 9.0  # a stale layer copy
    widget = SingleSampleMeasurementsWidget(viewer)
    widget._measure_rings_checkbox.value = False

    widget._run_analysis_button.press()

    config = measuring["config"][0]
    assert config["pixels_per_um"] == 2.5
    assert config["sample_type"] == "angiosperm"


def test_no_measurement_without_a_spatial_resolution(
    make_napari_viewer, project
):
    viewer = make_napari_viewer()
    add_sample_layer(viewer, project, "cells")
    (project / "sample_1.metadata.json").write_text(
        json.dumps({"sample_type": "conifer"})
    )
    Workspace.of(viewer).sample = Sample(  # reads the rewritten file
        SamplePaths(str(project / "sample_1"))
    )
    widget = SingleSampleMeasurementsWidget(viewer)
    widget._measure_rings_checkbox.value = False

    with patch(f"{WIDGET}.show_info") as mock_show_info, patch(
        f"{WIDGET}.start_measuring"
    ) as mock_start:
        widget._run_analysis_button.press()

    mock_start.assert_not_called()
    assert "no spatial resolution" in mock_show_info.call_args[0][0]
