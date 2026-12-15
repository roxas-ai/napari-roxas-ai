import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from napari.layers import Labels

from napari_roxas_ai._job_runner import JobHandle, _runner
from napari_roxas_ai._jobs import Job, JobStatus, Progress, run_job_sync
from napari_roxas_ai._saving import (
    SamplesSavingWidget,
    _operations,
    _samples_saving_widget,
    start_saving,
)
from napari_roxas_ai._saving._file_states import FileState
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._workspace import (
    Key,
    Kind,
    Measurements,
    Output,
    Part,
    Sample,
    SamplePaths,
    Workspace,
    measurement_sources,
)

ACTIONS = "napari_roxas_ai._saving._actions"
BOUNDARY = [[5.0, 0.0], [5.0, 9.0]]


@pytest.fixture
def messages(monkeypatch):
    shown = []
    monkeypatch.setattr(f"{ACTIONS}.show_info", shown.append)
    return shown


@pytest.fixture
def viewer(make_napari_viewer):
    return make_napari_viewer()


@pytest.fixture
def sample(tmp_path):
    """A saved sample, nothing stale."""
    sample = Sample(SamplePaths((tmp_path / "s1").as_posix()))
    sample.stale.clear()
    return sample


def files_in(directory) -> list[str]:
    return sorted(path.name for path in directory.iterdir())


def rings_features(years=(2022,)):
    return pd.DataFrame(
        {
            "RBXY": [BOUNDARY] * len(years),
            "YEAR": list(years),
            "cells_above": [50] * len(years),
        }
    )


def save(snapshot):
    outcome = run_job_sync(Job("save", save_sample, args=(snapshot,)))
    assert outcome.status is JobStatus.SUCCEEDED, outcome.error
    return outcome.result


# -- The saving job --


def test_only_the_unsaved_parts_are_written(sample, tmp_path):
    cells = np.zeros((10, 10), dtype=np.uint8)

    sample.layer_changed(Part.RINGS)
    sample.stale.clear()
    save(
        sample.snapshot(
            cells=cells, rings=rings_features(), image_shape=(10, 10)
        )
    )
    assert files_in(tmp_path) == ["s1.rings.svg"]

    sample.dirty.clear()
    sample.set({Key.SAMPLE_TYPE: "conifer"})
    save(sample.snapshot(cells=cells))
    assert files_in(tmp_path) == ["s1.metadata.json", "s1.rings.svg"]
    saved = json.loads((tmp_path / "s1.metadata.json").read_text())
    assert saved["sample_type"] == "conifer"


def test_measurement_files_follow_the_sample(sample, tmp_path):
    sample.set_measurements(
        Measurements(
            cells=pd.DataFrame({"CID": [1], "LA": [12.3]}),
            rings=pd.DataFrame({"YEAR": [2022], "MRW": [1.5]}),
            cwt={"circles": []},
        )
    )
    snapshot = sample.snapshot()
    save(snapshot)
    sample.saved(snapshot)
    assert files_in(tmp_path) == [
        "s1.cells_table.csv",
        "s1.cwt.json",
        "s1.rings_table.csv",
    ]

    # The cells changed: the measurements are kept (out of date), not
    # rewritten (unchanged since the last save)
    (tmp_path / "s1.rings_table.csv").write_text("kept")
    sample.layer_changed(Part.CELLS)
    sample.stale.clear()
    save(sample.snapshot(cells=np.zeros((10, 10), dtype=np.uint8)))
    assert files_in(tmp_path) == [
        "s1.cells.png",
        "s1.cells_table.csv",
        "s1.cwt.json",
        "s1.rings_table.csv",
    ]
    assert (tmp_path / "s1.rings_table.csv").read_text() == "kept"


def test_stale_outputs_are_drawn_from_the_snapshot(sample):
    scan = np.zeros((10, 10, 3), dtype=np.uint8)
    cells = np.zeros((10, 10), dtype=np.uint8)
    rings = rings_features()
    sample.stale.update(Output)
    with (
        patch.object(_operations, "save_sample_annotated_image") as annotate,
        patch.object(
            _operations,
            "render_reference_plot",
            return_value=("RAL16A", "Reference plot (RAL16A, best match)"),
        ) as plot,
    ):
        values = save(
            sample.snapshot(
                cells=cells, rings=rings, image_shape=(10, 10), scan=scan
            )
        )

    args, kwargs = annotate.call_args
    assert args[1] is rings
    assert kwargs["cells_data"] is cells and kwargs["scan_data"] is scan
    assert plot.call_args.args[2] == 10  # the image width
    # The best matching series is stored with the plot
    assert values == {Key.REFERENCE_SERIES: "RAL16A"}
    saved = json.loads(sample.paths.metadata.read_text())
    assert saved["reference_series"] == "RAL16A"


def test_without_rings_no_output_is_drawn(sample, tmp_path):
    sample.stale.update(Output)
    with patch.object(_operations, "save_sample_annotated_image") as annotate:
        assert save(sample.snapshot()) == {}
    annotate.assert_not_called()
    assert files_in(tmp_path) == []


# -- start_saving --


def test_without_a_sample_nothing_is_saved(viewer, messages):
    assert start_saving(viewer) is None
    assert messages == ["No image is open."]


def test_nothing_to_save_is_reported(viewer, sample, messages):
    Workspace.of(viewer).sample = sample
    assert start_saving(viewer) is None
    assert messages == ["Nothing to save."]


def test_the_sample_is_saved(viewer, sample, sync_runner, messages, tmp_path):
    ws = Workspace.of(viewer)
    ws.sample = sample
    ws.add_labels(Kind.CELLS, np.zeros((10, 10), dtype=np.uint8))
    sample.stale.clear()

    handle = start_saving(viewer)

    assert handle.status is JobStatus.SUCCEEDED
    assert messages == ["Saved s1."]
    assert not sample.is_unsaved
    assert files_in(tmp_path) == ["s1.cells.png"]


def test_failed_save_is_reported_and_the_sample_stays_unsaved(
    viewer, sample, sync_runner, messages, monkeypatch
):
    Workspace.of(viewer).sample = sample
    sample.set({Key.SAMPLE_TYPE: "conifer"})

    def failing_save(snapshot):
        yield Progress(0, 1)
        raise OSError("disk full")

    monkeypatch.setattr(f"{ACTIONS}.save_sample", failing_save)
    errors = []
    monkeypatch.setattr(_runner, "show_error", errors.append)

    handle = start_saving(viewer)
    assert handle.status is JobStatus.FAILED
    assert errors == ["Saving failed: disk full"]
    assert messages == []  # no "Saved ..." message
    assert sample.dirty == {Part.METADATA}


# -- The widget --


def test_the_save_button_saves_the_sample(viewer, sample, monkeypatch):
    Workspace.of(viewer).sample = sample
    sample.set({Key.SAMPLE_TYPE: "conifer"})  # something to save
    started = []
    save = JobHandle(Job("Saving", lambda: None))
    monkeypatch.setattr(
        _samples_saving_widget,
        "start_saving",
        lambda viewer: started.append(viewer) or save,
    )
    widget = SamplesSavingWidget(viewer)

    widget._save_button._button.native.click()

    assert started == [viewer]


def shown_lights(widget) -> dict[str, str]:
    """The color shown next to each file label, as on screen."""
    grid = widget._grid
    shown = {}
    for index in range(0, grid.count(), 2):
        light = grid.itemAt(index).widget()
        name = grid.itemAt(index + 1).widget()
        shown[name.text()] = light.styleSheet()
    return shown


def test_without_a_sample_no_file_is_shown(viewer):
    widget = SamplesSavingWidget(viewer)

    assert widget.states == {}
    assert not widget._lights.isVisibleTo(widget.native)
    assert widget._empty.isVisibleTo(widget.native)
    assert not widget._save_button.enabled


def test_a_saved_sample_shows_its_files(viewer, sample, tmp_path):
    (tmp_path / "s1.metadata.json").write_text("{}")
    (tmp_path / "s1.cells.png").write_bytes(b"")
    ws = Workspace.of(viewer)
    ws.sample = sample
    widget = SamplesSavingWidget(viewer)

    assert widget.states == {
        "Cells": FileState.SAVED,
        "Rings": FileState.MISSING,
        "Metadata": FileState.SAVED,
        "Cells table": FileState.MISSING,
        "Rings table": FileState.MISSING,
        "CWT circles": FileState.MISSING,
        "Annotated image": FileState.MISSING,
        "Reference plot": FileState.MISSING,
    }
    assert widget._lights.isVisibleTo(widget.native)
    assert not widget._empty.isVisibleTo(widget.native)
    assert not widget._save_button.enabled  # nothing to save


def test_the_lights_follow_the_sample(viewer, sample, tmp_path):
    ws = Workspace.of(viewer)
    ws.sample = sample
    widget = SamplesSavingWidget(viewer)
    saved_color = _samples_saving_widget.LIGHTS[FileState.SAVED][1]
    unsaved_color = _samples_saving_widget.LIGHTS[FileState.UNSAVED][1]

    # A new cells layer: unsaved, Save enabled
    ws.add_labels(Kind.CELLS, np.zeros((10, 10), dtype=np.uint8))
    assert widget.states["Cells"] is FileState.UNSAVED
    assert unsaved_color in shown_lights(widget)["Cells"]
    assert widget._save_button.enabled

    # Saved: green, nothing left to save
    (tmp_path / "s1.cells.png").write_bytes(b"")
    sample.saved(sample.snapshot(), {})
    assert widget.states["Cells"] is FileState.SAVED
    assert saved_color in shown_lights(widget)["Cells"]
    assert not widget._save_button.enabled


def test_new_measurements_are_unsaved(viewer, sample):
    Workspace.of(viewer).sample = sample
    widget = SamplesSavingWidget(viewer)

    sample.set_measurements(
        Measurements(cells=pd.DataFrame({"ID": [1]}), rings=None, cwt=None)
    )

    assert widget.states["Cells table"] is FileState.UNSAVED
    assert widget.states["Rings table"] is FileState.MISSING
    assert widget._save_button.enabled


def test_measurements_of_changed_cells_are_out_of_date(viewer, tmp_path):
    (tmp_path / "s1.cells_table.csv").write_text("ID;YEAR\n1;2022\n")
    (tmp_path / "s1.cwt.json").write_text("{}")
    cells_data = np.zeros((10, 10), dtype=np.uint8)
    (tmp_path / "s1.metadata.json").write_text(
        json.dumps(
            {"measured_from": measurement_sources("cells", cells=cells_data)}
        )
    )
    sample = Sample(SamplePaths((tmp_path / "s1").as_posix()))
    sample.stale.clear()
    ws = Workspace.of(viewer)
    ws.sample = sample
    cells = ws._add(Kind.CELLS, Labels(cells_data), unsaved=False)
    widget = SamplesSavingWidget(viewer)
    assert widget.states["Cells table"] is FileState.SAVED
    assert widget.states["CWT circles"] is FileState.SAVED

    edited = cells_data.copy()
    edited[0, 0] = 1
    cells.data = edited

    assert widget.states["Cells table"] is FileState.OUTDATED
    assert widget.states["CWT circles"] is FileState.OUTDATED
    assert widget.states["Cells"] is FileState.UNSAVED
    assert "#f85149" in shown_lights(widget)["Cells table"]

    # Saved: the cells table stays red, nothing left to save
    (tmp_path / "s1.cells.png").write_bytes(b"")
    sample.saved(sample.snapshot(), {})
    assert widget.states["Cells table"] is FileState.OUTDATED
    assert not widget._save_button.enabled

    # Back as measured: green again
    cells.data = cells_data
    assert widget.states["Cells table"] is FileState.SAVED


def test_stale_outputs_are_unsaved_only_with_rings(viewer, sample):
    ws = Workspace.of(viewer)
    ws.sample = sample
    widget = SamplesSavingWidget(viewer)

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2020})
    # No rings to draw them from
    assert widget.states["Annotated image"] is FileState.MISSING

    ws.add_shapes(
        Kind.RINGS,
        [np.array(BOUNDARY)],
        shape_type="path",
        features=rings_features(),
    )
    assert widget.states["Annotated image"] is FileState.UNSAVED
    assert widget.states["Reference plot"] is FileState.UNSAVED
    assert widget.states["Metadata"] is FileState.UNSAVED
