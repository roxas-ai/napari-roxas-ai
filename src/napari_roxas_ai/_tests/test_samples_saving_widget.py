import json
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._workspace.file_names import Suffix
from napari_roxas_ai._job_runner import JobHandle, _runner
from napari_roxas_ai._jobs import Job, JobStatus, Progress, run_job_sync, run_to_end
from napari_roxas_ai._saving import (
    SamplesSavingWidget,
    _samples_saving_widget,
    start_saving,
)
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._workspace.files import annotated, reference_plot
from napari_roxas_ai._tests._sample_state import as_saved, show, unsaved
from napari_roxas_ai._workspace import (
    CELLS,
    CELLS_TABLE,
    CWT,
    METADATA,
    RINGS,
    RINGS_TABLE,
    SCAN,
    AnnotatedImageFile,
    Drawn,
    FileState,
    Key,
    ReferencePlotFile,
    Rings,
    Sample,
    SamplePaths,
    Workspace,
    built_from,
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
    """A sample without files."""
    return run_to_end(Sample.read(SamplePaths((tmp_path / "s1").as_posix())))


@pytest.fixture
def drawn(monkeypatch):
    """Drawing records what it draws, instead of drawing."""
    calls = []

    def draw(file, snapshot):
        calls.append(file.name)
        return Drawn("")

    for kind in (AnnotatedImageFile, ReferencePlotFile):
        monkeypatch.setattr(kind, "draw", draw)
    return calls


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


# What segmentation records (the cells made from a scan the sample
# doesn't have open)
SEGMENTED = built_from(CELLS, {SCAN: "scan"})


def save(snapshot):
    outcome = run_job_sync(Job("save", save_sample, args=(snapshot,)))
    assert outcome.status is JobStatus.SUCCEEDED, outcome.error
    return outcome.result


# -- The saving job --


def test_only_what_the_files_dont_hold_is_written(sample, tmp_path, drawn):
    cells = np.zeros((10, 10), dtype=np.uint8)
    rings = rings_features()
    sample.set_content(CELLS, cells)
    as_saved(sample, CELLS)
    sample.set_content(RINGS, Rings.of(rings, (10, 10)))

    result = save(sample.snapshot())

    # The rings, and the reference plot drawn from them (the annotated image
    # needs a scan); the metadata records what it was drawn from
    assert drawn == ["reference_plot"]
    assert files_in(tmp_path) == [f"s1{Suffix.METADATA.value}", f"s1{Suffix.RINGS.value}"]
    assert set(result.written) == {RINGS, METADATA}
    stored = json.loads((tmp_path / f"s1{Suffix.METADATA.value}").read_text())
    assert stored["built_from"]["reference_plot"]["rings"] == (
        RINGS.fingerprint(Rings.of(rings))
    )

    sample.saved(result)
    assert not sample.is_unsaved


def test_measurement_files_are_written_and_never_removed(
    sample, tmp_path, drawn
):
    sample.set_content(CELLS_TABLE, pd.DataFrame({"CID": [1], "LA": [12.3]}))
    sample.set_content(
        RINGS_TABLE, pd.DataFrame({"YEAR": [2022], "MRW": [1.5]})
    )
    sample.set_content(CWT, {"circles": []})
    sample.saved(save(sample.snapshot()))
    assert files_in(tmp_path) == [
        f"s1{Suffix.CELLS_TABLE.value}",
        f"s1{Suffix.CWT.value}",
        f"s1{Suffix.METADATA.value}",
        f"s1{Suffix.RINGS_TABLE.value}",
    ]
    assert not sample.is_unsaved

    # Measured again: only what changed is written
    (tmp_path / f"s1{Suffix.RINGS_TABLE.value}").write_text("kept")
    sample.set_content(CELLS_TABLE, pd.DataFrame({"CID": [1], "LA": [20.0]}))
    assert unsaved(sample) == {CELLS_TABLE}
    sample.saved(save(sample.snapshot()))
    assert (tmp_path / f"s1{Suffix.RINGS_TABLE.value}").read_text() == "kept"
    assert "20.0" in (tmp_path / f"s1{Suffix.CELLS_TABLE.value}").read_text()


def test_rendered_files_are_drawn_from_the_snapshot(sample):
    scan = np.zeros((10, 10, 3), dtype=np.uint8)
    cells = np.zeros((10, 10), dtype=np.uint8)
    rings = rings_features()
    sample.set_content(SCAN, scan, fingerprint="scan")
    sample.set_content(CELLS, cells)
    sample.set_content(RINGS, Rings.of(rings, (10, 10)))
    as_saved(sample, CELLS, RINGS)
    with (
        patch.object(annotated, "save_sample_annotated_image") as annotate,
        patch.object(
            reference_plot,
            "render_reference_plot",
            return_value=("RAL16A", "xDating Plot (RAL16A, best match)"),
        ) as plot,
    ):
        result = save(sample.snapshot())

    # The rings as the sample holds them, dated by its year (undated here)
    features = Rings.of(rings, (10, 10)).features(None)
    args, kwargs = annotate.call_args
    assert args[1].equals(features)
    assert kwargs["cells_data"] is cells and kwargs["scan_data"] is scan
    assert plot.call_args.args[1].equals(features)
    assert plot.call_args.args[2] == 10  # the image width
    # The best matching series is stored with the plot, which is recorded as
    # drawn against it
    assert result.values == {Key.REFERENCE_SERIES: "RAL16A"}
    stored = json.loads(sample.paths.metadata.read_text())
    assert stored["reference_series"] == "RAL16A"

    sample.saved(result)
    assert sample.metadata[Key.REFERENCE_SERIES] == "RAL16A"
    assert result.drawn["reference_plot"]["reference_series"] == (
        sample.metadata.fingerprint(Key.REFERENCE_SERIES)
    )
    assert not sample.is_unsaved


def test_without_rings_nothing_is_drawn(sample, tmp_path, drawn):
    result = save(sample.snapshot())
    assert drawn == []
    assert files_in(tmp_path) == []
    assert result.written == {}


# -- start_saving --


def test_without_a_sample_nothing_is_saved(viewer, messages):
    assert start_saving(viewer) is None
    assert messages == ["No image is open."]


def test_nothing_to_save_is_reported(viewer, sample, messages):
    Workspace.of(viewer).show(sample)
    assert start_saving(viewer) is None
    assert messages == ["Nothing to save."]


def test_the_sample_is_saved(viewer, sample, sync_runner, messages, tmp_path):
    ws = Workspace.of(viewer)
    ws.show(sample)
    show(viewer, CELLS, np.zeros((10, 10), dtype=np.uint8))

    handle = start_saving(viewer)

    assert handle.status is JobStatus.SUCCEEDED
    assert messages == ["Saved s1."]
    assert not sample.is_unsaved
    # The metadata records what the cells file holds
    assert files_in(tmp_path) == [f"s1{Suffix.CELLS.value}", f"s1{Suffix.METADATA.value}"]
    stored = json.loads((tmp_path / f"s1{Suffix.METADATA.value}").read_text())
    assert stored["written"] == {"cells": sample.fingerprint(CELLS)}


def test_failed_save_is_reported_and_the_sample_stays_unsaved(
    viewer, sample, sync_runner, messages, monkeypatch
):
    Workspace.of(viewer).show(sample)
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
    assert unsaved(sample) == {METADATA}


# -- The widget --


def test_the_save_button_saves_the_sample(viewer, sample, monkeypatch):
    Workspace.of(viewer).show(sample)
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
    """The style of the light next to each file label, as on screen."""
    grid = widget._lights._grid
    shown = {}
    for index in range(0, grid.count(), 2):
        light = grid.itemAt(index).widget()
        name = grid.itemAt(index + 1).widget()
        shown[name.text()] = light.styleSheet()
    return shown


def color(state) -> str:
    return _samples_saving_widget.LIGHTS[state][1]


def test_without_a_sample_no_file_is_shown(viewer):
    widget = SamplesSavingWidget(viewer)

    assert widget.states == {}
    assert not widget._lights.isVisibleTo(widget.native)
    assert widget._empty.isVisibleTo(widget.native)
    assert not widget._save_button.enabled


def test_a_saved_sample_shows_its_files(viewer, tmp_path):
    paths = SamplePaths((tmp_path / "s1").as_posix())
    cells = np.zeros((4, 4), dtype=np.uint8)
    CELLS.write(paths, cells)
    (tmp_path / f"s1{Suffix.METADATA.value}").write_text(
        json.dumps(
            {
                "built_from": SEGMENTED,
                "written": {"cells": CELLS.fingerprint(cells)},
            }
        )
    )
    Workspace.of(viewer).show(run_to_end(Sample.read(paths)))
    widget = SamplesSavingWidget(viewer)

    assert widget.states == {
        "Input Image": FileState.MISSING,
        "Cells Image": FileState.SAVED,
        "Rings Image": FileState.MISSING,
        "Metadata": FileState.SAVED,
        "Cells Data": FileState.MISSING,
        "CWT Circles": FileState.MISSING,
        "Rings Data": FileState.MISSING,
        "Annotated Image": FileState.MISSING,
        "xDating Plot": FileState.MISSING,
    }
    assert widget._lights.isVisibleTo(widget.native)
    assert not widget._empty.isVisibleTo(widget.native)
    assert not widget._save_button.enabled  # nothing to save


def test_the_lights_follow_the_sample(viewer, sample, sync_runner):
    ws = Workspace.of(viewer)
    ws.show(sample)
    widget = SamplesSavingWidget(viewer)

    # A new cells layer: unsaved, Save enabled
    show(viewer, CELLS, np.zeros((10, 10), dtype=np.uint8))
    sample.built(SEGMENTED)
    assert widget.states["Cells Image"] is FileState.UNSAVED
    assert color(FileState.UNSAVED) in shown_lights(widget)["Cells Image"]
    assert widget._save_button.enabled

    # Saved: green, nothing left to save
    start_saving(viewer)
    assert widget.states["Cells Image"] is FileState.SAVED
    assert color(FileState.SAVED) in shown_lights(widget)["Cells Image"]
    assert not widget._save_button.enabled


def test_new_measurements_are_unsaved(viewer, sample):
    Workspace.of(viewer).show(sample)
    widget = SamplesSavingWidget(viewer)

    sample.set_content(CELLS_TABLE, pd.DataFrame({"ID": [1]}))
    sample.built(built_from(CELLS_TABLE, {}))  # as measuring records

    assert widget.states["Cells Data"] is FileState.UNSAVED
    assert widget.states["Rings Data"] is FileState.MISSING
    assert widget._save_button.enabled


def test_measurements_of_changed_cells_are_out_of_date(
    viewer, tmp_path, sync_runner
):
    cells_data = np.zeros((10, 10), dtype=np.uint8)
    (tmp_path / f"s1{Suffix.CELLS_TABLE.value}").write_text("ID;YEAR\n1;2022\n")
    (tmp_path / f"s1{Suffix.CWT.value}").write_text("{}")
    measured_from = {CELLS: CELLS.fingerprint(cells_data)}
    (tmp_path / f"s1{Suffix.METADATA.value}").write_text(
        json.dumps(
            {
                "built_from": {
                    **SEGMENTED,
                    **built_from(CELLS_TABLE, measured_from),
                    **built_from(CWT, measured_from),
                },
                # As measuring wrote them
                "written": {
                    name: CWT.fingerprint_bytes(
                        (tmp_path / f"s1{suffix}").read_bytes()
                    )
                    for name, suffix in (
                        ("cells_table", Suffix.CELLS_TABLE.value),
                        ("cwt", Suffix.CWT.value),
                    )
                },
            }
        )
    )
    ws = Workspace.of(viewer)
    ws.show(run_to_end(Sample.read(SamplePaths((tmp_path / "s1").as_posix()))))
    show(viewer, CELLS, cells_data)
    as_saved(ws.sample)
    widget = SamplesSavingWidget(viewer)
    assert widget.states["Cells Data"] is FileState.SAVED
    assert widget.states["CWT Circles"] is FileState.SAVED

    edited = cells_data.copy()
    edited[0, 0] = 1
    ws.sample.set_content(CELLS, edited)

    assert widget.states["Cells Data"] is FileState.OUTDATED
    assert widget.states["CWT Circles"] is FileState.OUTDATED
    assert widget.details["Cells Data"] == "measure again: the cells changed"
    assert widget.states["Cells Image"] is FileState.UNSAVED
    assert color(FileState.OUTDATED) in shown_lights(widget)["Cells Data"]

    # Saved: the cells table stays red, nothing left to save
    start_saving(viewer)
    assert widget.states["Cells Data"] is FileState.OUTDATED
    assert not widget._save_button.enabled

    # Back as measured: green again (the cells unsaved)
    ws.sample.set_content(CELLS, cells_data)
    assert widget.states["Cells Data"] is FileState.SAVED


def test_rendered_files_are_orange_when_save_redraws_them(viewer, sample):
    ws = Workspace.of(viewer)
    ws.show(sample)
    widget = SamplesSavingWidget(viewer)

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2020})
    # No rings to draw them from
    assert widget.states["xDating Plot"] is FileState.MISSING

    show(viewer, RINGS, Rings.of(rings_features(), (10, 10)))
    assert widget.states["xDating Plot"] is FileState.REDRAWN
    # Yellow, like unsaved: either way Save brings it up to date
    assert color(FileState.UNSAVED) in shown_lights(widget)["xDating Plot"]
    # Without a scan, no annotated image
    assert widget.states["Annotated Image"] is FileState.MISSING
    assert widget._save_button.enabled
