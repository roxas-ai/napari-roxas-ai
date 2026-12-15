"""The batch measure & update widget and its operation."""

import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._job_runner import _runner
from napari_roxas_ai._jobs import Job, JobStatus, Message, run_job_sync
from napari_roxas_ai._measurements import _batch_operations as operations
from napari_roxas_ai._measurements import _batch_sample_measurements as module
from napari_roxas_ai._settings import DEFAULT_SETTINGS, SettingsManager
from napari_roxas_ai._workspace import (
    NO_REFERENCE_SERIES,
    METADATA,
    RINGS,
    Key,
    AnnotatedImageFile,
    Drawn,
    Rings,
    RingsFile,
    SamplePaths,
    SampleSnapshot,
)
from napari_roxas_ai._workspace.files import reference_plot

IMAGE_WIDTH = 10
SPATIAL_RESOLUTION = 1.0
OUTMOST_YEAR = 2000


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """An isolated settings.json, so the tests never touch the real one."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(DEFAULT_SETTINGS, indent=4), encoding="utf-8")
    monkeypatch.setattr(SettingsManager, "_instance", None)
    monkeypatch.setattr(SettingsManager, "_settings_file", path)
    manager = SettingsManager()
    manager.set("project_directory", str(tmp_path))
    monkeypatch.setattr(module, "settings", manager)
    return manager


def _touch_sample(directory, name, cells=True, rings=True):
    directory.mkdir(parents=True, exist_ok=True)
    if cells:
        (directory / f"{name}.cells.png").touch()
    if rings:
        (directory / f"{name}.rings.svg").touch()
    return str(directory / name)


@pytest.fixture
def widget(settings, tmp_path, qtbot):
    _touch_sample(tmp_path, "A")
    _touch_sample(tmp_path / "sub", "B", cells=False)
    _touch_sample(tmp_path, "C", rings=False)
    w = module.BatchSampleMeasurementsWidget(MagicMock())
    qtbot.addWidget(w.native)
    # Children only report visible once their window is shown
    w.show()
    return w


# --- Widget -----------------------------------------------------------------


def test_files_written_by_other_widgets_are_listed(widget, tmp_path):
    """Samples segmented while the widget is open appear without reopening it."""
    from napari_roxas_ai._utils._project_files_events import (
        notify_project_files_changed,
    )

    widget._handpick_files_checkbox.value = True
    widget._file_select_widget.value = ["A"]
    _touch_sample(tmp_path, "D")

    notify_project_files_changed(tmp_path)

    assert str(tmp_path / "D") in widget.samples
    assert "D" in widget._file_select_widget.choices
    # The manual selection is kept
    assert widget._file_select_widget.value == ["A"]


def test_files_written_to_another_project_are_ignored(widget, tmp_path):
    from napari_roxas_ai._utils._project_files_events import (
        notify_project_files_changed,
    )

    _touch_sample(tmp_path, "D")
    notify_project_files_changed(tmp_path / "other")

    assert str(tmp_path / "D") not in widget.samples


def test_long_project_directory_is_elided_to_40_characters():
    path = "C:/Users/vonarx/Desktop/" + "x" * 60 + "/ROXAS AI"
    elided = module._elide_path(path)
    assert len(elided) == 40
    assert elided.startswith("C:/Users/vonarx/")
    assert elided.endswith("/ROXAS AI")
    assert "…" in elided


def test_layout_follows_the_mockup(widget):
    assert widget._project_directory_label.value == "Project Directory:"
    # File selection first, then what to do, then the buttons
    rows = list(widget)
    order = [
        widget._project_directory_row,
        widget._handpick_files_checkbox,
        widget._file_selection_container,
        widget._reverse_selection_button,
        widget._measure_cells_checkbox,
        widget._measure_rings_checkbox,
        widget._update_annotated_checkbox,
        widget._update_reference_checkbox,
        widget._check_settings_button,
        widget._run_analysis_button,
    ]
    assert [rows.index(w) for w in order] == sorted(
        rows.index(w) for w in order
    )

    texts = [
        widget._measure_cells_checkbox.text,
        widget._measure_rings_checkbox.text,
        widget._update_annotated_checkbox.text,
        widget._update_reference_checkbox.text,
        widget._handpick_files_checkbox.text,
        widget._check_settings_button.text,
    ]
    assert texts == [
        "Measure Cells",
        "Measure Rings",
        "Update Annotated image",
        "Update Crossdating Reference Files",
        "Manually Select Files To Process:",
        "Check Settings",
    ]
    assert widget._run_analysis_button.text == "Measure && Update"
    assert widget._file_selection_container.visible
    assert widget._reverse_selection_button.visible


def test_updates_are_locked_on_while_measuring(widget):
    for checkbox in (
        widget._update_annotated_checkbox,
        widget._update_reference_checkbox,
    ):
        assert checkbox.value
        assert not checkbox.enabled

    # One measurement is enough to keep them locked
    widget._measure_cells_checkbox.value = False
    assert not widget._update_annotated_checkbox.enabled

    # Without measurements they can be chosen freely
    widget._measure_rings_checkbox.value = False
    assert widget._update_annotated_checkbox.enabled
    assert widget._update_reference_checkbox.enabled
    widget._update_annotated_checkbox.value = False
    assert widget._update_reference_checkbox.value

    # Measuring again locks them on again
    widget._measure_rings_checkbox.value = True
    assert widget._update_annotated_checkbox.value
    assert not widget._update_annotated_checkbox.enabled


def test_run_button_needs_something_to_do(widget):
    widget._measure_cells_checkbox.value = False
    widget._measure_rings_checkbox.value = False
    widget._update_annotated_checkbox.value = False
    assert widget._run_analysis_button.enabled
    widget._update_reference_checkbox.value = False
    assert not widget._run_analysis_button.enabled
    widget._update_annotated_checkbox.value = True
    assert widget._run_analysis_button.enabled


def test_samples_with_a_cells_or_rings_file_are_listed(widget, tmp_path):
    assert set(widget.samples) == {
        str(tmp_path / "A"),
        str(tmp_path / "sub" / "B"),
        str(tmp_path / "C"),
    }
    assert widget.samples[str(tmp_path / "C")]["rings"] is None


def test_manual_selection_and_reverse_selection(widget, tmp_path):
    assert widget._handpick_files_checkbox.value is True
    assert widget._handpick_files_checkbox.text.endswith(":")
    assert widget._file_selection_container.visible
    assert widget._reverse_selection_button.visible
    assert list(widget._file_select_widget.choices) == ["A", "C", "sub/B"]

    widget._file_select_widget.value = ["A"]
    assert list(widget._get_selected_samples()) == [str(tmp_path / "A")]

    widget._reverse_file_selection()
    assert set(widget._file_select_widget.value) == {"C", "sub/B"}
    assert set(widget._get_selected_samples()) == {
        str(tmp_path / "C"),
        str(tmp_path / "sub" / "B"),
    }

    widget._handpick_files_checkbox.value = False
    assert (
        widget._handpick_files_checkbox.text
        == "Manually Select Files To Process"
    )
    assert not widget._file_selection_container.visible
    assert len(widget._get_selected_samples()) == 3


def test_file_list_is_refilled_not_replaced(widget, settings, tmp_path):
    """
    A replaced list would be left to the garbage collector, which may destroy
    it in the worker thread and crash napari (Qt timers of the main thread).
    """
    widget._handpick_files_checkbox.value = True
    file_list = widget._file_select_widget

    _touch_sample(tmp_path, "D")
    widget._refresh_file_list()
    widget._handpick_files_checkbox.value = False
    widget._handpick_files_checkbox.value = True

    assert widget._file_select_widget is file_list
    assert "D" in file_list.choices
    assert list(widget._file_selection_container) == [file_list]


def test_file_list_choices_retained_on_reset_choices_or_docking(
    widget, make_napari_viewer
):
    """napari calls reset_choices() when adding dock widgets."""
    assert len(widget._file_select_widget.choices) > 0
    widget._file_select_widget.reset_choices()
    assert len(widget._file_select_widget.choices) > 0


def test_check_settings_opens_the_measurement_settings(widget):
    with patch.object(module.SettingsWidget, "open_floating") as open_floating:
        widget._open_settings()
    open_floating.assert_called_once_with(
        widget._viewer, section_name="measurements"
    )


# --- Operation --------------------------------------------------------------


def _measurer(**kwargs):
    options = dict(
        measure_cells=False,
        measure_rings=False,
        update_annotated_images=False,
        update_reference_plots=False,
    )
    options.update(kwargs)
    return operations.BatchMeasurer({}, **options)


def _write_metadata(
    stem, sample_name="S1", reference_series=NO_REFERENCE_SERIES
):
    """The metadata file of the sample ``stem`` (without a reference series
    if it is None)."""
    metadata = {
        "sample_name": sample_name,
        "spatial_resolution": SPATIAL_RESOLUTION,
        "rings_outmost_complete_year": OUTMOST_YEAR,
    }
    if reference_series is not None:
        metadata["reference_series"] = reference_series
    paths = SamplePaths(stem)
    paths.metadata.write_text(json.dumps(metadata), encoding="utf-8")
    return paths


def _stored_reference(paths):
    metadata = json.loads(paths.metadata.read_text(encoding="utf-8"))
    return metadata.get("reference_series")


def _rings(widths):
    """Rings as their file keeps them, with the given ring widths (µm):
    straight boundaries, one ring width apart."""
    rows = np.cumsum(np.asarray(widths, dtype=float)) * SPATIAL_RESOLUTION
    boundaries = [[[row, 0.0], [row, float(IMAGE_WIDTH)]] for row in rows]
    return Rings(boundaries, (int(rows[-1]) + 10, IMAGE_WIDTH))


def _sample(paths, rings):
    """What batch measurement draws from: the sample's metadata and
    ``rings``."""
    return SampleSnapshot(paths, {METADATA: METADATA.read(paths), RINGS: rings})


@pytest.fixture
def sample_widths():
    rng = np.random.default_rng(0)
    return rng.uniform(50, 150, 20)


@pytest.fixture
def project(tmp_path, settings, sample_widths):
    """A project with a crossdating file in its root and a sample below it."""
    rng = np.random.default_rng(1)
    years = np.arange(1950, 2011)
    noise = pd.Series(rng.uniform(50, 150, len(years)), index=years)
    match = noise.copy()
    match.loc[OUTMOST_YEAR - len(sample_widths) + 1 : OUTMOST_YEAR] = (
        sample_widths
    )
    other = pd.Series(rng.uniform(50, 150, len(years)), index=years)
    table = pd.DataFrame({"OTHER": other, "S1": match}, index=years)
    table.index.name = "YEAR"
    table.to_csv(tmp_path / "ref.crossdating.txt", sep="\t")

    sample_dir = tmp_path / "trees"
    sample_dir.mkdir()
    return str(sample_dir / "S1")


def test_reference_plot_uses_the_stored_series(project, sample_widths):
    paths = _write_metadata(project, reference_series="OTHER")
    with patch.object(reference_plot, "save_crossdating_plot") as save:
        _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    plot_df, reference_name, image_id, out_path = save.call_args.args
    assert reference_name == "OTHER"
    assert image_id == "S1"
    assert Path(out_path).parts[-2:] == ("trees", "S1_ReferenceSeries.jpg")
    # Dated by the outmost complete ring year of the metadata
    assert plot_df["layer_series"].dropna().index.max() == OUTMOST_YEAR


def test_reference_plot_without_stored_series_uses_the_matching_name(
    project, sample_widths
):
    paths = _write_metadata(project)
    with patch.object(reference_plot, "save_crossdating_plot") as save:
        task = _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    assert save.call_args.args[1] == "S1"
    assert task == "Reference plot (S1, best match)"
    assert _stored_reference(paths) == "S1"


def test_reference_plot_with_unknown_stored_series_uses_the_matching_name(
    project, sample_widths
):
    paths = _write_metadata(project, reference_series="GONE")
    with patch.object(reference_plot, "save_crossdating_plot") as save:
        _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    assert save.call_args.args[1] == "S1"
    assert _stored_reference(paths) == "S1"


def test_reference_plot_without_matching_series_is_skipped(
    project, sample_widths
):
    # Sample named "UNMATCHED" does not match columns "OTHER" or "S1"
    paths = _write_metadata(
        str(Path(project).parent / "UNMATCHED"),
        sample_name="UNMATCHED",
        reference_series=None,
    )
    with patch.object(reference_plot, "save_crossdating_plot") as save:
        task = _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    save.assert_not_called()
    assert task == "Reference plot skipped (no matching reference series)"
    assert _stored_reference(paths) == NO_REFERENCE_SERIES


def test_reference_plot_is_skipped_without_crossdating_file(
    tmp_path, settings, sample_widths
):
    paths = _write_metadata(str(tmp_path / "S1"), reference_series=None)
    with (
        patch.object(reference_plot, "save_crossdating_plot") as save,
        patch.object(reference_plot, "find_crossdating_files", return_value=[]),
    ):
        task = _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    save.assert_not_called()
    assert task == "Reference plot skipped (no crossdating file)"
    assert _stored_reference(paths) == NO_REFERENCE_SERIES


def test_reference_plot_is_written(project, sample_widths, tmp_path):
    paths = _write_metadata(project)
    _measurer()._update_reference_plot(_sample(paths, _rings(sample_widths)))
    assert (tmp_path / "trees" / "S1_ReferenceSeries.jpg").exists()


def _measure_samples(stems, should_cancel=None, **options):
    """Run the batch on rings-only samples; returns the outcome and messages."""
    samples = {
        stem: {"cells": None, "rings": f"{stem}.rings.svg"}
        for stem in stems
    }
    outcome = run_job_sync(
        Job(
            "Batch measuring",
            operations.measure_samples,
            args=({}, samples),
            kwargs=options,
        ),
        should_cancel=should_cancel,
    )
    messages = [e.text for e in outcome.events if isinstance(e, Message)]
    return outcome, messages


def test_updates_without_measurements_read_the_rings_file(tmp_path, settings):
    rings = _rings(np.full(10, 100.0))
    stem = str(tmp_path / "S1")
    with (
        patch.object(
            RingsFile, "read", autospec=True, return_value=rings
        ) as read,
        patch.object(
            AnnotatedImageFile,
            "draw",
            autospec=True,
            return_value=Drawn("Annotated image"),
        ) as annotate,
        patch.object(
            operations.BatchMeasurer, "_update_reference_plot"
        ) as reference,
    ):
        _measure_samples(
            [stem],
            measure_cells=False,
            measure_rings=False,
            update_annotated_images=True,
            update_reference_plots=True,
        )

    read.assert_called_once()
    annotate.assert_called_once()
    assert annotate.call_args.args[1].paths == SamplePaths(stem)
    reference.assert_called_once()


def test_measured_rings_go_to_the_table_not_the_rings_file(
    tmp_path, settings
):
    """Measuring writes the rings table; the boundaries (the rings file)
    are not rewritten."""
    stem = str(tmp_path / "S1")
    paths = SamplePaths(stem)
    paths.metadata.write_text(
        json.dumps({"spatial_resolution": SPATIAL_RESOLUTION})
    )
    rings = _rings(np.full(3, 100.0))
    features = rings.features(None)
    measured = features.assign(MRW=[100.0] * 3)
    with (
        patch.object(RingsFile, "read", autospec=True, return_value=rings),
        patch.object(
            operations,
            "measure_sample",
            return_value=(pd.DataFrame(), measured, None, None),
        ),
    ):
        _measure_samples(
            [stem],
            measure_cells=False,
            update_annotated_images=False,
            update_reference_plots=False,
        )

    table = pd.read_csv(paths.rings_table, sep=";", encoding="utf-8-sig")
    assert list(table["MRW"]) == [100.0] * 3
    assert not paths.rings.exists()
    # What the rings table was measured from: the measured boundaries and
    # the metadata values the measurement took
    metadata = METADATA.read(paths)
    assert metadata[Key.SPATIAL_RESOLUTION] == SPATIAL_RESOLUTION
    assert Key.SAMPLE_TYPE not in metadata
    assert metadata[Key.BUILT_FROM] == {
        "rings_table": {
            "rings": RINGS.fingerprint(Rings.of(features)),
            "spatial_resolution": metadata.fingerprint(Key.SPATIAL_RESOLUTION),
            "sample_type": metadata.fingerprint(Key.SAMPLE_TYPE),
        }
    }


def test_the_annotated_image_is_drawn_from_the_rings_file(
    tmp_path, settings
):
    """After measuring too: measuring doesn't change the boundaries."""
    rings = _rings(np.full(10, 100.0))
    with (
        patch.object(
            operations.BatchMeasurer, "_measure", return_value="Rings"
        ),
        patch.object(RingsFile, "read", autospec=True, return_value=rings),
        patch.object(
            AnnotatedImageFile, "draw", autospec=True, return_value=Drawn("")
        ) as annotate,
    ):
        _measure_samples(
            [str(tmp_path / "S1")],
            measure_cells=False,
            measure_rings=True,
            update_annotated_images=True,
            update_reference_plots=False,
        )
    annotate.assert_called_once()
    assert annotate.call_args.args[1].content(RINGS) is rings


def test_each_processed_file_is_reported(tmp_path, settings):
    """Each sample is reported as an info message, as in batch detection."""
    with (
        patch.object(
            operations.BatchMeasurer,
            "_measure",
            side_effect=["Rings", RuntimeError("broken")],
        ),
        patch.object(
            operations.BatchMeasurer,
            "_update_annotated_image",
            return_value="Annotated image",
        ),
        patch.object(
            operations.BatchMeasurer,
            "_update_reference_plot",
            return_value="Reference plot (A)",
        ),
    ):
        outcome, messages = _measure_samples(
            [str(tmp_path / "S1"), str(tmp_path / "S2")],
            measure_cells=False,
            measure_rings=True,
            update_annotated_images=True,
            update_reference_plots=True,
        )

    # A failing sample does not fail the batch
    assert outcome.status is JobStatus.SUCCEEDED
    assert messages == [
        "[Batch Measurements] [1/2] S1: Rings, Annotated image, Reference plot (A)",
        "[Batch Measurements] [2/2] Error processing S2: broken",
        "[Batch Measurements] Completed 1 of 2 file(s) successfully.",
    ]


def test_cancelling_stops_between_samples(tmp_path, settings):
    """The finished samples stay processed, the next ones are not started."""
    processed = []

    def process(self, stem, files):
        processed.append(Path(stem).name)
        return ["Rings"]

    with patch.object(operations.BatchMeasurer, "process", process):
        outcome, _ = _measure_samples(
            [str(tmp_path / name) for name in ("S1", "S2", "S3")],
            should_cancel=lambda: len(processed) == 1,
        )

    assert outcome.status is JobStatus.CANCELLED
    assert processed == ["S1"]


@pytest.fixture
def batch_widget(widget, sync_runner):
    """The widget, processing all samples of the project."""
    widget._handpick_files_checkbox.value = False
    return widget


def test_batch_processes_all_samples_and_reports_each(batch_widget):
    infos = []
    with (
        patch.object(
            operations.BatchMeasurer, "process", return_value=["Cells"]
        ),
        patch.object(_runner, "show_info", infos.append),
        patch.object(module, "show_info", infos.append),
    ):
        batch_widget._run_analysis_button.press()

    assert infos == [
        "Batch measure & update in progress...",
        "[Batch Measurements] [1/3] A: Cells",
        "[Batch Measurements] [2/3] C: Cells",
        "[Batch Measurements] [3/3] B: Cells",
        "[Batch Measurements] Completed 3 of 3 file(s) successfully.",
        "Batch measure & update complete",
    ]
    assert batch_widget._run_analysis_button.enabled


def test_failed_batch_reports_and_leaves_the_widget_usable(batch_widget):
    errors = []
    with (
        patch.object(
            operations,
            "get_software_version",
            side_effect=OSError("no version"),
        ),
        patch.object(_runner, "show_error", errors.append),
    ):
        batch_widget._run_analysis_button.press()

    assert errors == ["Batch measuring failed: no version"]
    assert batch_widget._run_analysis_button.enabled


def test_reference_plot_far_from_its_reference_is_saved(tmp_path):
    """
    A sample without overlap is plotted over the whole gap to its reference,
    which used to make the JPEG wider than its 65,535 pixel limit.
    """
    from napari_roxas_ai._crossdating._analysis._series import (
        build_crossdating_plot_df,
    )
    from napari_roxas_ai._crossdating._reference._plot_export import (
        MAX_REFERENCE_PLOT_WIDTH_PX,
        save_crossdating_plot,
    )

    reference_years = np.arange(400, 500)
    crossdating = pd.DataFrame(
        {"REF": np.linspace(50, 150, len(reference_years))},
        index=reference_years,
    )
    crossdating["average"] = crossdating["REF"]
    widths = pd.Series(np.full(20, 100.0), index=np.arange(9980, 10000))
    plot_df = build_crossdating_plot_df(crossdating, "REF", widths)

    out_path = save_crossdating_plot(
        plot_df, "REF", "S1", tmp_path / "S1_ReferenceSeries.jpg"
    )

    from PIL import Image

    with Image.open(out_path) as image:
        assert image.width <= MAX_REFERENCE_PLOT_WIDTH_PX
