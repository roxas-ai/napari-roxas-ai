import json
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
from PIL import Image
from qtpy.QtWidgets import QAbstractItemView, QMessageBox

from napari_roxas_ai._workspace.file_names import SCAN_SUFFIX, Suffix
from napari_roxas_ai._job_runner import JobHandle, _runner
from napari_roxas_ai._jobs import Job, Progress
from napari_roxas_ai._loading import _samples_loading_widget
from napari_roxas_ai._loading._samples_loading_widget import (
    MAX_PROJECT_DIRECTORY_CHARS,
    MAX_VISIBLE_IMAGE_ROWS,
    MIN_VISIBLE_IMAGE_ROWS,
    SamplesLoadingWidget,
    _elide_path,
)
from napari_roxas_ai._settings import DEFAULT_SETTINGS, SettingsManager
from napari_roxas_ai._workspace import Key, Sample, Workspace


@pytest.fixture
def settings(tmp_path, monkeypatch):
    """An isolated settings.json, so the tests never touch the real one."""
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(DEFAULT_SETTINGS, indent=4), encoding="utf-8")
    monkeypatch.setattr(SettingsManager, "_instance", None)
    monkeypatch.setattr(SettingsManager, "_settings_file", path)
    manager = SettingsManager()
    monkeypatch.setattr(_samples_loading_widget, "settings", manager)
    return manager


@pytest.fixture
def project(tmp_path):
    """A project directory with two prepared samples (a scan each)."""
    directory = tmp_path / "project"
    directory.mkdir()
    for name in ("sample_1", "sample_2"):
        (directory / f"{name}{Suffix.METADATA.value}").write_text("{}")
        Image.fromarray(np.zeros((5, 5), dtype=np.uint8)).save(
            directory / f"{name}{SCAN_SUFFIX}.png"
        )
    return directory


@pytest.fixture
def widget(make_napari_viewer, settings, project):
    settings.set("project_directory", str(project))
    return SamplesLoadingWidget(make_napari_viewer())


# --- SettingsManager listeners ---


def test_listener_is_called_with_the_new_value(settings):
    callback = MagicMock()
    settings.add_listener("project_directory", callback)

    settings.set("project_directory", "/a/b")

    callback.assert_called_once_with("/a/b")


def test_listener_is_not_called_when_the_value_stays_the_same(settings):
    settings.set("project_directory", "/a/b")
    callback = MagicMock()
    settings.add_listener("project_directory", callback)

    settings.set("project_directory", "/a/b")
    settings.set("processing.try_to_use_gpu", True)

    callback.assert_not_called()


def test_listener_follows_replace_and_reset(settings):
    callback = MagicMock()
    settings.add_listener("project_directory", callback)

    settings.replace({**settings.as_dict(), "project_directory": "/a/b"})
    settings.reset()

    assert [c.args for c in callback.call_args_list] == [("/a/b",), (None,)]


def test_failing_listener_does_not_stop_the_others(settings):
    broken = MagicMock(side_effect=RuntimeError("boom"))
    working = MagicMock()
    settings.add_listener("project_directory", broken)
    settings.add_listener("project_directory", working)

    settings.set("project_directory", "/a/b")

    working.assert_called_once_with("/a/b")


def test_listener_does_not_keep_its_owner_alive(settings):
    class Owner:
        calls = 0

        def on_change(self, value):
            Owner.calls += 1

    owner = Owner()
    settings.add_listener("project_directory", owner.on_change)
    del owner

    settings.set("project_directory", "/a/b")

    assert Owner.calls == 0


# --- Path eliding ---


def test_short_path_is_shown_as_is():
    assert _elide_path("C:/Users/vonarx/ROXAS AI") == "C:/Users/vonarx/ROXAS AI"


def test_long_path_is_elided_in_the_middle():
    path = "C:/Users/vonarx/Desktop/" + "x" * 80 + "/ROXAS AI"

    elided = _elide_path(path)

    assert len(elided) == MAX_PROJECT_DIRECTORY_CHARS
    assert elided.startswith("C:/Users/vonarx/")
    assert elided.endswith("/ROXAS AI")
    assert "…" in elided


# --- Widget ---


def test_widget_layout(widget, project):
    assert widget[0] is widget._project_directory_row
    assert widget._project_directory_row[0].value == "Project Directory:"
    assert widget._project_dialog_button.text == _elide_path(str(project))
    assert widget._project_dialog_button.tooltip == str(project)
    assert widget._samples_selection_row[0].value == "Available Images:"
    assert widget._load_samples_button.text == "Load Selected Image"
    assert not hasattr(widget, "_select_all_button")
    assert not hasattr(widget, "_reverse_selection_button")
    assert list(widget._sample_select_widget.choices) == ["sample_1", "sample_2"]


def test_long_project_directory_is_elided_with_full_tooltip(
    make_napari_viewer, settings, tmp_path
):
    directory = tmp_path / ("x" * 80)
    directory.mkdir()
    settings.set("project_directory", str(directory))

    widget = SamplesLoadingWidget(make_napari_viewer())

    assert len(widget._project_dialog_button.text) == MAX_PROJECT_DIRECTORY_CHARS
    assert widget._project_dialog_button.tooltip == str(directory)


def test_project_directory_changed_elsewhere_is_shown(widget, settings, tmp_path):
    other = tmp_path / "other"
    other.mkdir()
    (other / f"sample_3{Suffix.METADATA.value}").write_text("{}")

    settings.set("project_directory", str(other))

    assert widget.project_directory == str(other)
    assert widget._project_dialog_button.tooltip == str(other)
    assert list(widget._sample_select_widget.choices) == ["sample_3"]


def test_choosing_a_project_directory_stores_it_in_the_settings(
    widget, settings, tmp_path
):
    with patch.object(
        _samples_loading_widget.QFileDialog,
        "getExistingDirectory",
        return_value=str(tmp_path),
    ):
        widget._open_project_dialog()

    assert settings.get("project_directory") == str(tmp_path)
    assert widget.project_directory == str(tmp_path)
    on_disk = json.loads(settings.settings_file.read_text(encoding="utf-8"))
    assert on_disk["project_directory"] == str(tmp_path)


def test_only_one_image_can_be_selected(widget):
    assert (
        widget._sample_select_widget.native.selectionMode()
        == QAbstractItemView.SingleSelection
    )


@pytest.fixture
def answer(monkeypatch):
    """Answer the dialog with the button whose text is set in the returned
    dict."""
    state = {"button": None, "shown": 0}

    def fake_exec(box):
        state["shown"] += 1
        state["clicked"] = next(
            (b for b in box.buttons() if state["button"] in b.text()), None
        )

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(
        QMessageBox, "clickedButton", lambda box: state["clicked"]
    )
    return state


def _load(widget, name):
    widget._sample_select_widget.value = name
    widget._load_samples_button.press()


def _open_stem(widget):
    sample = Workspace.of(widget._viewer).sample
    return None if sample is None else Path(sample.paths.stem).name


def test_a_saved_image_is_replaced_without_asking(widget, sync_runner):
    _load(widget, "sample_1")

    _load(widget, "sample_2")  # a dialog would fail the test

    assert _open_stem(widget) == "sample_2"
    assert [layer.name for layer in widget._viewer.layers] == [
        "sample_2.scan"
    ]


@pytest.mark.parametrize(
    "button, opened", [("Cancel", "sample_1"), ("Discard", "sample_2")]
)
def test_an_unsaved_image_is_replaced_only_if_its_changes_may_go(
    widget, sync_runner, answer, project, button, opened
):
    _load(widget, "sample_1")
    Workspace.of(widget._viewer).sample.set({Key.SAMPLE_TYPE: "angiosperm"})
    answer["button"] = button

    _load(widget, "sample_2")

    assert answer["shown"] == 1
    assert _open_stem(widget) == opened
    assert "angiosperm" not in (project / f"sample_1{Suffix.METADATA.value}").read_text()


def test_an_unsaved_image_can_be_saved_before_it_is_replaced(
    widget, sync_runner, answer, project
):
    _load(widget, "sample_1")
    Workspace.of(widget._viewer).sample.set({Key.SAMPLE_TYPE: "angiosperm"})
    answer["button"] = "Save"

    _load(widget, "sample_2")

    assert _open_stem(widget) == "sample_2"
    assert "angiosperm" in (project / f"sample_1{Suffix.METADATA.value}").read_text()


def test_loading_is_allowed_once_the_open_image_is_closed(
    widget, sync_runner
):
    widget._sample_select_widget.value = "sample_1"
    widget._load_samples_button.press()
    widget._viewer.layers.clear()
    widget._sample_select_widget.value = "sample_2"

    widget._load_samples_button.press()

    assert Workspace.of(widget._viewer).sample.paths.stem == "sample_2"
    assert [layer.name for layer in widget._viewer.layers] == [
        "sample_2.scan"
    ]


def test_loading_without_selection_does_nothing(widget):
    with patch.object(Workspace, "open") as mock_open:
        widget._load_samples_button.press()

    mock_open.assert_not_called()


def test_double_click_loads_the_image(widget):
    widget._sample_select_widget.value = "sample_1"  # selected by the click
    list_widget = widget._sample_select_widget.native
    with patch.object(
        Workspace,
        "open",
        return_value=JobHandle(Job("Loading", lambda: None)),
    ) as mock_open:
        list_widget.itemDoubleClicked.emit(list_widget.item(0))

    mock_open.assert_called_once()


def test_double_click_while_loading_does_not_load_again(widget):
    loading = JobHandle(Job("Loading", lambda: None))  # still running
    widget._sample_select_widget.value = "sample_1"  # selected by the click
    list_widget = widget._sample_select_widget.native
    with patch.object(Workspace, "open", return_value=loading) as mock_open:
        list_widget.itemDoubleClicked.emit(list_widget.item(0))
        list_widget.itemDoubleClicked.emit(list_widget.item(0))

    mock_open.assert_called_once()


def test_loading_adds_the_sample_layers(
    sample_data_dir, make_napari_viewer, settings, sync_runner
):
    settings.set("project_directory", str(sample_data_dir))
    widget = SamplesLoadingWidget(make_napari_viewer())
    widget._sample_select_widget.value = (
        widget._sample_select_widget.choices[0]
    )

    widget._load_samples_button.press()

    names = [layer.name for layer in widget._viewer.layers]
    for kind in ("scan", "cells", "rings"):
        assert f"conifer_sample.{kind}" in names
    assert Workspace.of(widget._viewer).sample.name == "conifer_sample"
    assert widget._load_samples_button.enabled


def test_failed_loading_reports_and_leaves_the_widget_usable(
    widget, sync_runner, monkeypatch
):
    def failing_read(paths):
        yield Progress(0, 2)
        raise OSError("damaged file")

    monkeypatch.setattr(Sample, "read", staticmethod(failing_read))
    errors = []
    monkeypatch.setattr(_runner, "show_error", errors.append)
    widget._sample_select_widget.value = "sample_1"

    widget._load_samples_button.press()

    assert errors == ["Loading failed: damaged file"]
    # Nothing was read: the sample is closed again
    assert Workspace.of(widget._viewer).sample is None
    assert widget._load_samples_button.enabled


def test_image_list_is_at_least_five_rows_high(widget):
    list_widget = widget._sample_select_widget.native
    row_height = list_widget.sizeHintForRow(0)
    frame = list_widget.frameWidth()

    # Two images, still five rows
    assert list_widget.height() == 5 * row_height + 2 * frame
    assert (
        widget._available_images_label.native.height() == row_height + 2 * frame
    )


def test_image_list_grows_with_more_than_five_images(widget, settings, project):
    for i in range(3, 8):
        (project / f"sample_{i}{Suffix.METADATA.value}").write_text("{}")
    widget._refresh_samples_list()
    list_widget = widget._sample_select_widget.native

    assert list_widget.count() == 7
    assert (
        list_widget.height()
        == 7 * list_widget.sizeHintForRow(0) + 2 * list_widget.frameWidth()
    )


def test_image_list_caps_at_max_visible_rows(widget, settings, project):
    for i in range(3, 16):
        (project / f"sample_{i}{Suffix.METADATA.value}").write_text("{}")
    widget._refresh_samples_list()
    list_widget = widget._sample_select_widget.native

    assert list_widget.count() == 15
    assert (
        list_widget.height()
        == MAX_VISIBLE_IMAGE_ROWS * list_widget.sizeHintForRow(0)
        + 2 * list_widget.frameWidth()
    )


def test_project_directory_button_and_image_list_line_up(widget, qtbot):
    widget.native.resize(420, 300)
    widget.native.show()
    qtbot.waitExposed(widget.native)
    button = widget._project_dialog_button.native
    image_list = widget._sample_select_widget.native

    def left_and_width(box):
        return box.mapTo(widget.native, box.rect().topLeft()).x(), box.width()

    assert left_and_width(button) == left_and_width(image_list)
