import numpy as np
import pytest
from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._tests._sample_state import as_saved
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._workspace import Key, Kind, Sample, SamplePaths, Workspace


@pytest.fixture
def cells_name():
    ext = SettingsManager().get("file_extensions.cells_file_extension")[0]
    return f"sample{ext}"


@pytest.fixture
def answer(monkeypatch):
    """Answer the dialog with the button whose text is set in the returned dict."""
    state = {"button": None, "shown": 0}

    def fake_exec(box):
        state["shown"] += 1
        state["texts"] = [b.text() for b in box.buttons()]
        state["clicked"] = next(
            (b for b in box.buttons() if state["button"] in b.text()), None
        )

    monkeypatch.setattr(QMessageBox, "exec", fake_exec)
    monkeypatch.setattr(QMessageBox, "clickedButton", lambda box: state["clicked"])
    return state


def _viewer_with_cells(make_napari_viewer, tmp_path, name, dirty):
    """The open sample's cells layer, selected; unsaved if ``dirty``."""
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    ws.sample = Sample(SamplePaths((tmp_path / "sample").as_posix()))
    layer = ws.add_labels(
        Kind.CELLS, np.zeros((5, 5), dtype=np.uint8), name=name
    )
    if not dirty:
        as_saved(ws.sample)
    viewer.layers.selection = {layer}
    return viewer


def test_saved_layers_removed_without_dialog(
    make_napari_viewer, tmp_path, cells_name, answer
):
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, False)
    viewer.layers.remove_selected()
    assert answer["shown"] == 0
    assert len(viewer.layers) == 0


@pytest.mark.parametrize("button, removed", [("Cancel", False), ("Discard", True)])
def test_unsaved_layer_cancel_or_discard(
    make_napari_viewer, tmp_path, cells_name, answer, button, removed
):
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, True)
    answer["button"] = button
    viewer.layers.remove_selected()
    assert answer["shown"] == 1
    assert (cells_name not in viewer.layers) is removed


def test_closing_an_unsaved_sample_asks(
    make_napari_viewer, tmp_path, cells_name, answer
):
    """Its metadata is lost with its last layer, whichever it is."""
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, False)
    Workspace.of(viewer).sample.set({Key.SAMPLE_TYPE: "conifer"})
    answer["button"] = "Cancel"
    viewer.layers.remove_selected()
    assert answer["shown"] == 1
    assert cells_name in viewer.layers


def test_unsaved_layer_save_then_remove(
    make_napari_viewer, tmp_path, cells_name, answer
):
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, True)
    sample = Workspace.of(viewer).sample
    answer["button"] = "Save"
    viewer.layers.remove_selected()
    assert (tmp_path / "sample.cells.png").exists()
    assert not sample.is_unsaved
    assert cells_name not in viewer.layers


def test_edit_session_without_edits_is_ignored(
    make_napari_viewer, tmp_path, cells_name, answer
):
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, False)
    cells = viewer.layers[cells_name]
    Workspace.of(viewer).add_labels(
        Kind.CELLS_EDIT, np.zeros((5, 5), dtype=np.uint8)
    )
    viewer.layers.selection = {cells}
    viewer.layers.remove_selected()
    assert answer["shown"] == 0
    assert cells_name not in viewer.layers


def test_active_edit_session_offers_no_save(
    make_napari_viewer, tmp_path, cells_name, answer
):
    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, True)
    cells = viewer.layers[cells_name]
    ws = Workspace.of(viewer)
    ws.editing = ws.add_labels(
        Kind.CELLS_EDIT, np.zeros((5, 5), dtype=np.uint8)
    )
    viewer.layers.selection = {cells}
    answer["button"] = "Cancel"
    viewer.layers.remove_selected()
    assert not any("Save" in t for t in answer["texts"])
    assert cells_name in viewer.layers
