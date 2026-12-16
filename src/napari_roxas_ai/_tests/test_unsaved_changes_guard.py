import numpy as np
import pytest
from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._workspace.file_names import Suffix
from napari_roxas_ai._jobs import run_to_end
from napari_roxas_ai._tests._sample_state import as_saved, show
from napari_roxas_ai._workspace import (
    CELLS,
    Key,
    Kind,
    Sample,
    SamplePaths,
    Workspace,
)


@pytest.fixture
def cells_name():
    return "sample.cells"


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
    ws.show(run_to_end(Sample.read(SamplePaths((tmp_path / "sample").as_posix()))))
    layer = show(viewer, CELLS, np.zeros((5, 5), dtype=np.uint8))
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
    assert (tmp_path / f"sample{Suffix.CELLS.value}").exists()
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


def test_removing_the_sample_with_its_other_layers_selected(
    make_napari_viewer, tmp_path, cells_name, answer, monkeypatch
):
    """The last data layer closes the sample, which removes its other
    layers: those selected with it are not removed twice."""
    from napari_roxas_ai._workspace import files

    viewer = _viewer_with_cells(make_napari_viewer, tmp_path, cells_name, False)
    ws = Workspace.of(viewer)
    ws.sample.set_content(files.CWT, {"circles": [{
        "cell_id": 1, "wall": "pith", "center_yx": [2.0, 2.0],
        "radius_px": 1.0, "radius_um": 0.5, "status": "included",
        "reason": "",
    }]})
    as_saved(ws.sample)
    circles = ws.find(Kind.CWT_CIRCLES)
    viewer.layers.selection = {circles, *viewer.layers}
    # The selection is a set, in no order: napari meets the cells first
    selection = type(viewer.layers.selection)
    monkeypatch.setattr(
        selection,
        "__iter__",
        lambda self: iter(sorted(self._set, key=lambda l: l is circles)),
    )

    viewer.layers.remove_selected()

    assert len(viewer.layers) == 0
    assert ws.sample is None
