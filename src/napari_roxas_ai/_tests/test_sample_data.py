import numpy as np

from napari_roxas_ai._sample_data import load_sample_data
from napari_roxas_ai._workspace import Workspace


def test_load_sample_data_opens_the_sample(
    sample_data_dir, make_napari_viewer, sync_runner
):
    viewer = make_napari_viewer()

    # The workspace adds the layers, napari gets none
    assert load_sample_data() == []

    sample = Workspace.of(viewer).sample
    assert sample is not None and sample.name == "conifer_sample"
    # From bottom to top: scan -> cells -> rings
    assert [layer.name for layer in viewer.layers] == [
        "conifer_sample.scan",
        "conifer_sample.cells",
        "conifer_sample.rings",
    ]
    for layer in viewer.layers:
        assert isinstance(layer.data, np.ndarray) and layer.data.size > 0


def test_load_sample_data_replaces_the_open_image(
    sample_data_dir, make_napari_viewer, sync_runner
):
    viewer = make_napari_viewer()
    load_sample_data()
    sample = Workspace.of(viewer).sample

    assert load_sample_data() == []  # saved: a dialog would fail the test

    assert Workspace.of(viewer).sample is not sample
    assert len(viewer.layers) == 3


def test_load_sample_data_without_download_loads_nothing(monkeypatch):
    from napari_roxas_ai._sample_data import _data_loader

    monkeypatch.setattr(
        _data_loader,
        "wait_for_assets",
        lambda assets: False,  # E.g. cancelled
    )

    assert load_sample_data() == []
