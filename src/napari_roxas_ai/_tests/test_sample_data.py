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
    # From bottom to top: scan -> cells -> rings, then the CWT circles
    assert [layer.name for layer in viewer.layers] == [
        "conifer_sample.scan",
        "conifer_sample.cells",
        "conifer_sample.rings",
        "conifer_sample.cwt_circles",
    ]
    for layer in viewer.layers[:3]:
        assert isinstance(layer.data, np.ndarray) and layer.data.size > 0
    assert len(viewer.layers["conifer_sample.cwt_circles"].data) > 0


def test_load_sample_data_replaces_the_open_image(
    sample_data_dir, make_napari_viewer, sync_runner
):
    viewer = make_napari_viewer()
    load_sample_data()
    sample = Workspace.of(viewer).sample

    assert load_sample_data() == []  # saved: a dialog would fail the test

    assert Workspace.of(viewer).sample is not sample
    assert len(viewer.layers) == 4


def test_load_sample_data_without_download_loads_nothing(monkeypatch):
    from napari_roxas_ai._sample_data import _data_loader

    monkeypatch.setattr(
        _data_loader,
        "wait_for_assets",
        lambda assets: False,  # E.g. cancelled
    )

    assert load_sample_data() == []


def test_the_sample_data_has_todays_file_names():
    # Written out in the registry (light to import): kept in step here
    from napari_roxas_ai._assets_files import SAMPLE_DATA
    from napari_roxas_ai._workspace.file_names import (
        CROSSDATING,
        SCAN_SUFFIX,
        Suffix,
    )

    stem = "conifer_sample/conifer_sample"
    assert set(SAMPLE_DATA.required) == {
        f"{stem}{SCAN_SUFFIX}.jpg",
        f"{stem}{Suffix.CELLS.value}",
        f"{stem}{Suffix.CELLS_TABLE.value}",
        f"{stem}{Suffix.RINGS.value}",
        f"{stem}{Suffix.RINGS_TABLE.value}",
        f"{stem}{Suffix.CWT.value}",
        f"{stem}{Suffix.METADATA.value}",
        f"{stem}{Suffix.ANNOTATED_IMAGE.value}",
        f"{stem}{Suffix.REFERENCE_PLOT.value}",
        f"conifer_sample/conifer_series{CROSSDATING}",
    }
