import numpy as np

from napari_roxas_ai._sample_data import load_sample_data


def test_load_sample_data(qapp):
    # Downloads the sample data if missing, waiting in a Qt event loop
    # Call the function to load sample data
    sample_data = load_sample_data()

    # Ensure we get a list with three elements
    assert isinstance(sample_data, list), "Sample data should be a list"
    assert len(sample_data) == 3, "Sample data should contain three elements"

    # Ensure each entry has the correct format: (data, metadata, layer_type)
    for entry in sample_data:
        assert (
            isinstance(entry, tuple) and len(entry) == 3
        ), "Each entry should be a tuple of (data, metadata, layer_type)"

        data, metadata, layer_type = entry

        # Check data is a NumPy array and not empty
        assert isinstance(
            data, np.ndarray
        ), "Image data should be a NumPy array"
        assert data.size > 0, "Image data should not be empty"

        # Check metadata is a dictionary with a "name" key
        assert isinstance(metadata, dict), "Metadata should be a dictionary"
        assert "name" in metadata, "Metadata should contain a 'name' key"

        # Ensure layer type is either "image" or "labels"
        assert layer_type in {
            "image",
            "labels",
        }, "Layer type should be 'image' or 'labels'"

    # Ensure layer order from bottom to top: scan -> cells -> rings
    assert sample_data[0][2] == "image" and "scan" in sample_data[0][1]["name"].lower()
    assert sample_data[1][2] == "labels" and "cells" in sample_data[1][1]["name"].lower()
    assert sample_data[2][2] == "labels" and "rings" in sample_data[2][1]["name"].lower()

    print("All sample data tests passed!")


def test_load_sample_data_without_download_loads_nothing(monkeypatch):
    from napari_roxas_ai._sample_data import _data_loader

    monkeypatch.setattr(
        _data_loader,
        "wait_for_assets",
        lambda assets: False,  # E.g. cancelled
    )

    assert load_sample_data() == []
