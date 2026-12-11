"""
Tests for the reader module functionality.
"""

import json
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._reader._reader import (
    get_metadata_from_file,
    read_cells_file,
    read_rings_file,
    read_scan_file,
)


# Helper function to create test images
def create_test_image(path, size=(100, 100), color=128, mode="RGB"):
    """Create a simple test image at the specified path."""
    # Handle different modes with appropriate color values
    if mode == "L":
        # For grayscale images, use a single integer value (0-255)
        img = Image.new(mode, size, color=color)
    else:
        # For RGB/RGBA, use tuple color
        if not isinstance(color, tuple):
            color = (73, 109, 137)
        img = Image.new(mode, size, color=color)

    img.save(path)
    return path


# Helper function to create test metadata file
def create_test_metadata(path, metadata=None):
    """Create a test metadata file."""
    if metadata is None:
        metadata = {
            "sample_name": "test_sample",
            "spatial_resolution": 2.5,
            "sample_type": "conifer",
            "scan_date": "2023-01-01",
            "cells_count": 100,
            "rings_count": 20,
        }
    with open(path, "w") as f:
        json.dump(metadata, f, indent=4)
    return path


# Helper function to create test tabular file
def create_test_tabular_file(path, data=None, sep="\t"):
    """Create a test tabular file."""
    if data is None:
        data = {
            "id": [1, 2, 3, 4, 5],
            "area": [100, 200, 300, 400, 500],
            "perimeter": [40, 50, 60, 70, 80],
        }
    df = pd.DataFrame(data)
    df.to_csv(path, sep=sep, index_label="index")
    return path


# Fixture for creating temporary test directory
@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


# Fixture for creating sample test files
@pytest.fixture
def test_files(temp_dir):
    """Create a set of test files for testing the reader module."""
    # Create image files
    scan_file = create_test_image(temp_dir / "test_sample.scan.tif")
    cells_file = create_test_image(
        temp_dir / "test_sample.cells.tif", mode="L"
    )
    rings_file = create_test_image(
        temp_dir / "test_sample.rings.tif", mode="L"
    )

    # Create metadata file
    metadata_file = create_test_metadata(
        temp_dir / "test_sample.metadata.json"
    )

    # Create table files
    cells_table = create_test_tabular_file(temp_dir / "test_sample.cells.csv")
    rings_table = create_test_tabular_file(temp_dir / "test_sample.rings.csv")

    # Create a subdirectory with additional files
    subdir = temp_dir / "subdir"
    subdir.mkdir(exist_ok=True)
    scan_file_sub = create_test_image(subdir / "sub_sample.scan.tif")

    return {
        "temp_dir": temp_dir,
        "scan_file": scan_file,
        "cells_file": cells_file,
        "rings_file": rings_file,
        "metadata_file": metadata_file,
        "cells_table": cells_table,
        "rings_table": rings_table,
        "subdir": subdir,
        "scan_file_sub": scan_file_sub,
    }


# Mock SettingsManager for testing
@pytest.fixture
def mock_settings():
    """Create a mock settings manager."""
    with patch("napari_roxas_ai._reader._reader.settings") as mock_settings:
        # Configure mock settings
        mock_settings.get.side_effect = lambda key, default=None: {
            "file_extensions.scan_file_extension": [".scan"],
            "file_extensions.cells_file_extension": [".cells"],
            "file_extensions.rings_file_extension": [".rings"],
            "file_extensions.metadata_file_extension": [".metadata", ".json"],
            "file_extensions.cells_table_file_extension": [".cells", ".csv"],
            "file_extensions.rings_table_file_extension": [".rings", ".csv"],
            "file_extensions.image_file_extensions": [
                ".tif",
                ".tiff",
                ".jpg",
                ".png",
            ],
        }.get(key, default)

        yield mock_settings


class TestReaderModule:
    """Tests for the reader module."""

    def test_get_metadata_from_file(self, test_files, mock_settings):
        """Test get_metadata_from_file function."""
        # Test with a valid metadata file
        with patch("pathlib.Path.exists", return_value=True), patch(
            "builtins.open", create=True
        ), patch(
            "json.load",
            return_value={"sample_name": "test_sample", "spatial_resolution": 2.5},
        ):

            metadata = get_metadata_from_file(str(test_files["scan_file"]))
            assert metadata is not None
            assert metadata["sample_name"] == "test_sample"

        # Test with a non-existent metadata file
        with patch("pathlib.Path.exists", return_value=False):
            metadata = get_metadata_from_file(str(test_files["scan_file"]))
            assert metadata is None

    def test_read_cells_file(self, test_files, mock_settings):
        """Test read_cells_file function."""
        with patch(
            "napari_roxas_ai._reader._reader.get_metadata_from_file"
        ) as mock_get_metadata, patch("PIL.Image.open") as mock_open, patch(
            "pathlib.Path.exists", return_value=True
        ), patch(
            "pandas.read_csv", return_value=pd.DataFrame()
        ):

            # Mock Image.open behavior
            mock_img = MagicMock()
            mock_img.__enter__.return_value = mock_img
            mock_img.__exit__.return_value = None
            mock_open.return_value = mock_img
            mock_img.format = "TIFF"

            # Mock the np.array conversion and colormap creation
            with patch(
                "numpy.array",
                return_value=np.zeros((100, 100), dtype=np.uint8),
            ), patch(
                "napari_roxas_ai._reader._reader.make_binary_labels_colormap"
            ):
                # Mock metadata
                mock_get_metadata.return_value = {
                    "spatial_resolution": 2.5,
                    "sample_name": "test_sample",
                }

                # Test reading cells file
                data, add_kwargs, layer_type = read_cells_file(
                    str(test_files["cells_file"])
                )

                # Verify results
                assert isinstance(data, np.ndarray)
                assert "name" in add_kwargs
                assert layer_type == "labels"
                # Freshly loaded: nothing to save
                assert add_kwargs["metadata"]["_is_dirty"] is False

    def test_read_rings_file(self, test_files, mock_settings):
        """Test read_rings_file function."""
        with patch(
            "napari_roxas_ai._reader._reader.get_metadata_from_file"
        ) as mock_get_metadata, patch("PIL.Image.open") as mock_open, patch(
            "pathlib.Path.exists", return_value=True
        ), patch(
            "pandas.read_csv",
            return_value=pd.DataFrame({"YEAR": [1990, 1991]}),
        ):

            # Mock Image.open behavior
            mock_img = MagicMock()
            mock_img.__enter__.return_value = mock_img
            mock_img.__exit__.return_value = None
            mock_open.return_value = mock_img
            mock_img.format = "TIFF"

            # Mock the np.array conversion and colormap creation
            with patch(
                "numpy.array",
                return_value=np.zeros((100, 100), dtype=np.uint8),
            ), patch(
                "napari_roxas_ai._reader._reader.make_rings_colormap"
            ):
                # Mock metadata with an updated outmost complete year
                mock_get_metadata.return_value = {
                    "spatial_resolution": 2.5,
                    "sample_name": "test_sample",
                    "rings_outmost_complete_year": 2020,
                }

                # Test reading rings file
                data, add_kwargs, layer_type = read_rings_file(
                    str(test_files["rings_file"])
                )

                # Verify results
                assert isinstance(data, np.ndarray)
                assert "name" in add_kwargs
                assert layer_type == "labels"
                assert "features" in add_kwargs
                # Expect years to be synchronized with rings_outmost_complete_year (2020)
                assert add_kwargs["features"]["YEAR"].tolist() == [2019, 2020]
                # Freshly loaded: nothing to save
                assert add_kwargs["metadata"]["_is_dirty"] is False

    def test_read_scan_file(self, test_files, mock_settings):
        """Test read_scan_file function."""
        with patch(
            "napari_roxas_ai._reader._reader.get_metadata_from_file"
        ) as mock_get_metadata, patch("PIL.Image.open") as mock_open:

            # Mock Image.open behavior
            mock_img = MagicMock()
            mock_img.__enter__.return_value = mock_img
            mock_img.__exit__.return_value = None
            mock_open.return_value = mock_img
            mock_img.format = "TIFF"

            # Mock the np.array conversion
            with patch(
                "numpy.array",
                return_value=np.zeros((100, 100, 3), dtype=np.uint8),
            ):
                # Mock metadata
                mock_get_metadata.return_value = {
                    "spatial_resolution": 2.5,
                    "sample_name": "test_sample",
                }

                # Test reading image file
                data, add_kwargs, layer_type = read_scan_file(
                    str(test_files["scan_file"])
                )

                # Verify results
                assert isinstance(data, np.ndarray)
                assert "name" in add_kwargs
                assert layer_type == "image"


if __name__ == "__main__":
    pytest.main(["-v", __file__])
