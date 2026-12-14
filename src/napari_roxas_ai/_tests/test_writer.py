"""
Tests for the writers: the sample's files, the annotated image and napari's
writers.
"""

import json
import tempfile
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._utils._rings_svg import read_rings_svg
from napari_roxas_ai._saving._operations import LayerSnapshot, save_layers
from napari_roxas_ai._workspace import SamplePaths
from napari_roxas_ai._writer import annotated
from napari_roxas_ai._writer.annotated import (
    TBR_save_layers_annotated_image,
    interpolate_row_at_col,
    save_annotated_scan_image,
    save_sample_annotated_image,
)
from napari_roxas_ai._writer.files import (
    round_column_sci,
    save_image,
    write_cells,
    write_cells_table,
    write_rings,
    write_rings_table,
)
from napari_roxas_ai._writer.napari_writer import (
    write_multiple_layers,
    write_single_layer,
)
from napari_roxas_ai._writer.TBR_layer_metadata import (
    TBR_update_metadata_file,
)


def create_test_metadata(metadata=None):
    """Create test metadata dictionary."""
    if metadata is None:
        metadata = {
            "sample_name": "test_sample",
            "spatial_resolution": 2.5,
            "sample_type": "conifer",
            "scan_date": "2023-01-01",
            "cells_count": 100,
            "rings_count": 20,
        }
    return metadata


def rings_features():
    return pd.DataFrame(
        {"YEAR": [2022], "RBXY": [[[50, 0], [50, 99]]], "cells_above": [5000]}
    )


def cells_features():
    return pd.DataFrame({"lumen_area": [12.5, 30.0]})


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


def files_in(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir()}


class TestWriterModule:
    """Tests for the writer module."""

    def test_update_metadata_file_new_file(self, temp_dir):
        """Test TBR_update_metadata_file when file doesn't exist."""
        # Setup test data
        metadata_path = temp_dir / "test_sample.metadata.json"
        metadata = create_test_metadata()

        # Test creating a new metadata file
        with patch("pathlib.Path.exists", return_value=False), patch(
            "builtins.open", create=True
        ), patch("json.dump") as mock_dump:

            result = TBR_update_metadata_file(
                str(metadata_path), metadata, "scan_"
            )

            # Verify results
            assert result == str(metadata_path)
            assert mock_dump.called

    def test_update_metadata_file_existing_file(self, temp_dir):
        """Test TBR_update_metadata_file when file already exists."""
        # Setup test data
        metadata_path = temp_dir / "test_sample.metadata.json"
        original_metadata = {
            "sample_name": "original_name",
            "spatial_resolution": 1.0,
        }

        # Write an actual existing metadata file
        with open(metadata_path, "w", encoding="utf-8") as f:
            json.dump(original_metadata, f)

        # New metadata to add
        new_metadata = {"scan_date": "2023-01-01", "spatial_resolution": 2.5}

        # Test updating an existing metadata file
        result = TBR_update_metadata_file(
            str(metadata_path), new_metadata, "scan_"
        )

        # Verify results
        assert result == str(metadata_path)

        # Read back and verify the file was updated
        with open(metadata_path, "r", encoding="utf-8") as f:
            saved_metadata = json.load(f)
        # spatial_resolution is not updated because it doesn't match prefix "scan_"
        assert saved_metadata["spatial_resolution"] == 1.0
        assert saved_metadata["scan_date"] == "2023-01-01"
        # sample_name is derived from filename when not in new_metadata
        assert saved_metadata["sample_name"] == "test_sample"

    def test_save_image_without_rescale(self, temp_dir):
        """Test save_image function without rescaling."""
        # Setup test data
        image_path = temp_dir / "test_image.tif"
        image_data = np.ones((100, 100), dtype=np.uint8) * 128

        # Test saving image without rescale
        with patch("PIL.Image.fromarray") as mock_fromarray:
            mock_image = MagicMock()
            mock_fromarray.return_value = mock_image

            result = save_image(str(image_path), image_data, rescale=False)

            # Verify PIL.Image.fromarray was called with the correct array
            mock_fromarray.assert_called_once()
            # Verify save was called on the PIL Image
            mock_image.save.assert_called_once_with(
                str(image_path), compression="tiff_deflate"
            )

            assert result == str(image_path)

    def test_save_image_with_rescale(self, temp_dir):
        """Test save_image function with rescaling."""
        # Setup test data
        image_path = temp_dir / "test_image.tif"
        image_data = np.random.randint(0, 1000, (100, 100), dtype=np.int16)

        # Test saving image with rescale
        with patch("PIL.Image.fromarray") as mock_fromarray, patch(
            "numpy.min", return_value=0
        ), patch("numpy.max", return_value=1000):

            mock_image = MagicMock()
            mock_fromarray.return_value = mock_image

            result = save_image(str(image_path), image_data, rescale=True)

            # Verify PIL.Image.fromarray was called
            mock_fromarray.assert_called_once()
            # Verify save was called on the PIL Image
            mock_image.save.assert_called_once_with(
                str(image_path), compression="tiff_deflate"
            )

            assert result == str(image_path)

    def test_write_cells_writes_the_image_only(self, temp_dir):
        paths = SamplePaths((temp_dir / "tree").as_posix())
        data = np.zeros((10, 10), dtype=np.uint8)
        data[2:5, 2:5] = 1

        written = write_cells(paths, data)

        assert written == [paths.cells]
        assert files_in(temp_dir) == {"tree.cells.png"}
        with Image.open(paths.cells) as img:
            assert np.array(img).max() == 255

    def test_write_cells_table(self, temp_dir):
        paths = SamplePaths((temp_dir / "tree").as_posix())

        assert write_cells_table(paths, cells_features()) == paths.cells_table

        assert files_in(temp_dir) == {"tree.cells_table.csv"}
        table = pd.read_csv(paths.cells_table, sep=";", encoding="utf-8-sig")
        assert list(table["ID"]) == ["tree", "tree"]

    def test_write_rings_writes_the_svg_only(self, temp_dir):
        """The boundaries go to the SVG, over the scan; an existing (stale)
        table is left as it is."""
        paths = SamplePaths((temp_dir / "s").as_posix())
        paths.rings_table.write_text("stale")
        Image.fromarray(np.zeros((20, 10), np.uint8)).save(
            temp_dir / "s.scan.png"
        )
        features = pd.DataFrame(
            {
                "RBXY": [[[5.5, 0.0], [5.5, 9.0]], [[12.0, 0.0], [12.0, 9.0]]],
                "YEAR": [2019, 2020],
                "enabled": [False, True],
                "cells_above": [55.0, 120.0],
                "MRW": [100.0, 120.0],
            }
        )

        assert write_rings(paths, features, (20, 10)) == [paths.rings]

        boundaries, shape = read_rings_svg(paths.rings)
        assert boundaries == features["RBXY"].tolist()
        assert shape == (20, 10)
        assert '<image href="s.scan.png"' in paths.rings.read_text(
            encoding="utf-8"
        )
        assert paths.rings_table.read_text() == "stale"
        assert write_rings(paths, pd.DataFrame(), (20, 10)) == []

    def test_write_rings_table_has_the_measurements(self, temp_dir):
        paths = SamplePaths((temp_dir / "s").as_posix())
        features = pd.DataFrame(
            {
                "RBXY": [[[5.0, 0.0], [5.0, 9.0]]],
                "YEAR": [2020],
                "enabled": [True],
                "cells_above": [50.0],
                "MRW": [120.4],
            }
        )

        assert write_rings_table(paths, features) == paths.rings_table

        assert files_in(temp_dir) == {"s.rings_table.csv"}
        table = pd.read_csv(paths.rings_table, sep=";", encoding="utf-8-sig")
        assert list(table.columns) == ["ID", "YEAR", "MRW"]

    def test_napari_writer_writes_the_layer_files_of_its_stem(self, temp_dir):
        stem = (temp_dir / "site" / "tree").as_posix()
        (temp_dir / "site").mkdir()
        meta = {
            "name": "tree.rings",
            "features": rings_features(),
            "metadata": {"roxas_kind": "rings", "sample_stem_path": stem},
        }

        # The path napari is given doesn't matter: the layer has a stem
        written = write_single_layer(
            str(temp_dir / "x"), np.zeros((100, 10), np.uint8), meta
        )

        assert written == [str(SamplePaths(stem).rings)]
        assert files_in(temp_dir / "site") == {"tree.rings.svg"}

    def test_napari_writer_without_stem_uses_the_path(self, temp_dir):
        meta = {
            "name": "tree.cells",
            "features": pd.DataFrame(),
            "metadata": {"roxas_kind": "cells"},
        }

        write_single_layer(
            str(temp_dir / "tree.cells.png"), np.zeros((5, 5), np.uint8), meta
        )
        write_single_layer(
            str(temp_dir / "other"), np.zeros((5, 5), np.uint8), meta
        )

        assert files_in(temp_dir) == {"tree.cells.png", "other.cells.png"}

    def test_napari_writer_writes_nothing_for_other_layers(self, temp_dir):
        meta = {"name": "tree.scan", "metadata": {}}

        written = write_single_layer(
            str(temp_dir / "tree"), np.zeros((5, 5, 3), np.uint8), meta
        )

        assert written == []
        assert files_in(temp_dir) == set()

    def test_napari_writer_of_several_layers(self, temp_dir):
        stem = (temp_dir / "tree").as_posix()
        layers = [
            (
                np.zeros((5, 5), np.uint8),
                {
                    "name": "tree.cells",
                    "features": pd.DataFrame(),
                    "metadata": {"roxas_kind": "cells", "sample_stem_path": stem},
                },
                "labels",
            ),
            (
                np.zeros((100, 5), np.uint8),
                {
                    "name": "tree.rings",
                    "features": rings_features(),
                    "metadata": {"roxas_kind": "rings", "sample_stem_path": stem},
                },
                "labels",
            ),
        ]

        written = write_multiple_layers(str(temp_dir / "x"), layers)

        assert sorted(written) == [
            str(temp_dir / "tree.cells.png"),
            str(temp_dir / "tree.rings.svg"),
        ]

    def test_save_layers_writes_the_files_and_the_metadata(self, temp_dir):
        stem = (temp_dir / "tree").as_posix()
        (temp_dir / "tree.cwt.json").write_text("{}")
        metadata = {
            "sample_stem_path": stem,
            "sample_name": "tree",
            "rings_outmost_complete_year": 2022,
        }
        snapshots = [
            LayerSnapshot(
                "tree.cells",
                np.zeros((5, 5), np.uint8),
                {
                    "features": pd.DataFrame(),
                    "metadata": {**metadata, "roxas_kind": "cells"},
                },
            ),
            LayerSnapshot(
                "tree.rings",
                np.zeros((100, 5), np.uint8),
                {
                    "features": rings_features(),
                    "metadata": {**metadata, "roxas_kind": "rings"},
                },
            ),
        ]

        for _ in save_layers(snapshots):
            pass

        # Cells saved without measurements: their CWT file is gone
        assert files_in(temp_dir) == {
            "tree.cells.png",
            "tree.rings.svg",
            "tree.metadata.json",
        }
        saved = json.loads((temp_dir / "tree.metadata.json").read_text())
        assert saved["rings_outmost_complete_year"] == 2022
        assert "sample_stem_path" not in saved

    def test_saving_rings_writes_their_reference_series(self, temp_dir):
        """Crossdating sets it on the sample, mirrored into the rings layer:
        saving the rings writes it to the existing metadata file."""
        stem = (temp_dir / "tree").as_posix()
        (temp_dir / "tree.metadata.json").write_text(
            json.dumps({"sample_name": "tree", "reference_series": "NA"})
        )
        metadata = {
            "sample_stem_path": stem,
            "reference_series": "RAL16A",
            "roxas_kind": "rings",
        }
        snapshot = LayerSnapshot(
            "tree.rings",
            np.zeros((100, 5), np.uint8),
            {"features": rings_features(), "metadata": metadata},
        )

        for _ in save_layers([snapshot]):
            pass

        saved = json.loads((temp_dir / "tree.metadata.json").read_text())
        assert saved["reference_series"] == "RAL16A"

    def test_round_column_sci(self):
        """Test round_column_sci formatting and handling of values."""
        df = pd.DataFrame({
            "col_sci": [0.0001234567, 123456.789, 0.000000005079, np.nan, "invalid"],
            "col_other": [1, 2, 3, 4, 5]
        })
        result = round_column_sci(df.copy(), "col_sci", 3)
        assert result.loc[0, "col_sci"] == "1.235E-04"
        assert result.loc[1, "col_sci"] == "1.235E+05"
        assert result.loc[2, "col_sci"] == "5.079E-09"
        assert np.isnan(result.loc[3, "col_sci"]) or pd.isna(result.loc[3, "col_sci"])
        assert np.isnan(result.loc[4, "col_sci"]) or pd.isna(result.loc[4, "col_sci"])
        # Column that doesn't exist should be ignored without error
        result_no_change = round_column_sci(df.copy(), "non_existent", 3)
        assert "non_existent" not in result_no_change.columns

    def test_save_annotated_scan_image_with_cells_default_100_percent(self, temp_dir):
        """Test save_annotated_scan_image overlays cells and defaults to 100% scale."""

        scan_path = temp_dir / "sample.scan.jpg"
        annotated_path = temp_dir / "sample_annotated.jpg"

        # Create 200x200 RGB scan image (white background)
        scan_arr = np.full((200, 200, 3), 255, dtype=np.uint8)
        Image.fromarray(scan_arr).save(scan_path)

        # Create cells data with some cell lumina (1s in center)
        cells_data = np.zeros((200, 200), dtype=np.uint8)
        cells_data[80:120, 80:120] = 1

        # Create rings features
        rings_features = pd.DataFrame({
            "YEAR": [2020, 2021],
            "RBXY": [
                [[50, 0], [50, 100], [50, 199]],
                [[150, 0], [150, 100], [150, 199]],
            ],
            "cells_above": [5000, 15000],
        })

        save_annotated_scan_image(
            scan_path=str(scan_path),
            annotated_path=str(annotated_path),
            rings_features=rings_features,
            cells_data=cells_data,
        )

        assert annotated_path.exists()
        with Image.open(annotated_path) as img:
            # Default scale is 1.0 (100%) -> (200, 200)
            assert img.size == (200, 200)
            img_arr = np.array(img)
            # Center pixels should have cell fill color blended (yellow hue: high R and G, lower B)
            center_color = img_arr[100, 100]
            assert center_color[2] < center_color[0] or center_color[2] < center_color[1]

    def test_save_annotated_scan_image_with_custom_downscale(self, temp_dir):
        """Test save_annotated_scan_image respects custom scale_factor setting."""

        scan_path = temp_dir / "sample_scaled.scan.jpg"
        annotated_path = temp_dir / "sample_scaled_annotated.jpg"

        scan_arr = np.full((200, 200, 3), 255, dtype=np.uint8)
        Image.fromarray(scan_arr).save(scan_path)

        rings_features = pd.DataFrame({
            "YEAR": [2020],
            "RBXY": [[[50, 0], [50, 199]]],
            "cells_above": [5000],
        })

        with patch.object(annotated.settings, "get", side_effect=lambda k, d=None: 0.75 if k == "annotated_image.scale_factor" else d):
            save_annotated_scan_image(
                scan_path=str(scan_path),
                annotated_path=str(annotated_path),
                rings_features=rings_features,
            )

        assert annotated_path.exists()
        with Image.open(annotated_path) as img:
            assert img.size == (150, 150)

    def test_save_sample_annotated_image_auto_loads_cells_file(self, temp_dir):
        """The cells come from the sample's cells file."""
        paths = SamplePaths((temp_dir / "tree1").as_posix())
        Image.fromarray(np.full((100, 100, 3), 200, dtype=np.uint8)).save(
            temp_dir / "tree1.scan.jpg"
        )
        cells_arr = np.zeros((100, 100), dtype=np.uint8)
        cells_arr[40:60, 40:60] = 1
        Image.fromarray(cells_arr).save(paths.cells)

        result_path = save_sample_annotated_image(paths, rings_features())

        assert result_path == paths.annotated_image
        with Image.open(paths.annotated_image) as img:
            assert img.size == (100, 100)  # 100% default scale
            # Cell pixels away from the ring line are tinted
            center = np.array(img)[45, 50]
            assert center[2] < center[0] or center[2] < center[1]

    def test_save_sample_annotated_image_from_memory(self, temp_dir):
        """In-memory scan and cells: no file of the sample is needed."""
        paths = SamplePaths((temp_dir / "mem").as_posix())
        cells = np.zeros((100, 100), dtype=np.uint8)
        cells[30:70, 30:70] = 1

        result_path = save_sample_annotated_image(
            paths,
            rings_features(),
            cells_data=cells,
            scan_data=np.full((100, 100, 3), 200, dtype=np.uint8),
        )

        assert result_path == paths.annotated_image
        assert files_in(temp_dir) == {"mem_annotated.jpg"}

    def test_save_sample_annotated_image_without_scan(self, temp_dir):
        paths = SamplePaths((temp_dir / "none").as_posix())

        assert save_sample_annotated_image(paths, rings_features()) is None
        assert files_in(temp_dir) == set()

    def test_interpolate_row_at_col(self):
        """Test interpolate_row_at_col helper on horizontal, diagonal, and reversed polylines."""
        # Horizontal line at row=50 from col=0 to col=100
        line_h = [[50.0, 0.0], [50.0, 100.0]]
        assert interpolate_row_at_col(line_h, 50.0) == pytest.approx(50.0)
        assert interpolate_row_at_col(line_h, 0.0) == pytest.approx(50.0)
        assert interpolate_row_at_col(line_h, 100.0) == pytest.approx(50.0)

        # Diagonal line from (row=20, col=0) to (row=80, col=100)
        line_diag = [[20.0, 0.0], [80.0, 100.0]]
        assert interpolate_row_at_col(line_diag, 50.0) == pytest.approx(50.0)
        assert interpolate_row_at_col(line_diag, 25.0) == pytest.approx(35.0)

        # Reversed order (col=100 to col=0)
        line_rev = [[80.0, 100.0], [20.0, 0.0]]
        assert interpolate_row_at_col(line_rev, 50.0) == pytest.approx(50.0)

        # Out-of-bounds query should clamp to nearest vertex
        assert interpolate_row_at_col(line_diag, -10.0) == pytest.approx(20.0)
        assert interpolate_row_at_col(line_diag, 150.0) == pytest.approx(80.0)

        # Invalid/empty input
        assert np.isnan(interpolate_row_at_col([], 50.0))
        assert np.isnan(interpolate_row_at_col(None, 50.0))

    def test_save_annotated_scan_image_centers_calendar_years_with_diagonal_rings(
        self, temp_dir
    ):
        """Test save_annotated_scan_image horizontally centers year labels at w/2."""

        scan_path = temp_dir / "sample_diag.scan.jpg"
        annotated_path = temp_dir / "sample_diag_annotated.jpg"

        # Create 200x200 RGB scan image
        scan_arr = np.full((200, 200, 3), 255, dtype=np.uint8)
        Image.fromarray(scan_arr).save(scan_path)

        # Create diagonal ring boundaries with asymmetric vertex distributions
        rings_features = pd.DataFrame({
            "YEAR": [2020, 2021],
            "RBXY": [
                # First boundary tilted: at col=100 (midpoint), row is 60
                [[40.0, 0.0], [50.0, 50.0], [60.0, 100.0], [80.0, 200.0]],
                # Second boundary tilted: at col=100 (midpoint), row is 140
                [[120.0, 0.0], [140.0, 100.0], [150.0, 150.0], [160.0, 200.0]],
            ],
            "cells_above": [6000, 14000],
        })

        placed_texts = []

        import cv2

        orig_put_text = cv2.putText

        def mock_put_text(img, text, org, font_face, font_scale, color, thickness=1, line_type=None):
            placed_texts.append({"text": text, "org": org})
            return orig_put_text(img, text, org, font_face, font_scale, color, thickness, line_type)

        with patch("cv2.putText", side_effect=mock_put_text):
            save_annotated_scan_image(
                scan_path=str(scan_path),
                annotated_path=str(annotated_path),
                rings_features=rings_features,
            )

        assert len(placed_texts) == 2
        # Center column is 200 / 2 = 100.
        # Year 2020 is placed between row 0 and row 60 -> center_r = 30
        # Year 2021 is placed between row 60 and row 140 -> center_r = 100
        # Both labels "2020" and "2021" have the exact same width `tw`, so their x coordinates must be identical!
        assert placed_texts[0]["text"] == "2020"
        assert placed_texts[1]["text"] == "2021"
        assert placed_texts[0]["org"][0] == placed_texts[1]["org"][0]
        # Check vertical placement: year 1 around y ~ 30 + th/2, year 2 around y ~ 100 + th/2
        assert placed_texts[0]["org"][1] < placed_texts[1]["org"][1]

    def test_save_annotated_scan_image_custom_year_label_size(self, temp_dir):
        """Test save_annotated_scan_image respects annotated_image.year_label_size setting."""
        import cv2

        scan_path = temp_dir / "sample_size.scan.jpg"
        annotated_path = temp_dir / "sample_size_annotated.jpg"

        # Create 200x200 RGB scan image
        scan_arr = np.full((200, 200, 3), 255, dtype=np.uint8)
        Image.fromarray(scan_arr).save(scan_path)

        # 2 rings with large width (band area 20000 -> rw = 100 px width)
        rings_features = pd.DataFrame({
            "YEAR": [2020, 2021],
            "RBXY": [
                [[100.0, 0.0], [100.0, 200.0]],
                [[200.0, 0.0], [200.0, 200.0]],
            ],
            "cells_above": [0, 20000],
        })

        captured_font_scales = []
        orig_put_text = cv2.putText

        def mock_put_text(img, text, org, font_face, font_scale, color, thickness=1, line_type=None):
            captured_font_scales.append(font_scale)
            return orig_put_text(img, text, org, font_face, font_scale, color, thickness, line_type)

        # Case 1: default (20%) -> 0.2 * 100 = 20 px target_h
        with patch("cv2.putText", side_effect=mock_put_text):
            with patch.object(annotated.settings, "get", side_effect=lambda k, d=None: 20 if k == "annotated_image.year_label_size" else d):
                save_annotated_scan_image(
                    scan_path=str(scan_path),
                    annotated_path=str(annotated_path),
                    rings_features=rings_features,
                )
        font_scale_20 = captured_font_scales[0]

        captured_font_scales.clear()

        # Case 2: custom 50% -> 0.5 * 100 = 50 px target_h
        with patch("cv2.putText", side_effect=mock_put_text):
            with patch.object(annotated.settings, "get", side_effect=lambda k, d=None: 50 if k == "annotated_image.year_label_size" else d):
                save_annotated_scan_image(
                    scan_path=str(scan_path),
                    annotated_path=str(annotated_path),
                    rings_features=rings_features,
                )
        font_scale_50 = captured_font_scales[0]

        # 50% should produce 2.5x larger font scale than 20%
        assert font_scale_50 == pytest.approx(font_scale_20 * 2.5, rel=1e-2)

    def test_save_annotated_scan_image_cells_only(self, temp_dir):
        """Without rings, save_annotated_scan_image draws only the cell lumina."""

        annotated_path = temp_dir / "sample_cells_only_annotated.jpg"
        scan_arr = np.full((100, 100, 3), 255, dtype=np.uint8)
        cells_data = np.zeros((100, 100), dtype=np.uint8)
        cells_data[30:70, 30:70] = 1

        save_annotated_scan_image(
            annotated_path=str(annotated_path),
            rings_features=pd.DataFrame(),
            cells_data=cells_data,
            scan_data=scan_arr,
        )

        assert annotated_path.exists()
        with Image.open(annotated_path) as img:
            arr = np.array(img)
            # Cell lumina are tinted, the rest of the scan is untouched
            center = arr[50, 50]
            assert center[2] < center[0] or center[2] < center[1]
            assert (arr[5, 5] > 240).all()

    def test_save_annotated_scan_image_without_rings_and_cells(self, temp_dir):
        """Nothing to draw: no annotated image is written."""
        annotated_path = temp_dir / "sample_empty_annotated.jpg"

        save_annotated_scan_image(
            annotated_path=str(annotated_path),
            rings_features=pd.DataFrame(),
            scan_data=np.full((100, 100, 3), 255, dtype=np.uint8),
        )

        assert not annotated_path.exists()

    def test_save_layers_annotated_image_uses_the_sample_layers(self):
        """The scan, cells and rings are taken from the layers, by kind."""
        stem = "sub/sample_layers"
        scan = np.full((100, 100, 3), 200, dtype=np.uint8)
        cells = np.ones((100, 100), dtype=np.uint8)
        features = rings_features()
        layers = [
            SimpleNamespace(data=scan, metadata={"roxas_kind": "scan"}),
            SimpleNamespace(data=cells, metadata={"roxas_kind": "cells"}),
            SimpleNamespace(
                data=None, features=features, metadata={"roxas_kind": "rings"}
            ),
            SimpleNamespace(data=np.zeros((5, 5)), metadata={}),
        ]

        with patch.object(annotated, "save_sample_annotated_image") as save:
            TBR_save_layers_annotated_image(layers, stem)

        save.assert_called_once()
        args, kwargs = save.call_args
        assert args[0] == SamplePaths(stem)
        assert args[1] is features
        assert kwargs["cells_data"] is cells
        assert kwargs["scan_data"] is scan

    def test_save_layers_annotated_image_without_stem(self):
        """Without a sample stem, nothing is written."""
        with patch.object(annotated, "save_sample_annotated_image") as save:
            assert TBR_save_layers_annotated_image([], None) is None
        save.assert_not_called()

    def test_save_image_rescaling(self, temp_dir):
        """Test save_image rescaling behavior for binary, uniform, and arbitrary arrays."""

        # 1. Binary 0/1 array rescaled to 0/255
        p1 = temp_dir / "test_bin.png"
        arr1 = np.array([[0, 1], [1, 0]], dtype=np.uint8)
        save_image(str(p1), arr1, rescale=True)
        with Image.open(p1) as im:
            loaded = np.array(im)
            assert np.array_equal(loaded, np.array([[0, 255], [255, 0]], dtype=np.uint8))

        # 2. Binary 0/255 array rescaled
        p2 = temp_dir / "test_255.png"
        arr2 = np.array([[0, 255], [255, 0]], dtype=np.uint8)
        save_image(str(p2), arr2, rescale=True)
        with Image.open(p2) as im:
            loaded = np.array(im)
            assert np.array_equal(loaded, np.array([[0, 255], [255, 0]], dtype=np.uint8))

        # 3. Uniform constant array
        p3 = temp_dir / "test_const.png"
        arr3 = np.full((10, 10), 42, dtype=np.uint8)
        save_image(str(p3), arr3, rescale=True)
        with Image.open(p3) as im:
            loaded = np.array(im)
            assert np.array_equal(loaded, np.zeros((10, 10), dtype=np.uint8))

        # 4. Without rescale
        p4 = temp_dir / "test_no_rescale.png"
        arr4 = np.array([[10, 20], [30, 40]], dtype=np.uint8)
        save_image(str(p4), arr4, rescale=False)
        with Image.open(p4) as im:
            loaded = np.array(im)
            assert np.array_equal(loaded, arr4)

    def test_update_metadata_file_sanitizes_floats(self, temp_dir):
        """Metadata float values with IEEE 754 precision artifacts are rounded."""
        metadata_path = temp_dir / "float_sample.metadata.json"
        metadata = {
            "sample_name": "float_sample",
            "spatial_resolution": 2.2675740000000003,
            "opposite_cwt_percentile_exception": 0.7500000000000001,
            "relwidth_cwt_integration": 0.7500000000000001,
            "arbitrary_float": 1.23456789,
        }

        TBR_update_metadata_file(
            str(metadata_path),
            metadata,
            ("sample_", "spatial_resolution", "opposite_cwt_", "relwidth_", "arbitrary_"),
        )

        with open(metadata_path, "r", encoding="utf-8") as f:
            saved = json.load(f)

        assert saved["spatial_resolution"] == 2.267574
        assert saved["opposite_cwt_percentile_exception"] == 0.75
        assert saved["relwidth_cwt_integration"] == 0.75
        assert saved["arbitrary_float"] == 1.2346
