"""
Tests for the writers: the annotated image and napari's writers (the
sample's files: ``test_files``).
"""

import tempfile
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._workspace.file_names import SCAN_SUFFIX, Suffix
from napari_roxas_ai._workspace import SamplePaths
from napari_roxas_ai._workspace.files import annotated
from napari_roxas_ai._workspace.files.annotated import (
    interpolate_row_at_col,
    save_annotated_scan_image,
    save_sample_annotated_image,
)
from napari_roxas_ai._writer.napari_writer import (
    write_multiple_layers,
    write_single_layer,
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


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


def files_in(directory: Path) -> set[str]:
    return {p.name for p in directory.iterdir()}


class TestWriterModule:
    """Tests for the writer module."""

    def test_napari_writer_writes_the_layer_files_of_the_path(self, temp_dir):
        stem = (temp_dir / "site" / "tree").as_posix()
        (temp_dir / "site").mkdir()
        meta = {
            "name": "tree.rings",
            "features": rings_features(),
            "metadata": {"roxas_kind": "rings"},
        }

        # The layer carries no sample: the path napari is given is the stem
        written = write_single_layer(
            stem, np.zeros((100, 10), np.uint8), meta
        )

        assert written == [str(SamplePaths(stem).rings)]
        assert files_in(temp_dir / "site") == {f"tree{Suffix.RINGS.value}"}

    def test_napari_writer_takes_the_stem_of_a_sample_file(self, temp_dir):
        meta = {
            "name": "tree.cells",
            "features": pd.DataFrame(),
            "metadata": {"roxas_kind": "cells"},
        }

        write_single_layer(
            str(temp_dir / f"tree{Suffix.CELLS.value}"), np.zeros((5, 5), np.uint8), meta
        )
        write_single_layer(
            str(temp_dir / "other"), np.zeros((5, 5), np.uint8), meta
        )

        assert files_in(temp_dir) == {f"tree{Suffix.CELLS.value}", f"other{Suffix.CELLS.value}"}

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
                    "metadata": {"roxas_kind": "cells"},
                },
                "labels",
            ),
            (
                np.zeros((100, 5), np.uint8),
                {
                    "name": "tree.rings",
                    "features": rings_features(),
                    "metadata": {"roxas_kind": "rings"},
                },
                "labels",
            ),
        ]

        written = write_multiple_layers(stem, layers)

        assert sorted(written) == [
            str(temp_dir / f"tree{Suffix.CELLS.value}"),
            str(temp_dir / f"tree{Suffix.RINGS.value}"),
        ]

    def test_save_annotated_scan_image_with_cells_default_100_percent(self, temp_dir):
        """Test save_annotated_scan_image overlays cells and defaults to 100% scale."""

        scan_path = temp_dir / f"sample{SCAN_SUFFIX}.jpg"
        annotated_path = temp_dir / f"sample{Suffix.ANNOTATED_IMAGE.value}"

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

        scan_path = temp_dir / f"sample_scaled{SCAN_SUFFIX}.jpg"
        annotated_path = temp_dir / f"sample_scaled{Suffix.ANNOTATED_IMAGE.value}"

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
            temp_dir / f"tree1{SCAN_SUFFIX}.jpg"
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
        assert files_in(temp_dir) == {f"mem{Suffix.ANNOTATED_IMAGE.value}"}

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

        scan_path = temp_dir / f"sample_diag{SCAN_SUFFIX}.jpg"
        annotated_path = temp_dir / f"sample_diag{Suffix.ANNOTATED_IMAGE.value}"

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

        scan_path = temp_dir / f"sample_size{SCAN_SUFFIX}.jpg"
        annotated_path = temp_dir / f"sample_size{Suffix.ANNOTATED_IMAGE.value}"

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

        annotated_path = temp_dir / f"sample_cells_only{Suffix.ANNOTATED_IMAGE.value}"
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
        annotated_path = temp_dir / f"sample_empty{Suffix.ANNOTATED_IMAGE.value}"

        save_annotated_scan_image(
            annotated_path=str(annotated_path),
            rings_features=pd.DataFrame(),
            scan_data=np.full((100, 100, 3), 255, dtype=np.uint8),
        )

        assert not annotated_path.exists()
