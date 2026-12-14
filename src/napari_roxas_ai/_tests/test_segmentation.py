"""
Tests for the segmentation module functionality.
"""

import json
import importlib
import tempfile
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest
import torch
from PIL import Image

from napari_roxas_ai._jobs import Job, JobStatus, Message, run_job_sync
from napari_roxas_ai._workspace import Key, Workspace


# Helper function to create a test image
def create_test_image(size=(100, 100), channels=3):
    """Create a test image with the specified dimensions."""
    if channels == 1:
        return np.random.randint(0, 255, size=size, dtype=np.uint8)
    else:
        return np.random.randint(
            0, 255, size=size + (channels,), dtype=np.uint8
        )


# Fixtures for testing
@pytest.fixture(autouse=True)
def models_present(monkeypatch):
    """The tests list fake model files: treat them as present."""
    from napari_roxas_ai._segmentation import (
        _batch_sample_segmentation,
        _single_sample_segmentation,
    )

    for module in (_single_sample_segmentation, _batch_sample_segmentation):
        monkeypatch.setattr(module, "ensure_file", lambda path: True)


@pytest.fixture
def test_image():
    """Create a test image for segmentation."""
    return create_test_image()


@pytest.fixture
def mock_cells_model():
    """Create a mock CellsSegmentationModel."""
    mock_model = MagicMock()
    mock_model.load_weights.return_value = None
    mock_model.infer.return_value = create_test_image(channels=1)
    return mock_model


@pytest.fixture
def mock_rings_model():
    """Create a mock rings model."""
    # Create mock boundaries
    boundaries = [
        torch.tensor([[i, i], [i + 1, i + 1], [i + 2, i + 2]])
        for i in range(5)
    ]

    # Create a mock model
    mock_model = MagicMock()
    mock_model.infer.return_value = (
        create_test_image(channels=1),  # rings labels
        boundaries,  # ring boundaries
    )

    return mock_model


@pytest.fixture
def mock_settings():
    """Create a mock settings manager."""
    mock_settings = MagicMock()

    # Configure mock settings
    mock_settings.get.side_effect = lambda key, default=None: {
        "file_extensions.scan_file_extension": [".scan"],
        "file_extensions.cells_file_extension": [".cells"],
        "file_extensions.rings_file_extension": [".rings"],
        "file_extensions.image_file_extensions": [".tif", ".jpg", ".png"],
    }.get(key, default)

    return mock_settings


@pytest.fixture
def mock_viewer():
    """Create a mock napari viewer."""
    viewer = MagicMock()

    # Mock the add_labels method
    viewer.add_labels.return_value = MagicMock()

    # Mock the layers dictionary
    viewer.layers = {}

    return viewer


@pytest.fixture
def temp_dir():
    """Create a temporary directory for test files."""
    with tempfile.TemporaryDirectory() as tmp_dir:
        yield Path(tmp_dir)


# Create sample image files for batch processing tests
@pytest.fixture
def sample_image_dir(temp_dir):
    """Create a directory with sample images for batch processing."""
    # Create some sample images
    for i in range(3):
        image = create_test_image()
        img = Image.fromarray(image.astype(np.uint8))
        img.save(temp_dir / f"sample_{i}.scan.tif")

    return temp_dir


class TestSingleSampleSegmentation:
    """Tests for single sample segmentation functionality."""

    def test_add_result_layers_marks_dirty_and_writes_annotated_image(
        self, make_napari_viewer
    ):
        """New segmentation layers are unsaved; the annotated image is drawn at once."""
        from napari_roxas_ai._segmentation import _single_sample_segmentation
        from napari_roxas_ai._segmentation._single_sample_segmentation import (
            SingleSampleSegmentationWidget,
        )

        from napari_roxas_ai._workspace import (
            Key,
            Sample,
            SampleMetadata,
            SamplePaths,
            Workspace,
        )

        viewer = make_napari_viewer()
        sample = Workspace.of(viewer).sample = Sample(
            SamplePaths("sample_01"), SampleMetadata()
        )
        scan_layer = viewer.add_image(
            create_test_image(),
            name="sample_01.scan",
            metadata={"sample_name": "sample_01", "sample_stem_path": "sample_01"},
        )
        dummy_self = MagicMock()
        dummy_self._viewer = viewer
        dummy_self.input_layer = scan_layer
        dummy_self.settings = _single_sample_segmentation.SettingsManager()
        dummy_self.cells_model_file = "TEST_FAKE_CELLS.pth"
        dummy_self.rings_model_file = None
        dummy_self.decay_model_file = None

        results = {
            "cells": {
                "data": np.ones((100, 100), dtype=np.uint8),
                "name": "sample_01.cells",
            }
        }
        with patch.object(
            _single_sample_segmentation, "TBR_save_layers_annotated_image"
        ) as mock_annotate:
            SingleSampleSegmentationWidget._add_result_layers(dummy_self, results)

        assert viewer.layers["sample_01.cells"].metadata["_is_dirty"] is True
        mock_annotate.assert_called_once_with(viewer.layers, "sample_01")
        # The run's values are the sample's
        assert sample.metadata[Key.CELLS_SEGMENTATION_MODEL] == "TEST_FAKE_CELLS.pth"
        assert sample.metadata[Key.CELLS_SEGMENTATION_DATETIME]

    def test_default_rings_model_preselected(self, mock_settings):
        """A version of the default is preselected, not the first one listed."""
        from napari_roxas_ai._segmentation._single_sample_segmentation import (
            SingleSampleSegmentationWidget,
        )

        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("TEST_FAKE_OTHER.pt", "TEST_FAKE_DEFAULT_v2.0.pt"),
        ), patch(
            "napari_roxas_ai._segmentation._single_sample_segmentation.DEFAULT_RINGS_MODEL",
            "TEST_FAKE_DEFAULT.pt",
        ), patch(
            "napari_roxas_ai._segmentation._single_sample_segmentation.SettingsManager",
            return_value=mock_settings,
        ), patch(
            "napari_roxas_ai._segmentation._single_sample_segmentation.install_unsaved_changes_guard"
        ):
            viewer = MagicMock()
            viewer.layers = []
            widget = SingleSampleSegmentationWidget(viewer)

        assert (
            widget._rings_model_weights_file.value
            == "TEST_FAKE_DEFAULT_v2.0.pt"
        )

    def test_extract_base_name(self, mock_settings):
        """Test extracting base name from layer name."""
        from napari_roxas_ai._segmentation._single_sample_segmentation import (
            SingleSampleSegmentationWidget,
        )

        # Configure settings
        mock_settings.get.return_value = [".scan"]

        # Pass static method a mock self
        mock_self = MagicMock()
        mock_self.settings = mock_settings

        # Test the method directly
        base_name = SingleSampleSegmentationWidget._extract_base_name(
            mock_self, "sample1.scan"
        )
        assert base_name == "sample1"

        # Test without scan extension
        base_name = SingleSampleSegmentationWidget._extract_base_name(
            mock_self, "other_name"
        )
        assert base_name == "other_name"

    def test_widget_structure_and_valid_layers(self, mock_settings):
        """Test SingleSampleSegmentationWidget elements and layer detection."""
        from napari_roxas_ai._segmentation._single_sample_segmentation import (
            SingleSampleSegmentationWidget,
        )

        viewer = MagicMock()
        image_layer = MagicMock()
        image_layer.name = "sample1.scan"
        type(image_layer).__name__ = "Image"
        # Mock isinstance check
        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("dummy_model.pth",),
        ), patch(
            "napari_roxas_ai._segmentation._single_sample_segmentation.SettingsManager",
            return_value=mock_settings,
        ), patch(
            "napari.layers.Image", (type(image_layer),)
        ), patch(
            "napari_roxas_ai._segmentation._single_sample_segmentation.install_unsaved_changes_guard"
        ):
            viewer.layers = [image_layer]
            widget = SingleSampleSegmentationWidget(viewer)
            # Check that there is no _input_layer_combo attribute
            assert not hasattr(widget, "_input_layer_combo")
            # Check labels and row containers
            assert widget._segment_cells_checkbox.label == "Cell Segmentation:"
            assert widget._segment_rings_checkbox.label == "Ring Segmentation:"
            assert widget._cells_model_weights_file.label == ""
            assert widget._rings_model_weights_file.label == ""
            assert widget._cells_row.layout == "horizontal"
            assert widget._rings_row.layout == "horizontal"
            assert widget._segment_cells_checkbox in widget._cells_row
            assert widget._cells_model_weights_file in widget._cells_row
            assert widget._segment_rings_checkbox in widget._rings_row
            assert widget._rings_model_weights_file in widget._rings_row
            assert (
                widget._segment_cells_checkbox.native.width()
                == widget._segment_rings_checkbox.native.width()
            )
            assert (
                widget._cells_model_weights_file.native.width()
                == widget._rings_model_weights_file.native.width()
            )
            assert widget._run_segmentation_button.enabled is True

            # Untick both checkboxes -> button disabled
            widget._segment_cells_checkbox.value = False
            widget._segment_rings_checkbox.value = False
            assert widget._run_segmentation_button.enabled is False

            # Tick one checkbox back -> button enabled
            widget._segment_cells_checkbox.value = True
            assert widget._run_segmentation_button.enabled is True

            widget._segment_cells_checkbox.value = False
            widget._segment_rings_checkbox.value = True
            assert widget._run_segmentation_button.enabled is True

            valid = widget._get_valid_layers()
            assert valid == [image_layer]


class FakeCellsModel:
    """Finds one cell in the middle of the image, in two patches."""

    def infer_steps(self, img):
        labels = np.zeros(img.shape[:2])
        labels[40:60, 40:60] = 255
        yield 1, 2
        yield 2, 2
        return labels

    def infer(self, img):
        steps = self.infer_steps(img)
        while True:
            try:
                next(steps)
            except StopIteration as stop:
                return stop.value


class FakeRingsModel:
    """Finds two horizontal ring boundaries."""

    def infer(self, img):
        width = img.shape[1]
        boundaries = [
            torch.tensor([[30, 0], [30, width - 1]]),
            [[60, 0], [60, width - 1]],
        ]
        return np.zeros(img.shape[:2], dtype=np.uint8), boundaries


@pytest.fixture
def fake_models(monkeypatch):
    """Replace the model loading by the fake models."""
    from napari_roxas_ai._segmentation import _operations

    monkeypatch.setattr(
        _operations, "load_cells_model", lambda path, try_gpu: FakeCellsModel()
    )
    monkeypatch.setattr(
        _operations, "load_rings_model", lambda path, try_gpu: FakeRingsModel()
    )


def _run(generator):
    """The events and the result of an operation."""
    events = []
    while True:
        try:
            events.append(next(generator))
        except StopIteration as stop:
            return events, stop.value


class TestSingleSegmentationOperation:
    def test_cells_and_rings_are_segmented(self, test_image, fake_models):
        from napari_roxas_ai._segmentation._operations import segment_sample

        _, results = _run(
            segment_sample(
                test_image,
                Path("cells.pth"),
                Path("rings.pth"),
                False,
                "s.cells",
                "s.rings",
            )
        )

        cells = results["cells"]
        assert cells["name"] == "s.cells"
        assert set(np.unique(cells["data"])) == {0, 1}
        rings = results["rings"]
        assert rings["name"] == "s.rings"
        assert rings["data"].dtype == np.int32
        # The dummy top boundary first, then the found ones as lists
        assert rings["features"]["RBXY"].tolist() == [
            [[0, 0], [0, 99]],
            [[30, 0], [30, 99]],
            [[60, 0], [60, 99]],
        ]

    def test_only_the_chosen_parts_are_segmented(
        self, test_image, fake_models
    ):
        from napari_roxas_ai._segmentation._operations import segment_sample

        _, results = _run(
            segment_sample(
                test_image,
                None,
                Path("rings.pth"),
                False,
                "s.cells",
                "s.rings",
            )
        )
        assert list(results) == ["rings"]


class FakeDecayModel:
    """Finds decay over the top-left corner of the fake cell (40:60)."""

    def infer_steps(self, img):
        mask = np.zeros(img.shape[:2], dtype=np.uint8)
        mask[30:45, 30:45] = 1
        yield 1, 1
        return mask


class TestDecayAnalysis:
    def test_cells_touching_decay_are_removed(self):
        from napari_roxas_ai._utils._segmentation_postprocess import (
            remove_components_intersecting,
        )

        cells = np.zeros((10, 10), dtype=np.uint8)
        cells[1:3, 1:3] = 1  # touches the decay
        cells[6:8, 6:8] = 1  # does not
        decay = np.zeros_like(cells)
        decay[2, 2] = 1

        kept = remove_components_intersecting(cells, decay)

        assert kept[1:3, 1:3].sum() == 0
        assert kept[6:8, 6:8].all()

    def test_detect_cells_with_decay(self, test_image):
        from napari_roxas_ai._segmentation._operations import detect_cells

        events, without = _run(detect_cells(test_image, FakeCellsModel()))
        assert without.sum() == 400
        assert [f for f, _ in events] == [0.5, 1.0]

        events, with_decay = _run(
            detect_cells(test_image, FakeCellsModel(), FakeDecayModel())
        )
        assert with_decay.sum() == 0
        # Decay is the first half of the progress, cells the second
        assert [f for f, _ in events] == [0.5, 0.75, 1.0]
        assert events[0][1] == "Detecting decay 1/1"

    def test_segment_sample_runs_the_decay_model(
        self, test_image, fake_models, monkeypatch
    ):
        from napari_roxas_ai._segmentation import _operations

        monkeypatch.setattr(
            _operations,
            "load_decay_model",
            lambda path, try_gpu: FakeDecayModel(),
        )
        _, results = _run(
            _operations.segment_sample(
                test_image,
                Path("cells.pth"),
                None,
                False,
                "s.cells",
                "s.rings",
                Path("decay.pt"),
            )
        )
        assert results["cells"]["data"].sum() == 0


SINGLE = "napari_roxas_ai._segmentation._single_sample_segmentation"


@pytest.fixture
def single_widget(make_napari_viewer, sync_runner):
    """The widget with a scan in the viewer; the project is left alone."""
    from napari_roxas_ai._segmentation._single_sample_segmentation import (
        SingleSampleSegmentationWidget,
    )

    from napari_roxas_ai._workspace import (
        Key,
        Sample,
        SampleMetadata,
        SamplePaths,
        Workspace,
    )

    viewer = make_napari_viewer()
    Workspace.of(viewer).sample = Sample(
        SamplePaths("sample_01"),
        SampleMetadata({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2015}),
    )
    viewer.add_image(
        create_test_image(),
        name="sample_01.scan",
        metadata={"sample_name": "sample_01", "sample_stem_path": "sample_01"},
    )
    with (
        patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("TEST_FAKE_RINGS.pt",),
        ),
    ):
        widget = SingleSampleSegmentationWidget(viewer)
    with patch(f"{SINGLE}.TBR_save_layers_annotated_image"):
        yield viewer, widget


class TestSingleSegmentationWidget:
    def test_segmented_layers_are_added(self, single_widget, fake_models):
        viewer, widget = single_widget

        widget._run_segmentation_button.press()

        assert viewer.layers["sample_01.cells"].metadata["_is_dirty"] is True
        # Without the decay analysis
        assert viewer.layers["sample_01.cells"].metadata["cells_decay_model"] is None
        # The two found ring boundaries, dated from the sample's year
        rings = viewer.layers["sample_01.rings"]
        assert len(rings.features) == 2
        assert rings.features["YEAR"].max() == 2015
        sample = Workspace.of(viewer).sample
        assert sample.metadata[Key.RINGS_SEGMENTATION_MODEL] == "TEST_FAKE_RINGS.pt"
        assert widget._run_segmentation_button.enabled

    def test_decay_analysis_removes_the_cells_in_decay(
        self, single_widget, fake_models, monkeypatch
    ):
        from napari_roxas_ai._segmentation import _operations

        viewer, widget = single_widget
        loaded = []
        monkeypatch.setattr(
            _operations,
            "load_decay_model",
            lambda path, try_gpu: loaded.append(path) or FakeDecayModel(),
        )
        widget._decay_model_weights_file.choices = ("TEST_FAKE_DECAY.pt",)
        # Only chosen with the decay analysis
        assert not widget._decay_model_weights_file.enabled
        widget._use_decay_checkbox.value = True
        assert widget._decay_model_weights_file.enabled
        widget._decay_model_weights_file.value = "TEST_FAKE_DECAY.pt"

        widget._run_segmentation_button.press()

        assert [p.name for p in loaded] == ["TEST_FAKE_DECAY.pt"]
        assert viewer.layers["sample_01.cells"].data.sum() == 0
        assert viewer.layers["sample_01.cells"].metadata["cells_decay_model"] == "TEST_FAKE_DECAY.pt"

    def test_unchecking_the_cells_disables_the_decay_analysis(
        self, single_widget
    ):
        _, widget = single_widget
        assert widget._decay_row.enabled

        widget._segment_cells_checkbox.value = False

        assert not widget._decay_row.enabled

    def test_failed_segmentation_reports_and_leaves_the_widget_usable(
        self, single_widget, monkeypatch
    ):
        from napari_roxas_ai._job_runner import _runner
        from napari_roxas_ai._segmentation import _operations

        viewer, widget = single_widget

        def broken(path, try_gpu):
            raise RuntimeError("no GPU memory")

        monkeypatch.setattr(_operations, "load_cells_model", broken)
        errors = []
        monkeypatch.setattr(_runner, "show_error", errors.append)

        widget._run_segmentation_button.press()

        assert errors == ["Segmentation failed: no GPU memory"]
        assert "sample_01.cells" not in viewer.layers
        assert widget._run_segmentation_button.enabled


class TestBatchSampleSegmentation:
    """Tests for batch sample segmentation functionality."""

    def test_batch_segmentation_widget_layout_and_visibility(self):
        """Test BatchSampleSegmentationWidget row layout and model toggles."""
        from napari_roxas_ai._segmentation._batch_sample_segmentation import (
            BatchSampleSegmentationWidget,
        )

        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("model1.pth", "model2.pth"),
        ):
            widget = BatchSampleSegmentationWidget(MagicMock())

            # Check row containers and labels
            assert widget._segment_cells_checkbox.label == "Cell Segmentation:"
            assert widget._segment_rings_checkbox.label == "Ring Segmentation:"
            assert widget._cells_model_weights_file.label == ""
            assert widget._rings_model_weights_file.label == ""

            # Check rows in widget layout
            assert widget[0] is widget._project_directory_row
            assert widget[1] is widget._process_processed_checkbox
            assert widget[2] is widget._handpick_files_checkbox
            assert widget[3] is widget._file_selection_container
            assert widget[4] is widget._reverse_selection_button
            assert widget[5] is widget._cells_row
            assert widget[6] is widget._decay_row
            assert widget[7] is widget._rings_row
            assert widget[8] is widget._run_segmentation_button

            # Check checkbox labels and tooltips
            assert (
                widget._process_processed_checkbox.label
                == "Include Previously Segmented Images"
            )
            assert (
                widget._process_processed_checkbox.tooltip
                == "Also include images for which a rings or cells file already exists."
            )
            assert (
                widget._handpick_files_checkbox.label
                == "Manually Select Files To Process:"
            )

            # Check that checkbox widths are equalized
            assert (
                widget._segment_cells_checkbox.native.width()
                == widget._segment_rings_checkbox.native.width()
            )
            assert (
                widget._cells_model_weights_file.native.width()
                == widget._rings_model_weights_file.native.width()
            )

            # Initial state
            assert widget._segment_cells_checkbox.value is True
            assert widget._cells_model_weights_file.enabled
            assert widget._segment_rings_checkbox.value is True
            assert widget._rings_model_weights_file.enabled
            assert widget._run_segmentation_button.enabled is True

            # Untick cells -> its model is greyed out
            widget._segment_cells_checkbox.value = False
            assert not widget._cells_model_weights_file.enabled
            assert widget._run_segmentation_button.enabled is True

            # Untick rings too -> nothing to run
            widget._segment_rings_checkbox.value = False
            assert not widget._rings_model_weights_file.enabled
            assert widget._run_segmentation_button.enabled is False

            # Tick cells again -> its model can be chosen and run is enabled
            widget._segment_cells_checkbox.value = True
            assert widget._cells_model_weights_file.enabled
            assert widget._run_segmentation_button.enabled is True

    def test_run_segmentation_picks_up_files_added_after_opening(
        self, tmp_path, sync_runner
    ):
        """Images prepared while the widget is open are found when running."""
        from napari_roxas_ai._segmentation import _batch_sample_segmentation
        from napari_roxas_ai._segmentation._batch_sample_segmentation import (
            BatchSampleSegmentationWidget,
        )

        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("model1.pth", "model2.pth"),
        ):
            widget = BatchSampleSegmentationWidget(MagicMock())
            widget._handpick_files_checkbox.value = False
            widget.input_directory_path = str(tmp_path)
            widget._refresh_file_list()
            assert widget.source_files == []

            # The project is prepared while the widget is open
            scan = tmp_path / "sample1.scan.jpg"
            scan.touch()

            segmented = []

            def fake_segment_samples(scan_file_paths, *args):
                segmented.extend(scan_file_paths)
                yield from ()

            with (
                patch.object(
                    _batch_sample_segmentation,
                    "segment_samples",
                    fake_segment_samples,
                ),
                patch.object(
                    _batch_sample_segmentation, "show_warning"
                ) as mock_warning,
            ):
                widget._run_segmentation_button.press()

            mock_warning.assert_not_called()
            assert segmented == [str(scan)]

            # Ticking the manual selection lists it as well
            scan2 = tmp_path / "sample2.scan.jpg"
            scan2.touch()
            widget._handpick_files_checkbox.value = True
            assert set(widget._file_select_widget.choices) == {
                "sample1.scan.jpg",
                "sample2.scan.jpg",
            }

    def test_files_prepared_by_other_widgets_are_listed(self, tmp_path):
        """Images prepared while the widget is open appear in the manual selection."""
        from napari_roxas_ai._segmentation._batch_sample_segmentation import (
            BatchSampleSegmentationWidget,
        )
        from napari_roxas_ai._utils._project_files_events import (
            notify_project_files_changed,
        )

        (tmp_path / "sample1.scan.jpg").touch()
        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("model1.pth", "model2.pth"),
        ):
            widget = BatchSampleSegmentationWidget(MagicMock())
            widget.input_directory_path = str(tmp_path)
            widget._refresh_file_list()
            widget._file_select_widget.value = ["sample1.scan.jpg"]

            (tmp_path / "sample2.scan.jpg").touch()
            notify_project_files_changed(tmp_path)

            assert set(widget._file_select_widget.choices) == {
                "sample1.scan.jpg",
                "sample2.scan.jpg",
            }
            # The manual selection is kept
            assert widget._file_select_widget.value == ["sample1.scan.jpg"]

            # Files of another project are ignored
            (tmp_path / "sample3.scan.jpg").touch()
            notify_project_files_changed(tmp_path / "other")
            assert "sample3.scan.jpg" not in widget._file_select_widget.choices

    def test_failed_batch_tells_the_listeners_and_leaves_the_widget_usable(
        self, tmp_path, sync_runner, monkeypatch
    ):
        from napari_roxas_ai._job_runner import _runner
        from napari_roxas_ai._segmentation import _batch_sample_segmentation
        from napari_roxas_ai._segmentation._batch_sample_segmentation import (
            BatchSampleSegmentationWidget,
        )

        (tmp_path / "sample1.scan.jpg").touch()
        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("model1.pth", "model2.pth"),
        ):
            widget = BatchSampleSegmentationWidget(MagicMock())
            widget._handpick_files_checkbox.value = False
            widget.input_directory_path = str(tmp_path)

            def failing_segment_samples(*args):
                raise RuntimeError("no models")
                yield

            errors = []
            monkeypatch.setattr(_runner, "show_error", errors.append)
            with (
                patch.object(
                    _batch_sample_segmentation,
                    "segment_samples",
                    failing_segment_samples,
                ),
                patch.object(
                    _batch_sample_segmentation, "notify_project_files_changed"
                ) as notify,
            ):
                widget._run_segmentation_button.press()

            # Also told after a failure: some samples may have been written
            notify.assert_called_once_with(str(tmp_path), source=widget)
            assert errors == ["Batch segmentation failed: no models"]
            assert widget._run_segmentation_button.enabled

    def test_batch_segmentation_widget_file_selection_and_filtering(
        self, tmp_path
    ):
        """Test file list filtering, handpicking and reverse selection in BatchSampleSegmentationWidget."""
        from napari_roxas_ai._segmentation._batch_sample_segmentation import (
            BatchSampleSegmentationWidget,
        )
        from napari_roxas_ai._settings import SettingsManager

        # Create dummy scan files and output files
        scan1 = tmp_path / "sample1.scan.jpg"
        scan1.touch()
        scan2 = tmp_path / "sample2.scan.jpg"
        scan2.touch()
        # sample2 has an existing rings file
        rings2 = tmp_path / "sample2.rings.svg"
        rings2.touch()

        with patch(
            "napari_roxas_ai._assets_files.AssetComboBox._files",
            return_value=("model1.pth", "model2.pth"),
        ):
            widget = BatchSampleSegmentationWidget(MagicMock())
            widget.input_directory_path = str(tmp_path)
            widget._refresh_file_list()

            # With _process_processed_checkbox = True (default), both scan1 and scan2 are included
            assert str(scan1) in widget.source_files
            assert str(scan2) in widget.source_files
            assert len(widget.source_files) == 2

            # When unchecked, scan2 is excluded because its rings file exists
            widget._process_processed_checkbox.value = False
            widget._refresh_file_list()
            assert str(scan1) in widget.source_files
            assert str(scan2) not in widget.source_files
            assert len(widget.source_files) == 1

            # Test handpick checkbox default and toggling
            assert widget._handpick_files_checkbox.value is True
            assert not widget._file_selection_container.native.isHidden()
            assert not widget._reverse_selection_button.native.isHidden()

            # Untick handpick checkbox
            widget._handpick_files_checkbox.value = False
            widget._toggle_file_selection()
            assert widget._file_selection_container.native.isHidden()
            assert widget._reverse_selection_button.native.isHidden()

            # Re-tick handpick checkbox
            widget._process_processed_checkbox.value = True
            widget._refresh_file_list()
            widget._handpick_files_checkbox.value = True
            widget._toggle_file_selection()
            assert not widget._file_selection_container.native.isHidden()
            assert not widget._reverse_selection_button.native.isHidden()
            assert hasattr(widget, "_file_select_widget")
            assert len(widget._file_select_widget.choices) == 2

            # Test selection and reverse selection
            widget._file_select_widget.value = [widget._file_select_widget.choices[0]]
            assert len(widget._get_selected_file_paths()) == 1

            widget._reverse_file_selection()
            assert len(widget._file_select_widget.value) == 1
            assert widget._file_select_widget.value[0] == widget._file_select_widget.choices[1]
            assert widget._get_selected_file_paths() == [str(scan2)]


class TestBatchSegmentationOperation:
    """The batch operation, with fake models and file access."""

    @pytest.fixture
    def scans(self, sample_image_dir, fake_models):
        from napari_roxas_ai._segmentation import _operations

        written = []
        read = MagicMock(
            side_effect=[
                (
                    create_test_image(),
                    {
                        "metadata": {
                            "sample_name": "sample_01",
                            "sample_stem_path": "sample_01",
                        },
                        "scale": (1.0, 1.0),
                    },
                    "image",
                ),
                OSError("broken"),
                (
                    create_test_image(),
                    {
                        "metadata": {"sample_name": "sample_03"},
                        "scale": (1, 1),
                    },
                    "image",
                ),
            ]
        )
        with (
            patch.object(_operations, "read_scan_file", read),
            patch.object(
                _operations,
                "write_cells",
                side_effect=lambda paths, *a: written.append(
                    f"{paths.name}.cells"
                ),
            ),
            patch.object(
                _operations,
                "write_rings",
                side_effect=lambda paths, *a: written.append(
                    f"{paths.name}.rings"
                ),
            ),
            patch.object(
                _operations, "save_sample_annotated_image"
            ) as annotate,
        ):
            yield written, annotate

    def _segment(self, sample_image_dir, cells=True, rings=True):
        from napari_roxas_ai._segmentation._operations import segment_samples

        return segment_samples(
            [
                str(sample_image_dir / f"sample_0{i}.scan.tif")
                for i in (1, 2, 3)
            ],
            Path("/m/TEST_FAKE_CELLS.pth") if cells else None,
            Path("/m/TEST_FAKE_RINGS.pt") if rings else None,
            False,
            2020,
        )

    def test_samples_are_written_and_failures_skipped(
        self, sample_image_dir, scans, capsys
    ):
        written, annotate = scans

        events, _ = _run(self._segment(sample_image_dir))

        assert written == [
            "sample_01.cells",
            "sample_01.rings",
            "sample_03.cells",
            "sample_03.rings",
        ]
        assert annotate.call_count == 2
        # The run is recorded in the sample's metadata file
        metadata = json.loads(
            (sample_image_dir / "sample_01.metadata.json").read_text()
        )
        assert metadata["cells_segmentation_model"] == "TEST_FAKE_CELLS.pth"
        assert metadata["rings_segmentation_model"] == "TEST_FAKE_RINGS.pt"
        assert metadata["rings_outmost_complete_year"] == 2020
        out = capsys.readouterr().out
        assert (
            "[Batch Segmentation] [1/3] sample_01.scan.tif: "
            "Cells (TEST_FAKE_CELLS.pth), Rings (TEST_FAKE_RINGS.pt)"
        ) in out
        assert (
            "[Batch Segmentation] [2/3] Error processing sample_02.scan.tif: "
            "broken"
        ) in out
        # Only the summary is shown
        messages = [e.text for e in events if isinstance(e, Message)]
        assert messages == [
            "[Batch Segmentation] Completed 2 of 3 file(s) successfully."
        ]

    def test_cells_only_writes_the_annotated_image(
        self, sample_image_dir, scans
    ):
        written, annotate = scans

        _run(self._segment(sample_image_dir, rings=False))

        assert written == ["sample_01.cells", "sample_03.cells"]
        args, kwargs = annotate.call_args_list[0]
        assert args[0].base.resolve() == (
            sample_image_dir / "sample_01"
        ).resolve()
        assert args[1].empty
        assert kwargs["cells_data"] is not None

    def test_cancelling_stops_between_samples(self, sample_image_dir, scans):
        written, _ = scans

        outcome = run_job_sync(
            Job("Batch segmentation", lambda: self._segment(sample_image_dir)),
            should_cancel=lambda: len(written) > 0,
        )

        assert outcome.status is JobStatus.CANCELLED
        # The first sample is complete, the next ones are not started
        assert written == ["sample_01.cells", "sample_01.rings"]


@pytest.mark.parametrize(
    "module, widget_class",
    [
        ("_single_sample_segmentation", "SingleSampleSegmentationWidget"),
        ("_batch_sample_segmentation", "BatchSampleSegmentationWidget"),
    ],
)
def test_run_is_enabled_once_the_models_are_listed(
    module, widget_class, make_napari_viewer, tmp_path, monkeypatch
):
    import dataclasses

    from napari_roxas_ai._assets_files import (
        CELLS_MODELS,
        DECAY_MODELS,
        RINGS_MODELS,
        assets_updated,
    )

    widget_module = importlib.import_module(
        f"napari_roxas_ai._segmentation.{module}"
    )
    cells = dataclasses.replace(
        CELLS_MODELS,
        directory=tmp_path / "cells",
        required=("TEST_FAKE_CELLS.pth",),
    )
    rings = dataclasses.replace(
        RINGS_MODELS,
        directory=tmp_path / "rings",
        required=("TEST_FAKE_RINGS.pt",),
    )
    # Not used by default: no models, and none downloaded
    decay = dataclasses.replace(
        DECAY_MODELS,
        directory=tmp_path / "decay",
        required=("TEST_FAKE_DECAY.pt",),
    )
    monkeypatch.setattr(widget_module, "CELLS_MODELS", cells)
    monkeypatch.setattr(widget_module, "RINGS_MODELS", rings)
    monkeypatch.setattr(widget_module, "DECAY_MODELS", decay)
    with patch.object(widget_module, "install_unsaved_changes_guard", create=True):
        widget = getattr(widget_module, widget_class)(make_napari_viewer())
    assert not widget._run_segmentation_button.enabled

    # The models are downloaded
    for asset in (cells, rings):
        asset.directory.mkdir()
        for name in asset.required:
            (asset.directory / name).write_bytes(b"weights")
    assets_updated.emit()

    assert widget._run_segmentation_button.enabled


if __name__ == "__main__":
    pytest.main(["-v", __file__])
