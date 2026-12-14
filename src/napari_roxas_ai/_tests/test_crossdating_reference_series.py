import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai._crossdating import _cross_dating_plotter as plotter_module
from napari_roxas_ai._crossdating import _layer_dating
from napari_roxas_ai._crossdating._cross_dating_plotter import CrossDatingPlotterWidget
from napari_roxas_ai._preparation._operations import save_metadata
from napari_roxas_ai._utils._metadata_keys import NO_REFERENCE_SERIES
from napari_roxas_ai._workspace import SamplePaths


class _Plotter(CrossDatingPlotterWidget):
    """
    The plotter reduced to what the export tests touch.

    Built without its __init__, which would need a viewer, a rings layer and a
    crossdating file to say anything about exporting.
    """

    def __init__(self, layer, series, metadata_path, exported=True):
        self._layer = layer
        self.reference_picker = SimpleNamespace(series_name=series)
        self._metadata_path = metadata_path
        self._exported = exported

    @property
    def _input_layer(self):
        return self._layer

    def _sample_metadata_path(self):
        return self._metadata_path

    def save_crossdating_plot_image(self, out_dir, sample_name):
        return self._metadata_path if self._exported else None


@pytest.fixture
def sample(tmp_path):
    """A prepared sample: metadata on disk and a layer holding it."""
    path = tmp_path / "MEN.FICU_RAL16A.metadata.json"
    stored = {
        "sample_name": "MEN.FICU_RAL16A",
        "spatial_resolution": 2.2675,
        "reference_series": NO_REFERENCE_SERIES,
    }
    path.write_text(json.dumps(stored, indent=4), encoding="utf-8")

    layer = SimpleNamespace(name="MEN.FICU_RAL16A.rings", metadata=dict(stored))
    return layer, path


def _stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


def test_exporting_a_plot_records_its_reference_series(sample):
    layer, path = sample
    plotter = _Plotter(layer, "RAL16A", path)

    plotter._export_plot()

    assert _stored(path)["reference_series"] == "RAL16A"
    assert layer.metadata["reference_series"] == "RAL16A"


def test_a_failed_export_records_nothing(sample):
    """No plot, no statement about the crossdating."""
    layer, path = sample
    plotter = _Plotter(layer, "RAL16A", path, exported=False)

    plotter._export_plot()

    assert _stored(path)["reference_series"] == NO_REFERENCE_SERIES
    assert layer.metadata["reference_series"] == NO_REFERENCE_SERIES


def test_only_the_reference_series_is_written(sample):
    """The other keys of the shared metadata file must not be touched."""
    layer, path = sample
    before = _stored(path)
    plotter = _Plotter(layer, "RAL16A", path)

    plotter._export_plot()

    after = _stored(path)
    assert after["spatial_resolution"] == before["spatial_resolution"]
    assert after["sample_name"] == before["sample_name"]
    assert set(after) == set(before)


def test_a_missing_metadata_file_is_not_created(sample, tmp_path):
    """
    The metadata file belongs to the sample, not to the plot export: a sample
    whose file is gone is a problem to report, not one to paper over with a
    file holding a single key.
    """
    layer, _ = sample
    missing = tmp_path / "gone.metadata.json"
    plotter = _Plotter(layer, "RAL16A", missing)

    plotter._export_plot()

    assert not missing.exists()


# ------------------------------------------------ the key is always there


def test_a_prepared_sample_carries_the_key(tmp_path):
    """
    Every sample has the entry from the moment it is prepared, so a file
    without it means a sample prepared by a version that predates it, not a
    sample the crossdating widget has yet to touch.
    """
    paths = SamplePaths((tmp_path / "MEN.FICU_RAL16A").as_posix())
    save_metadata({"sample_name": "MEN.FICU_RAL16A"}, paths)

    assert _stored(paths.metadata)["reference_series"] == NO_REFERENCE_SERIES


def test_preparation_keeps_a_reference_series_it_is_given(tmp_path):
    """The default must not overwrite the entry of a re-prepared sample."""
    paths = SamplePaths((tmp_path / "MEN.FICU_RAL16A").as_posix())
    save_metadata(
        {"sample_name": "MEN.FICU_RAL16A", "reference_series": "RAL16A"},
        paths,
    )

    assert _stored(paths.metadata)["reference_series"] == "RAL16A"


def test_re_preparation_keeps_what_the_file_has(tmp_path):
    """The metadata is merged into the file: re-preparing a sample keeps
    its reference series and what else the file holds."""
    paths = SamplePaths((tmp_path / "S1").as_posix())
    paths.metadata.write_text(
        json.dumps({"reference_series": "RAL16A", "unknown_key": 1})
    )

    save_metadata({"sample_name": "S1", "spatial_resolution": 2}, paths)

    assert _stored(paths.metadata) == {
        "reference_series": "RAL16A",
        "unknown_key": 1,
        "sample_name": "S1",
        "spatial_resolution": 2.0,
    }


# ------------------------------------------------------- the floating window


def test_apply_and_close_applies_then_closes_the_popup(
    make_napari_viewer, qtbot, monkeypatch
):
    viewer = make_napari_viewer()
    widget = CrossDatingPlotterWidget(viewer)
    dock = viewer.window.add_dock_widget(
        widget, name="7 – Visual crossdating", area="right"
    )
    qtbot.waitUntil(dock.isFloating)
    applied = []
    monkeypatch.setattr(
        widget, "_apply_offset_to_layer", lambda: applied.append(True)
    )
    widget._apply_and_close_button.native.click()

    assert applied == [True]
    assert "7 – Visual crossdating" not in viewer.window.dock_widgets


def test_without_a_crossdating_file_only_a_message_is_shown(
    make_napari_viewer, qtbot, tmp_path
):
    """Applying without a reference would redate the sample for nothing."""
    import napari.layers

    viewer = make_napari_viewer()
    viewer.add_layer(napari.layers.Labels(
        np.zeros((10, 10), dtype=np.uint32),
        name="S1.rings",
        # Searched next to its file, not in the configured project directory
        metadata={"sample_name": "S1", "path": str(tmp_path / "S1.rings.tif")},
    ))
    widget = CrossDatingPlotterWidget(viewer)
    viewer.window.add_dock_widget(
        widget, name="7 – Visual crossdating", area="right"
    )

    assert widget._content_page.isHidden()
    assert not widget._message_page.isHidden()
    assert "No crossdating file" in widget._message.text()


# ----------------------------------------------------- the widget at work


@pytest.fixture
def crossdating(make_napari_viewer, qtbot, tmp_path, monkeypatch):
    """
    The widget on a 10-ring sample dated 1991-2000, with a crossdating file
    whose "RAL16A" series matches the sample in 2051-2060. Everything it
    writes stays in tmp_path.
    """
    import napari.layers

    years = np.arange(1900, 2100)
    rng = np.random.RandomState(7)
    reference = rng.rand(len(years)) * 100 + 50
    other = rng.rand(len(years)) * 100 + 50
    widths = reference[2051 - 1900:2061 - 1900].copy()
    pd.DataFrame(
        {"RAL16A": reference, "UNRELATED_SERIES": other}, index=pd.Index(years, name="YEAR")
    ).to_csv(tmp_path / "ref.crossdating.txt", sep="\t")

    # A sample without a stem path, so its files are found next to its layer
    # file instead of in the configured project directory
    metadata_path = tmp_path / "S1.metadata.json"
    metadata_path.write_text(json.dumps(
        {"sample_name": "S1", "reference_series": NO_REFERENCE_SERIES}
    ), encoding="utf-8")
    image_width, resolution = 10, 1.0
    layer = napari.layers.Labels(
        np.zeros((10, image_width), dtype=np.uint32),
        name="S1.rings",
        features=pd.DataFrame({
            "YEAR": np.arange(1991, 2001),
            # Width of year Y: cells_above(Y) - cells_above(Y - 1), per pixel column
            "cells_above": np.cumsum(widths * image_width * resolution),
            "enabled": True,
        }),
        metadata={
            "rings_outmost_complete_year": 2000,
            "spatial_resolution": resolution,
            "sample_name": "S1",
            "path": str(tmp_path / "S1.rings.tif"),
            "file_path": str(tmp_path / "S1.rings.tif"),
        },
    )
    monkeypatch.setattr(
        _layer_dating, "update_rings_geometries",
        lambda rings_table, last_year, image_shape: (rings_table, layer.data, layer.colormap),
    )
    monkeypatch.setattr(plotter_module, "TBR_save_layers_annotated_image", lambda *args: None)

    viewer = make_napari_viewer()
    viewer.add_layer(layer)
    widget = CrossDatingPlotterWidget(viewer)
    monkeypatch.setattr(widget, "_sync_rings_editor_year", lambda: None)
    qtbot.addWidget(widget.native)
    widget.native.resize(1200, 800)
    widget.native.show()
    qtbot.waitExposed(widget.native)
    return SimpleNamespace(widget=widget, layer=layer, metadata_path=metadata_path, tmp_path=tmp_path)


def _sample_years(widget):
    years = widget.timeline.sample_years
    return int(years.min()), int(years.max())


def _checked(widget):
    return [button.isChecked() for button in widget.overlap_picker.option_buttons]


def test_opening_shows_the_sample_against_its_crossdating_file(crossdating):
    widget = crossdating.widget

    assert widget.reference_picker.file_combo.currentText() == "ref.crossdating.txt"
    # No series matches "S1", so the one with the closest name
    assert widget.reference_picker.series_name == "RAL16A"
    assert _sample_years(widget) == (1991, 2000)
    assert widget.timeline.offset == 0

    # The best overlaps are found right away, but nothing is moved
    best = widget.overlap_picker.overlaps[0]
    assert (best.start_year, best.end_year) == (2051, 2060)
    assert _checked(widget) == [False, False, False]


def test_picking_an_overlap_moves_the_series_there(crossdating):
    widget = crossdating.widget

    widget.overlap_picker.option_buttons[0].click()

    assert widget.timeline.offset == 60
    assert _sample_years(widget) == (2051, 2060)
    # The view isn't recentered: only its right edge follows the series
    assert tuple(round(v) for v in widget.timeline.shown_years) == (1981, 2070)
    assert _checked(widget) == [True, False, False]

    # Moved elsewhere, the series is at none of the overlaps
    widget.timeline.nudge_offset(1)
    assert _checked(widget) == [False, False, False]


def test_the_last_ring_year_follows_the_series(crossdating):
    widget = crossdating.widget
    assert widget.overlap_picker.year == 2000

    widget.overlap_picker.option_buttons[0].click()
    assert widget.overlap_picker.year == 2060

    widget.timeline.nudge_offset(-1)
    assert widget.overlap_picker.year == 2059


def test_entering_a_last_ring_year_moves_the_series_there(crossdating):
    widget = crossdating.widget

    widget.overlap_picker.year_spinbox.setValue(2060)

    assert widget.timeline.offset == 60
    assert _sample_years(widget) == (2051, 2060)
    # Out of sight before: the view is widened to it, not recentered
    assert tuple(round(v) for v in widget.timeline.shown_years) == (1981, 2070)
    # Where the best overlap is
    assert _checked(widget) == [True, False, False]


def test_selecting_a_series_records_nothing(crossdating):
    """
    Opening a sample preselects a series and a user can try a few. None of
    that is a crossdating anybody vouched for, so none of it is written.
    """
    widget = crossdating.widget

    widget.reference_picker.select_series("UNRELATED_SERIES")

    assert widget.reference_picker.series_name == "UNRELATED_SERIES"
    assert _stored(crossdating.metadata_path)["reference_series"] == NO_REFERENCE_SERIES
    assert crossdating.layer.metadata.get("reference_series") in (None, NO_REFERENCE_SERIES)


def test_a_sample_without_widths_only_shows_a_message(crossdating):
    """Without a red curve there is nothing to crossdate (or to apply)."""
    widget, layer = crossdating.widget, crossdating.layer
    features = layer.features.copy()
    features["enabled"] = False  # No ring has a width left
    layer.features = features

    assert widget._content_page.isHidden()
    assert "no ring widths" in widget._message.text()


def test_applying_dates_the_sample_and_records_the_series(crossdating):
    widget, layer = crossdating.widget, crossdating.layer
    widget.overlap_picker.option_buttons[0].click()

    widget._apply_changes_button.native.click()

    assert layer.metadata["rings_outmost_complete_year"] == 2060
    assert list(layer.features["YEAR"]) == list(range(2051, 2061))
    assert layer.metadata["_is_dirty"] is True
    # The series stays where it is, now without an offset, and so does the view
    assert widget.timeline.offset == 0
    assert _sample_years(widget) == (2051, 2060)
    assert tuple(round(v) for v in widget.timeline.shown_years) == (1981, 2070)
    assert _checked(widget) == [True, False, False]
    # Applying exports the plot, which records its reference series
    assert (crossdating.tmp_path / "S1_ReferenceSeries.jpg").exists()
    assert _stored(crossdating.metadata_path)["reference_series"] == "RAL16A"
