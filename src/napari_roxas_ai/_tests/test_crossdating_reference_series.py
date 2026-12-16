import json
from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest

from napari_roxas_ai import __version__
from napari_roxas_ai._workspace.file_names import CROSSDATING, Suffix
from napari_roxas_ai._jobs import run_to_end
from napari_roxas_ai._crossdating._cross_dating_plotter import CrossDatingPlotterWidget
from napari_roxas_ai._preparation._operations import save_metadata
from napari_roxas_ai._tests._sample_state import as_saved, show, unsaved
from napari_roxas_ai._workspace import (
    METADATA,
    NO_REFERENCE_SERIES,
    RINGS,
    SCAN,
    Key,
    Rings,
    Sample,
    SamplePaths,
    Workspace,
)


def _stored(path):
    return json.loads(path.read_text(encoding="utf-8"))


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
        "files_version": __version__,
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
    viewer = make_napari_viewer()
    Workspace.of(viewer).show(run_to_end(Sample.read(SamplePaths(str(tmp_path / "S1")))))
    show(viewer, RINGS, Rings([], (10, 10)))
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
    years = np.arange(1900, 2100)
    rng = np.random.RandomState(7)
    reference = rng.rand(len(years)) * 100 + 50
    other = rng.rand(len(years)) * 100 + 50
    widths = reference[2051 - 1900:2061 - 1900].copy()
    pd.DataFrame(
        {"RAL16A": reference, "UNRELATED_SERIES": other}, index=pd.Index(years, name="YEAR")
    ).to_csv(tmp_path / f"ref{CROSSDATING}", sep="\t")

    metadata_path = tmp_path / f"S1{Suffix.METADATA.value}"
    metadata_path.write_text(json.dumps({
        "sample_name": "S1",
        "reference_series": NO_REFERENCE_SERIES,
        "rings_outmost_complete_year": 2000,
        "spatial_resolution": 1.0,
    }), encoding="utf-8")
    paths = SamplePaths(str(tmp_path / "S1"))
    # Horizontal boundaries: the width of a ring is the distance to the
    # boundary before it; the first ring (before 1991) is incomplete
    image_width = 10
    rows = 20 + np.concatenate([[0], np.cumsum(widths)])
    rings = Rings.of(
        pd.DataFrame(
            {"RBXY": [[[row, 0.0], [row, image_width - 1.0]] for row in rows]}
        ),
        (int(np.ceil(rows[-1])) + 1, image_width),
    )

    viewer = make_napari_viewer()
    sample = run_to_end(Sample.read(paths))
    Workspace.of(viewer).show(sample)
    layer = show(viewer, RINGS, rings)
    as_saved(sample)
    widget = CrossDatingPlotterWidget(viewer)
    qtbot.addWidget(widget.native)
    widget.native.resize(1200, 800)
    widget.native.show()
    qtbot.waitExposed(widget.native)
    return SimpleNamespace(
        widget=widget,
        layer=layer,
        sample=sample,
        metadata_path=metadata_path,
        tmp_path=tmp_path,
    )


def _sample_years(widget):
    years = widget.timeline.sample_years
    return int(years.min()), int(years.max())


def _checked(widget):
    return [button.isChecked() for button in widget.overlap_picker.option_buttons]


def test_opening_shows_the_sample_against_its_crossdating_file(crossdating):
    widget = crossdating.widget

    assert widget.reference_picker.file_combo.currentText() == f"ref{CROSSDATING}"
    # No series matches "S1", so the one with the closest name
    assert widget.reference_picker.series_name == "RAL16A"
    assert _sample_years(widget) == (1991, 2000)
    assert widget.timeline.offset == 0

    # The best overlaps are found right away, but nothing is moved
    best = widget.overlap_picker.overlaps[0]
    assert (best.start_year, best.end_year) == (2051, 2060)
    assert _checked(widget) == [False, False, False]


def test_the_rings_are_crossdated_with_their_layer_removed(crossdating):
    """The layer only shows the rings: the sample still has them."""
    viewer = crossdating.widget._viewer
    image_shape = crossdating.sample.content(RINGS).image_shape
    show(viewer, SCAN, np.zeros(image_shape, dtype=np.uint8))
    as_saved(crossdating.sample)  # removing a layer asks nothing

    viewer.layers.remove(crossdating.layer)

    assert crossdating.widget._message_page.isHidden()
    assert _sample_years(crossdating.widget) == (1991, 2000)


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
    assert crossdating.sample.metadata[Key.REFERENCE_SERIES] == NO_REFERENCE_SERIES
    assert _stored(crossdating.metadata_path)["reference_series"] == NO_REFERENCE_SERIES


def test_a_sample_without_widths_only_shows_a_message(crossdating):
    """Without a red curve there is nothing to crossdate (or to apply)."""
    widget, sample = crossdating.widget, crossdating.sample
    # One boundary: only the first ring, incomplete, without a width
    shape = sample.content(RINGS).image_shape
    sample.set_content(
        RINGS,
        Rings.of(pd.DataFrame({"RBXY": [[[20.0, 0.0], [20.0, 9.0]]]}), shape),
    )

    assert widget._content_page.isHidden()
    assert "no ring widths" in widget._message.text()


def test_applying_dates_the_sample_and_records_the_series(crossdating):
    widget, layer, sample = crossdating.widget, crossdating.layer, crossdating.sample
    widget.overlap_picker.option_buttons[0].click()

    widget._apply_changes_button.native.click()

    assert sample.metadata[Key.RINGS_OUTMOST_COMPLETE_YEAR] == 2060
    assert sample.metadata[Key.REFERENCE_SERIES] == "RAL16A"
    # (with the incomplete first ring)
    assert list(layer.features["YEAR"]) == list(range(2050, 2061))
    # Unsaved: the dating (the ring boundaries are the same)
    assert unsaved(sample) == {METADATA}
    # The series stays where it is, now without an offset, and so does the view
    assert widget.timeline.offset == 0
    assert _sample_years(widget) == (2051, 2060)
    assert tuple(round(v) for v in widget.timeline.shown_years) == (1981, 2070)
    assert _checked(widget) == [True, False, False]
    # Nothing is written: Save does
    assert not (crossdating.tmp_path / f"S1{Suffix.REFERENCE_PLOT.value}").exists()
    assert _stored(crossdating.metadata_path) == {
        "sample_name": "S1",
        "reference_series": NO_REFERENCE_SERIES,
        "rings_outmost_complete_year": 2000,
        "spatial_resolution": 1.0,
    }


def test_a_year_set_on_the_sample_drops_the_unapplied_offset(crossdating):
    """E.g. the rings editor's year: the offset shown was relative to the
    old year."""
    widget, sample = crossdating.widget, crossdating.sample
    widget.overlap_picker.option_buttons[0].click()
    assert widget.timeline.offset == 60

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})

    assert widget.timeline.offset == 0
    assert widget.overlap_picker.year == 2010
