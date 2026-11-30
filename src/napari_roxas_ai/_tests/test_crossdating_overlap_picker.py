import pytest

from napari_roxas_ai._crossdating._analysis._overlaps import Overlap
from napari_roxas_ai._crossdating._components._overlap_picker import (
    OverlapPicker,
)

OVERLAPS = [
    Overlap(start_year=2051, end_year=2060, corr=0.9, glk=80.0),
    Overlap(start_year=1801, end_year=1810, corr=0.5, glk=60.0),
]


@pytest.fixture
def picker(qtbot):
    widget = OverlapPicker()
    qtbot.addWidget(widget)
    widget.show()
    return widget


def test_picking_an_option_reports_its_overlap(picker):
    picker.set_overlaps(OVERLAPS)
    picked = []
    picker.overlap_picked.connect(picked.append)

    picker.option_buttons[1].click()

    assert picked == [OVERLAPS[1]]


def test_no_more_than_one_option_is_checked(picker):
    picker.set_overlaps(OVERLAPS)

    picker.set_selected(0)
    assert [b.isChecked() for b in picker.option_buttons] == [
        True,
        False,
        False,
    ]
    picker.set_selected(1)
    assert [b.isChecked() for b in picker.option_buttons] == [
        False,
        True,
        False,
    ]
    picker.set_selected(None)
    assert not any(b.isChecked() for b in picker.option_buttons)

    # New overlaps start without a checked option
    picker.set_selected(0)
    picker.set_overlaps(OVERLAPS)
    assert not any(b.isChecked() for b in picker.option_buttons)
