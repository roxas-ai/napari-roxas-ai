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


def test_the_last_ring_year_is_shown_without_being_reported(picker):
    entered = []
    picker.year_entered.connect(entered.append)

    assert picker.year is None
    assert not picker.year_spinbox.isEnabled()

    picker.set_year(2000)
    assert picker.year == 2000
    assert picker.year_spinbox.isEnabled()
    # Only years entered by the user are reported
    assert entered == []

    picker.set_year(None)
    assert picker.year is None


def test_an_entered_year_is_reported_on_enter_not_per_digit(picker, qtbot):
    from qtpy.QtCore import Qt

    picker.set_year(2000)
    entered = []
    picker.year_entered.connect(entered.append)

    editor = picker.year_spinbox.lineEdit()
    editor.selectAll()
    qtbot.keyClicks(editor, "2060")
    assert entered == []
    qtbot.keyClick(editor, Qt.Key.Key_Return)
    assert entered == [2060]

    # A step of its arrows is reported right away
    picker.year_spinbox.stepUp()
    assert entered == [2060, 2061]
