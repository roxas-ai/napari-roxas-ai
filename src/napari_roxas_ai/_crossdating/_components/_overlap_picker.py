from typing import Optional

import numpy as np
from qtpy.QtCore import Signal
from qtpy.QtWidgets import (
    QButtonGroup,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QPushButton,
    QLabel,
    QRadioButton,
    QSizePolicy,
    QSpinBox,
    QWidget,
)

from .._analysis._overlaps import Overlap
from .._year_limits import MAX_LAST_RING_YEAR, MIN_LAST_RING_YEAR
from ._style import SELECTION_COLOR


class OverlapPicker(QGroupBox):
    """
    Three overlap options to pick one from, found with the reference or the
    mean of all series. The options stay in place while empty.

    Beside them, the year of the sample's last ring: it shows where the
    sample is, and a year entered there moves it (year_entered).
    """

    overlap_picked = Signal(object)
    # Whether the overlaps are to be found with the mean of all series
    compare_with_changed = Signal(bool)
    # A last ring year entered by the user
    year_entered = Signal(int)

    def __init__(
        self, count: int = 3, parent: Optional[QWidget] = None
    ) -> None:
        super().__init__("Best Statistical Matches", parent)
        self._overlaps: list[Overlap] = []

        tooltip = (
            "Find the best overlaps with the selected reference series "
            "or with the mean of all series in the file"
        )
        self.reference_radio = QRadioButton("Reference series")
        self.mean_radio = QRadioButton("Mean of all series")
        self.reference_radio.setChecked(True)
        self._radio_group = QButtonGroup(self)
        radios = QWidget()
        radio_row = QHBoxLayout(radios)
        radio_row.setContentsMargins(0, 0, 0, 0)
        for radio in (self.reference_radio, self.mean_radio):
            radio.setToolTip(tooltip)
            self._radio_group.addButton(radio)
            radio_row.addWidget(radio)
        radio_row.addStretch(1)

        # Applied on Enter, on leaving the field and on each step of its
        # arrows, not on every digit typed
        self.year_spinbox = QSpinBox()
        self.year_spinbox.setRange(MIN_LAST_RING_YEAR, MAX_LAST_RING_YEAR)
        self.year_spinbox.setKeyboardTracking(False)
        self.year_spinbox.setMinimumWidth(80)
        self.year_spinbox.setToolTip(
            "Year of the sample's last ring: enter one to move the sample there"
        )
        self.year_spinbox.valueChanged.connect(self.year_entered.emit)
        year_label = QLabel("Last Complete Ring Year")
        year_label.setBuddy(self.year_spinbox)
        radio_row.addWidget(year_label)
        radio_row.addWidget(self.year_spinbox)
        self.set_year(None)

        self._radio_group.buttonToggled.connect(
            lambda _button, checked: checked
            and self.compare_with_changed.emit(self.use_mean)
        )

        self._option_group = QButtonGroup(self)
        self.option_buttons: list[QPushButton] = []
        options = QWidget()
        option_row = QHBoxLayout(options)
        option_row.setContentsMargins(0, 0, 0, 0)
        for index in range(count):
            button = QPushButton()
            button.setCheckable(True)
            button.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Preferred)
            # The same border width in both states, only its colour changes:
            # otherwise the button's height depends on whether it was
            # checked when its size was measured
            button.setStyleSheet(
                "QPushButton { text-align: left;"
                " border: 2px solid transparent; }"
                f"QPushButton:checked {{ border-color: {SELECTION_COLOR};"
                " background-color: #1f4f78; color: white; }"
            )
            button.clicked.connect(
                lambda _checked, index=index: self._on_option_clicked(index)
            )
            self._option_group.addButton(button, index)
            self.option_buttons.append(button)
            option_row.addWidget(button, 1)

        # A form like the reference picker's, so that their rows line up
        form = QFormLayout(self)
        form.addRow("Compare with", radios)
        form.addRow(options)

        self.set_overlaps([])

    @property
    def use_mean(self) -> bool:
        """Whether the overlaps are found with the mean of all series."""
        return self.mean_radio.isChecked()

    @property
    def overlaps(self) -> list[Overlap]:
        return list(self._overlaps)

    def set_overlaps(self, overlaps: list[Overlap]) -> None:
        """Show these overlaps as the options, none checked."""
        self._overlaps = list(overlaps[: len(self.option_buttons)])
        for index, button in enumerate(self.option_buttons):
            if index < len(self._overlaps):
                overlap = self._overlaps[index]
                glk = (
                    f"  ·  glk={overlap.glk:.0f}"
                    if not np.isnan(overlap.glk)
                    else ""
                )
                button.setText(
                    f"#{index + 1}   {overlap.start_year}–{overlap.end_year}"
                    f"   r={overlap.corr:.3f}{glk}"
                )
                button.setEnabled(True)
            else:
                # Greyed out but in its place
                button.setText(f"#{index + 1}   no position found")
                button.setEnabled(False)
        self.set_selected(None)

    def set_year(self, year: Optional[int]) -> None:
        """Show the sample's last ring year, or disable the field without one."""
        self.year_spinbox.blockSignals(True)
        if year is None:
            self.year_spinbox.setEnabled(False)
            self.year_spinbox.clear()
        else:
            self.year_spinbox.setEnabled(True)
            self.year_spinbox.setValue(int(year))
        self.year_spinbox.blockSignals(False)

    @property
    def year(self) -> Optional[int]:
        """The last ring year shown, if any."""
        if not self.year_spinbox.isEnabled():
            return None
        return self.year_spinbox.value()

    def set_selected(self, index: Optional[int]) -> None:
        """Check the option at `index`, or none."""
        # An exclusive group can't uncheck its last checked button
        self._option_group.setExclusive(False)
        for position, button in enumerate(self.option_buttons):
            button.setChecked(position == index)
        self._option_group.setExclusive(True)

    def _on_option_clicked(self, index: int) -> None:
        if index < len(self._overlaps):
            self.overlap_picked.emit(self._overlaps[index])
