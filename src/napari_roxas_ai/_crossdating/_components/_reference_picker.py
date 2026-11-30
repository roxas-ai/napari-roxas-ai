from pathlib import Path
from typing import Optional

from qtpy.QtCore import Signal
from qtpy.QtWidgets import QComboBox, QFormLayout, QGroupBox, QWidget

from .._reference._loader import ReferenceFile
from ._style import CONTROL_ROW_HEIGHT


class ReferencePicker(QGroupBox):
    """Picks a crossdating file and one of its reference series."""

    file_changed = Signal(object)
    series_changed = Signal(str)

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__("Reference", parent)
        self._file: Optional[ReferenceFile] = None
        self._sample_name = ""
        self._stored_series: Optional[str] = None

        self.file_combo = QComboBox()
        self.series_combo = QComboBox()
        # A form, so that both dropdowns start at the same place
        form = QFormLayout(self)
        for label, combo in (
            ("File", self.file_combo),
            ("Series", self.series_combo),
        ):
            # Shortened to the column's width instead of widening it
            combo.setSizeAdjustPolicy(
                QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
            )
            combo.setMinimumContentsLength(8)
            combo.setFixedHeight(CONTROL_ROW_HEIGHT)
            form.addRow(label, combo)

        self.file_combo.currentIndexChanged.connect(self._on_file_chosen)
        self.series_combo.currentIndexChanged.connect(self._on_series_chosen)

    @property
    def reference_file(self) -> Optional[ReferenceFile]:
        return self._file

    @property
    def series_name(self) -> Optional[str]:
        return self.series_combo.currentText() or None

    def set_files(
        self,
        files: list[Path],
        sample_name: str,
        stored_series: Optional[str] = None,
    ) -> None:
        """
        Offer a sample's crossdating files and read the first. Its series
        matching `sample_name` come first; `stored_series` is preselected.
        """
        self._sample_name = sample_name
        self._stored_series = stored_series
        self.file_combo.blockSignals(True)
        self.file_combo.clear()
        for path in files:
            # The file name; the whole path is the tooltip
            self.file_combo.addItem(Path(path).name, Path(path))
        self.file_combo.blockSignals(False)
        if files:
            self._on_file_chosen(0)
        else:
            self._file = None
            self._set_series([])

    def select_series(self, name: str) -> None:
        """Pick another series of the current file."""
        self.series_combo.setCurrentText(name)

    def _on_file_chosen(self, index: int) -> None:
        path = self.file_combo.itemData(index)
        if path is None:
            return
        self.file_combo.setToolTip(str(path))
        self._file = ReferenceFile(path)
        self._set_series(
            self._file.series_names_for(self._sample_name),
            self._file.default_series(self._sample_name, self._stored_series),
        )
        self.file_changed.emit(self._file)

    def _set_series(
        self, names: list[str], selected: Optional[str] = None
    ) -> None:
        self.series_combo.blockSignals(True)
        self.series_combo.clear()
        self.series_combo.addItems(names)
        if selected is not None:
            self.series_combo.setCurrentText(selected)
        self.series_combo.blockSignals(False)

    def _on_series_chosen(self, _index: int) -> None:
        if self.series_name is not None:
            self.series_changed.emit(self.series_name)
