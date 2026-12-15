"""
A grid of file lights: a colored mark and the file's name, with a tooltip,
as the saving widget and the batch widgets' previews show them.
"""

from qtpy.QtWidgets import QGridLayout, QLabel, QWidget

# Three short rows for the nine files of a sample
COLUMNS = 3


class FileLights(QWidget):
    def __init__(self):
        super().__init__()
        self._grid = QGridLayout(self)
        self._grid.setContentsMargins(0, 0, 0, 0)
        self._grid.setHorizontalSpacing(4)
        self._grid.setVerticalSpacing(0)

    def show_lights(self, lights: list[tuple[str, str, str, str]]) -> None:
        """Show a light per file: its mark, color, name and tooltip."""
        while self._grid.count():
            self._grid.takeAt(0).widget().deleteLater()
        for index, (mark, color, label, tooltip) in enumerate(lights):
            light = QLabel(mark)
            light.setStyleSheet(f"QLabel {{ color: {color}; }}")
            name = QLabel(label)
            light.setToolTip(tooltip)
            name.setToolTip(tooltip)
            row, column = divmod(index, COLUMNS)
            self._grid.addWidget(light, row, 2 * column)
            self._grid.addWidget(name, row, 2 * column + 1)
        for column in range(COLUMNS):
            self._grid.setColumnStretch(2 * column + 1, 1)
