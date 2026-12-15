"""
Widget for saving the open sample: one Save button, and a light per file
showing whether it is saved.
"""

from typing import TYPE_CHECKING

from magicgui.widgets import Container
from qtpy.QtWidgets import QGridLayout, QLabel, QWidget

from napari_roxas_ai._job_runner import JobButton
from napari_roxas_ai._workspace import Workspace
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present

from ._actions import start_saving
from ._file_states import FileState, file_states

if TYPE_CHECKING:
    import napari

TITLE = "8 - Save cells & rings editing"
COLUMNS = 2

# The light of each state: its mark, color and meaning
LIGHTS = {
    FileState.SAVED: ("●", "#3fb950", "saved"),
    FileState.UNSAVED: ("●", "#d29922", "unsaved changes: Save writes them"),
    FileState.OUTDATED: (
        "●",
        "#f85149",
        "out of date: the cells or rings changed since they were measured "
        "(measure again)",
    ),
    FileState.MISSING: ("✕", "#8b949e", "no file"),
}

SAVE_BUTTON_STYLE = (
    "QPushButton { background-color: #2f6fa3; color: white;"
    " font-weight: bold; padding: 4px; }"
    " QPushButton:disabled { background-color: rgba(47, 111, 163, 0.35);"
    " color: rgba(255, 255, 255, 0.5); }"
)


class SamplesSavingWidget(Container):
    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__(labels=False)
        self._viewer = viewer
        prevent_duplicate_dock_if_already_present(self, viewer, TITLE)

        self._lights = QWidget()
        self._grid = QGridLayout(self._lights)
        self._grid.setContentsMargins(2, 2, 2, 2)
        self._grid.setHorizontalSpacing(6)
        self._grid.setVerticalSpacing(2)
        self._empty = QLabel("No image is open.")
        self._empty.setStyleSheet("QLabel { color: #8b949e; }")
        self.native.layout().addWidget(self._lights)
        self.native.layout().addWidget(self._empty)

        self._save_button = JobButton(
            text="Save", start=lambda: start_saving(self._viewer)
        )
        self._save_button._button.native.setStyleSheet(SAVE_BUTTON_STYLE)
        self.append(self._save_button)

        self._workspace = Workspace.of(viewer)
        self._workspace.state_changed.connect(self._refresh)
        self._refresh()

    def _refresh(self) -> None:
        files = file_states(self._workspace)
        while self._grid.count():
            self._grid.takeAt(0).widget().deleteLater()
        for index, file in enumerate(files):
            mark, color, meaning = LIGHTS[file.state]
            light = QLabel(mark)
            light.setStyleSheet(f"QLabel {{ color: {color}; }}")
            name = QLabel(file.label)
            tooltip = f"{file.path.name}: {meaning}"
            light.setToolTip(tooltip)
            name.setToolTip(tooltip)
            row, column = divmod(index, COLUMNS)
            self._grid.addWidget(light, row, 2 * column)
            self._grid.addWidget(name, row, 2 * column + 1)
        for column in range(COLUMNS):
            self._grid.setColumnStretch(2 * column + 1, 1)
        self._lights.setVisible(bool(files))
        self._empty.setVisible(not files)
        self._save_button.enabled = any(
            file.state is FileState.UNSAVED for file in files
        )

    @property
    def states(self) -> dict[str, FileState]:
        """The state shown for each file, by label."""
        return {file.label: file.state for file in file_states(self._workspace)}
