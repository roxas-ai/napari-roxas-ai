"""
Widget for saving the open sample: one Save button, and a light per file
showing whether it is saved.
"""

from typing import TYPE_CHECKING

from magicgui.widgets import Container
from qtpy.QtWidgets import QGridLayout, QLabel, QWidget

from napari_roxas_ai._job_runner import JobButton
from napari_roxas_ai._workspace import (
    FileState,
    FileStatus,
    SampleFile,
    Workspace,
    file_states,
)
from napari_roxas_ai.shortcuts import prevent_duplicate_dock_if_already_present

from ._actions import start_saving

if TYPE_CHECKING:
    import napari

TITLE = "8 - Save cells & rings editing"
COLUMNS = 2

# The light of each state: its mark, color and meaning
LIGHTS = {
    FileState.SAVED: ("●", "#3fb950", "saved"),
    FileState.UNSAVED: ("●", "#e3b341", "unsaved changes: Save writes them"),
    # Yellow too: either way, Save brings it up to date
    FileState.REDRAWN: ("●", "#e3b341", "out of date: Save redraws it"),
    FileState.OUTDATED: ("●", "#f85149", "out of date"),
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

    def _files(self) -> list[tuple[SampleFile, FileStatus]]:
        if self._workspace.sample is None:
            return []
        return file_states(self._workspace.snapshot())

    def _refresh(self) -> None:
        files = self._files()
        paths = None if not files else self._workspace.sample.paths
        while self._grid.count():
            self._grid.takeAt(0).widget().deleteLater()
        for index, (file, status) in enumerate(files):
            mark, color, meaning = LIGHTS[status.state]
            light = QLabel(mark)
            light.setStyleSheet(f"QLabel {{ color: {color}; }}")
            name = QLabel(file.label)
            path = file.path(paths)
            tooltip = f"{path.name if path else file.label}: {meaning}"
            if status.detail:
                tooltip += f" ({status.detail})"
            light.setToolTip(tooltip)
            name.setToolTip(tooltip)
            row, column = divmod(index, COLUMNS)
            self._grid.addWidget(light, row, 2 * column)
            self._grid.addWidget(name, row, 2 * column + 1)
        for column in range(COLUMNS):
            self._grid.setColumnStretch(2 * column + 1, 1)
        self._lights.setVisible(bool(files))
        self._empty.setVisible(not files)
        self._save_button.enabled = bool(files) and any(
            file.needs_saving(self._workspace.snapshot(), status)
            for file, status in files
        )

    @property
    def states(self) -> dict[str, FileState]:
        """The state shown for each file, by label."""
        return {file.label: status.state for file, status in self._files()}

    @property
    def details(self) -> dict[str, str]:
        """Why each file has its state, by label."""
        return {file.label: status.detail for file, status in self._files()}
