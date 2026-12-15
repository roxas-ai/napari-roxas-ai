"""
What a batch run does to the files of each sample: a blue dot for a file it
changes, a gray circle for one it leaves as it is (the tooltip says why).
"""

from magicgui.widgets import Container

from napari_roxas_ai._workspace import FileChange, SampleFile

from ._lights import FileLights

CHANGES = ("●", "#58a6ff")
UNCHANGED = ("●", "#8b949e")


class FileChangesPreview(Container):
    def __init__(self):
        super().__init__(labels=False)
        self.margins = (0, 0, 0, 0)
        self._lights = FileLights()
        self.native.layout().addWidget(self._lights)
        self._changes: list[tuple[SampleFile, FileChange]] = []

    def show_changes(self, changes: list[tuple[SampleFile, FileChange]]):
        self._changes = changes
        lights = []
        for file, change in changes:
            mark, color = CHANGES if change.changes else UNCHANGED
            tooltip = f"{file.label}: {change.detail}"
            lights.append((mark, color, file.label, tooltip))
        self._lights.show_lights(lights)

    @property
    def shown(self) -> dict[str, bool]:
        """Whether each file is shown as changed, by label."""
        return {file.label: change.changes for file, change in self._changes}
