"""
What a batch run does to the files of each sample: a blue dot for a file it
changes or may change, a gray circle for one it leaves as it is (the tooltip says why).
"""

from magicgui.widgets import CheckBox, Container

from napari_roxas_ai._workspace import FileChange, SampleFile

from ._lights import FileLights

CHANGES = ("●", "#58a6ff")
UNCHANGED = ("●", "#8b949e")


def sync_checkbox() -> CheckBox:
    """The always checked "Sync from metadata" box of a batch run: shown so
    it is known that each sample is saved as Save saves it."""
    checkbox = CheckBox(value=True, label="Sync from metadata", enabled=False)
    checkbox.tooltip = (
        "Always on: when a sample is saved, it is forced to be synced."
        "If the metadata information (year, reference series name) changed, output files will update."
    )
    return checkbox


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
