"""
Widget for saving the open sample.
"""

from typing import TYPE_CHECKING

from magicgui.widgets import Container

from napari_roxas_ai._job_runner import JobButton

from ._actions import start_saving

if TYPE_CHECKING:
    import napari


class SamplesSavingWidget(Container):
    def __init__(self, viewer: "napari.viewer.Viewer"):
        super().__init__()
        self._viewer = viewer
        self._save_button = JobButton(
            text="Save", start=lambda: start_saving(self._viewer)
        )
        self.append(self._save_button)
