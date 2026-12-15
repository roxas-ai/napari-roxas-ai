"""
This module provides sample data to experiment with the plugin
"""

import napari
from PIL import Image

from napari_roxas_ai._assets_files import SAMPLE_DATA, wait_for_assets
from napari_roxas_ai._saving import confirm_closing
from napari_roxas_ai._workspace import SamplePaths, Workspace

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


def load_sample_data():
    """
    Open the conifer sample in the current viewer, like the loading widget
    opens an image.

    The sample data is downloaded first if missing; nothing is opened if the
    download is cancelled or fails. The open image is closed first, asking
    to save it if it has unsaved changes (nothing is opened if cancelled).
    The layers are added by the workspace, so napari's sample data hook gets
    none.
    """
    if not wait_for_assets([SAMPLE_DATA]):
        return []
    viewer = napari.current_viewer()
    if viewer is None:
        return []
    workspace = Workspace.of(viewer)
    if workspace.sample is not None:
        if not confirm_closing(viewer):
            return []
        workspace.close()
    stem = SAMPLE_DATA.directory / "conifer_sample" / "conifer_sample"
    workspace.open(SamplePaths(stem.as_posix()))
    return []
