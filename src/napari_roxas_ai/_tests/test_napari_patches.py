import numpy as np
import pytest
from napari.utils.colormaps import DirectLabelColormap

import napari_roxas_ai  # noqa: F401 - applies the napari patches


def _red_colormap(values):
    return DirectLabelColormap(
        color_dict={None: [0, 0, 0, 0], **{v: [1, 0, 0, 1] for v in values}}
    )


def _drawn_red_pixels(viewer) -> int:
    viewer.reset_view()
    shot = viewer.screenshot(canvas_only=True, flash=False)
    return int(((shot[..., 0] > 100) & (shot[..., 1] < 50)).sum())


def test_labels_recolored_while_hidden_are_drawn_once_shown(
    make_napari_viewer,
):
    """As the rings when the workspace redraws them while the rings editor
    hides them: years as labels, a new year with a new colormap."""
    viewer = make_napari_viewer(show=True)
    data = np.full((100, 50), 2000, dtype=np.int32)
    layer = viewer.add_labels(data, colormap=_red_colormap([2000]))
    if _drawn_red_pixels(viewer) == 0:
        pytest.skip("the canvas is not rendered here (headless)")

    layer.visible = False
    # The view moves while the layer is hidden (as when edit layers come
    # and go)
    viewer.dims.point = tuple(p + 1 for p in viewer.dims.point)
    new_data = data.copy()
    new_data[50:] = 1999  # a new year
    layer.data = new_data
    layer.colormap = _red_colormap([1999, 2000])
    layer.visible = True

    assert _drawn_red_pixels(viewer) > 0
