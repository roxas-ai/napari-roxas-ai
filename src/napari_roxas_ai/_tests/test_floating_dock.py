import pytest
from qtpy.QtCore import QPoint, Qt
from qtpy.QtTest import QTest
from qtpy.QtWidgets import QDockWidget, QWidget

from napari_roxas_ai._utils._floating_dock import make_popup


@pytest.fixture
def popup(make_napari_viewer):
    """A napari dock made a popup."""
    viewer = make_napari_viewer()
    dock = viewer.window.add_dock_widget(QWidget(), name="Popup", area="right")
    make_popup(dock)
    return viewer, dock


def test_popup_cannot_be_docked(popup):
    """
    No dock button, not movable (dragging it onto napari's window would dock
    it; this needs real mouse input to test), and double-clicking its title
    keeps it floating.
    """
    _viewer, dock = popup
    assert dock.isFloating()
    assert dock.title.float_button.isHidden()
    assert (
        not dock.features() & QDockWidget.DockWidgetFeature.DockWidgetMovable
    )

    QTest.mouseDClick(
        dock.title, Qt.MouseButton.LeftButton, pos=QPoint(100, 5)
    )
    assert dock.isFloating()
