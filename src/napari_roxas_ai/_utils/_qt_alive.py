"""
Whether a widget's Qt object still exists.

Closing a dock widget deletes its Qt objects, but the Python widget may live
on until it is garbage collected, and the plugin's signals (the workspace's,
a sample's) still call it. Calling into its deleted Qt objects raises a
``RuntimeError``, so their handlers check this first.
"""


def qt_alive(widget) -> bool:
    """Whether the Qt object of ``widget`` (a magicgui widget or a QWidget)
    still exists."""
    native = getattr(widget, "native", widget)
    try:
        native.objectName()
    except RuntimeError:
        return False
    return True
