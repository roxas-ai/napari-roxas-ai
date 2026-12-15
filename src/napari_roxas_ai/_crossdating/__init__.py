"""
Visual crossdating. The widget is imported when it is first asked for: the
analysis and reference modules are used by the sample's files
(``_workspace.files``), which the widget itself uses.
"""

__all__ = ("CrossDatingPlotterWidget",)


def __getattr__(name):
    if name == "CrossDatingPlotterWidget":
        from ._cross_dating_plotter import CrossDatingPlotterWidget

        return CrossDatingPlotterWidget
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
