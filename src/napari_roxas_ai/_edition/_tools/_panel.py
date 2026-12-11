from collections.abc import Callable, Mapping

from magicgui.widgets import Container

from ._controller import UNDO, UNDO_ACTION, LayerTools
from ._page import ToolPage
from ._toolbar import ToolBar
from .custom_tools._outline import SelectionOutline
from .options import OptionsBox

# The usual page names: a raster (Labels) and a vector (Shapes) session
PIXEL, VECTOR = "pixel", "vector"


class EditToolsPanel(Container):
    """
    The tools of an editor's edit sessions: one page per kind of session
    (``pages``, e.g. ``{PIXEL: labels_page(), VECTOR: shapes_page(...)}``),
    each a toolbar with the options of its checked tool under it.

    An edit session (``edit``, ``end_editing``) shows the panel with the
    page of the session, attaches its tools to the edited layer (starting
    their session) and adds what they need: the ``SelectionOutline`` their
    strokes are drawn on, and the editor's undo (``set_undo``) on Ctrl+Z,
    also the Undo button of every page.
    """

    def __init__(self, viewer, pages: Mapping[str, ToolPage], **kwargs):
        kwargs.setdefault("labels", False)
        super().__init__(**kwargs)
        self.margins = (0, 0, 0, 0)
        self._viewer = viewer
        self._editing: str | None = None
        self._edit_layer = None
        self._outline: SelectionOutline | None = None
        # The editor's undo, a button of every page
        self._undo_handler: Callable[[], None] | None = None
        self._undo_enabled = False

        self._page_specs = dict(pages)
        self._tools: dict[str, LayerTools] = {}
        self._options: dict[str, OptionsBox] = {}
        self._pages: dict[str, Container] = {}
        for kind, page in pages.items():
            self._build(kind, page)
        # One page shown at a time (a hidden page takes no space)
        self.extend(list(self._pages.values()))
        if self._pages:
            self._show_page(next(iter(self._pages)))

    # -- Editor API --

    def edit(self, kind: str, layer) -> None:
        """Start an edit session of the page ``kind`` on ``layer``."""
        self.end_editing()
        self._editing, self._edit_layer = kind, layer
        page = self._page_specs[kind]
        if any(tool.uses_outline for tool in page.custom_tools):
            self._outline = SelectionOutline.add(self._viewer, layer)
        self._tools[kind].attach(layer)
        self._options[kind].attach(layer)
        self._options[kind].set_tool(self._tools[kind].toolbar.checked)
        # As the Undo button (nothing while it is disabled)
        tools = self._tools[kind]
        layer.bind_key(
            UNDO_ACTION.shortcut,
            lambda _layer: tools.run_action(UNDO),
            overwrite=True,
        )
        self._show_page(kind)
        self.visible = True

    def end_editing(self) -> None:
        """End the edit session (before its layer is removed)."""
        layer = self._edit_layer
        for kind in self._pages:
            self._tools[kind].detach()
            self._options[kind].detach()
        if layer is not None:
            layer.bind_key(UNDO_ACTION.shortcut, None)
        if self._outline is not None:
            self._outline.remove()
            self._outline = None
        self._editing = self._edit_layer = None
        self.visible = False

    def tools(self, kind: str) -> LayerTools:
        """The tools of the page ``kind``."""
        return self._tools[kind]

    def set_undo(self, handler: Callable[[], None]) -> None:
        """The editor's undo, run by the Undo button of every page."""
        self._undo_handler = handler

    def set_undo_enabled(self, enabled: bool) -> None:
        """Whether there is something to undo (the editor knows)."""
        self._undo_enabled = bool(enabled)
        for tools in self._tools.values():
            tools.update_actions()

    # -- Internals --

    def _on_undo(self, _layer) -> None:
        if self._undo_handler is not None:
            self._undo_handler()

    def _show_page(self, kind: str) -> None:
        for page_kind, page in self._pages.items():
            page.visible = page_kind == kind

    def _build(self, kind: str, page: ToolPage) -> None:
        def action_states(layer):
            states = page.action_states(layer) if page.action_states else {}
            return {**states, UNDO: self._undo_enabled}

        toolbar = ToolBar(self._viewer, page.rows)
        tools = LayerTools(
            self._viewer,
            toolbar,
            custom_tools=page.custom_tools,
            actions={**page.actions, UNDO: self._on_undo},
            action_states=action_states,
        )
        options = OptionsBox(
            [
                *page.options,
                *(
                    option
                    for tool in page.custom_tools
                    for option in tool.options
                ),
            ]
        )
        toolbar.checked_changed.connect(options.set_tool)
        self._pages[kind] = Container(
            widgets=[toolbar, options], labels=False
        )
        self._tools[kind] = tools
        self._options[kind] = options
