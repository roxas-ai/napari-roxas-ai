"""
LayerTools: binds a ToolBar to one napari layer, in sync both ways with the
layer's mode (napari's tools are only selected, ``layer.mode = name``).
CustomTool: the base of our own tools. UNDO_ACTION: the editor's undo button.
"""

from collections.abc import Callable, Sequence
from contextlib import contextmanager
from pathlib import Path

from qtpy.QtCore import QTimer

from ._companion import owner_of
from ._toolbar import ToolBar, ToolSpec

UNDO = "undo"

# Undo of the edit session: the editor's own undo (``EditToolsPanel.set_undo``)
UNDO_ACTION = ToolSpec(
    UNDO,
    str(Path(__file__).parent / "icons" / "undo.svg"),
    "Undo last change",
    checkable=False,
    shortcut="Control-Z",  # bound by the panel for an edit session
)


class CustomTool:
    """
    A tool of ours, shown next to napari's tools.

    ``activate`` is called when it is picked, with the attached layer; it
    usually sets a napari mode (through ``tools.set_mode`` so the toolbar keeps
    it checked) and adds mouse callbacks. ``deactivate`` undoes it, when
    another tool is picked, the mode is changed elsewhere (e.g. napari's
    layer controls) or the layer is detached.

    ``start`` and ``stop`` are called when an edit session starts and ends
    on a layer (attached, detached), e.g. to add the layers the tool needs
    for the session (adding a layer is slow, picking a tool must not be).
    """

    spec: ToolSpec
    # Its options, shown under the toolbar while it is checked
    options: Sequence = ()
    # Draws on the edited layer's SelectionOutline (added by the panel)
    uses_outline: bool = False

    def start(self, tools: "LayerTools", layer) -> None:
        """An edit session starts on ``layer``."""

    def stop(self, tools: "LayerTools", layer) -> None:
        """The edit session on ``layer`` ends."""

    def activate(self, tools: "LayerTools", layer) -> None:
        raise NotImplementedError

    def deactivate(self, tools: "LayerTools", layer) -> None:
        raise NotImplementedError


class LayerTools:
    """
    The tools of ``toolbar`` acting on the attached layer.

    Enforcing a 2-way sync with naparis editing tools. While attached, only
    the toolbar's tools can be used: a napari mode it doesn't offer (e.g.
    picked with a napari shortcut) is switched back right away.
    """

    def __init__(
        self,
        viewer,
        toolbar: ToolBar,
        *,
        custom_tools: Sequence[CustomTool] = (),
        actions: dict[str, Callable] | None = None,
        action_states: Callable[[object], dict[str, bool]] | None = None,
    ):
        self._viewer = viewer
        self._toolbar = toolbar
        self._custom = {tool.spec.name: tool for tool in custom_tools}
        self._actions = actions or {}
        self._action_states = action_states
        self._layer = None
        self._active_custom: CustomTool | None = None
        # Mode changes made here (not by the user)
        self._setting_mode = False
        # The napari tool in use, switched back to from a mode not offered
        self._mode = "pan_zoom"

        toolbar.tool_changed.connect(
            self.select_tool
        )  # button selection -> napari sync
        toolbar.action_triggered.connect(self.run_action)

    # -- Attaching --

    @property
    def layer(self):
        return self._layer

    @property
    def toolbar(self) -> ToolBar:
        return self._toolbar

    @property
    def active_custom_tool(self) -> CustomTool | None:
        return self._active_custom

    def attach(self, layer) -> None:
        self.detach()
        self._layer = layer
        for tool in self._custom.values():
            tool.start(self, layer)
        mode = str(layer.mode)
        self._mode = mode if self._offers(mode) else "pan_zoom"
        layer.events.mode.connect(
            self._on_layer_mode
        )  # napari -> button selection sync
        if hasattr(layer.events, "highlight"):
            layer.events.highlight.connect(self.update_actions)
        # As napari's layer controls: a hidden layer's buttons are disabled
        layer.events.visible.connect(self._update_enabled)
        self._viewer.layers.selection.events.active.connect(
            self._on_active_layer
        )
        self._viewer.layers.events.removed.connect(self._on_layer_removed)
        # On the layer: over napari's shortcuts of the same keys
        for name, key in self._shortcuts().items():
            layer.bind_key(
                key,
                lambda _layer, name=name: self.select_tool(name),
                overwrite=True,
            )
        self._sync_checked()
        self._update_enabled()

    def detach(self) -> None:
        layer, self._layer = self._layer, None
        if layer is None:
            return
        self._deactivate_custom(layer)
        for tool in self._custom.values():
            tool.stop(self, layer)
        for key in self._shortcuts().values():
            layer.bind_key(key, None)
        layer.events.mode.disconnect(self._on_layer_mode)
        if hasattr(layer.events, "highlight"):
            layer.events.highlight.disconnect(self.update_actions)
        layer.events.visible.disconnect(self._update_enabled)
        self._viewer.layers.selection.events.active.disconnect(
            self._on_active_layer
        )
        self._viewer.layers.events.removed.disconnect(self._on_layer_removed)
        self._toolbar.set_checked(None)

    def _shortcuts(self) -> dict[str, str]:
        """The keys of the custom tools, per tool name."""
        return {
            name: tool.spec.shortcut
            for name, tool in self._custom.items()
            if tool.spec.shortcut
        }

    # -- Tools --

    def select_tool(self, name: str | None) -> None:
        """Use the tool ``name`` (None: back to pan/zoom)."""
        layer = self._layer
        if layer is None:
            self._toolbar.set_checked(None)
            return
        if self._viewer.layers.selection.active is not layer:
            self._viewer.layers.selection.active = layer

        tool = self._custom.get(name)
        if tool is not self._active_custom:
            self._deactivate_custom(layer)
        if tool is not None:
            if self._active_custom is None:
                self._active_custom = tool
                tool.activate(self, layer)
        else:
            self._mode = name or "pan_zoom"
            self.set_mode(layer, self._mode)
        self._sync_checked()

    def set_mode(self, layer, mode: str) -> None:
        """Set a napari mode without it counting as a change of tool."""
        with self._own_mode_change():
            layer.mode = mode

    @contextmanager
    def _own_mode_change(self):
        self._setting_mode = True
        try:
            yield
        finally:
            self._setting_mode = False

    def _deactivate_custom(self, layer) -> None:
        tool, self._active_custom = self._active_custom, None
        if tool is not None:
            tool.deactivate(self, layer)

    def _sync_checked(self) -> None:
        layer = self._layer
        if layer is None or self._viewer.layers.selection.active is not layer:
            self._toolbar.set_checked(None)
        elif self._active_custom is not None:
            self._toolbar.set_checked(self._active_custom.spec.name)
        else:
            self._toolbar.set_checked(str(layer.mode))

    def _offers(self, mode: str) -> bool:
        # pan_zoom: napari's own fallback (e.g. on hiding the layer)
        napari_tools = self._toolbar.tools - self._custom.keys()
        return mode == "pan_zoom" or mode in napari_tools

    def _on_layer_mode(self, _event=None) -> None:
        layer = self._layer
        if self._setting_mode or layer is None:
            return
        mode = str(layer.mode)
        if not self._offers(mode):
            self._switch_back(layer)
            return
        # A tool chosen elsewhere (e.g. napari's layer controls)
        self._mode = mode
        self._deactivate_custom(layer)
        self._sync_checked()

    def _switch_back(self, layer) -> None:
        """Back to the tool in use, from a mode the toolbar doesn't offer."""
        # Kept: napari's Shapes clear it after a switch to a drawing mode
        selected = set(getattr(layer, "selected_data", ()))
        tool = self._active_custom
        if tool is not None:
            # Activated again, it sets its own mode
            tool.deactivate(self, layer)
            tool.activate(self, layer)
        else:
            self.set_mode(layer, self._mode)
        if selected:
            QTimer.singleShot(0, lambda: self._reselect(layer, selected))

    def _reselect(self, layer, selected: set[int]) -> None:
        if layer is self._layer and not layer.selected_data:
            layer.selected_data = {i for i in selected if i < len(layer.data)}

    def _on_active_layer(self, _event=None) -> None:
        # Checked once the active layer settled: layers added by tools (e.g.
        # an outline) briefly become active
        QTimer.singleShot(0, self._check_active_layer)

    def _check_active_layer(self) -> None:
        layer = self._layer
        if layer is None:
            return
        active = self._viewer.layers.selection.active
        # A layer of the edited layer (selecting it selects the edited layer)
        if active is not layer and owner_of(active) is not layer:
            self._deactivate_custom(layer)
        self._sync_checked()

    def _update_enabled(self, _event=None) -> None:
        """Tools but pan/zoom are enabled while the layer is shown."""
        visible = self._layer is not None and self._layer.visible
        for name in self._toolbar.tools:
            if name != "pan_zoom":
                self._toolbar.set_enabled(name, visible)
        self.update_actions()

    def _on_layer_removed(self, event) -> None:
        if event.value is self._layer:
            self.detach()

    # -- Actions --

    def run_action(self, name: str) -> None:
        """Run the action ``name`` on the attached layer (e.g. its button
        or a key), unless its button is disabled."""
        handler = self._actions.get(name)
        if not self._toolbar.is_enabled(name):
            return
        if self._layer is not None and handler is not None:
            handler(self._layer)
        self.update_actions()

    def update_actions(self, _event=None) -> None:
        if self._action_states is None:
            return
        layer = self._layer
        states = self._action_states(layer) if layer is not None else {}
        visible = layer is not None and layer.visible
        for name in self._actions:
            enabled = bool(states.get(name, False))
            self._toolbar.set_enabled(name, enabled and visible)
