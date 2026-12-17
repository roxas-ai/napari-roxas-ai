from qtpy.QtCore import QTimer

from napari_roxas_ai._workspace import Kind, Workspace

# Companion layer -> its owner (until released)
_OWNERS: dict = {}
# Owner -> its companions, bottom to top (until released)
_STACKS: dict = {}


def owner_of(layer):
    """The layer ``layer`` belongs to (None: it belongs to no layer)."""
    return _OWNERS.get(layer) if layer is not None else None


class CompanionLayer:
    """
    Adds ``layer`` to the viewer, tied to ``owner`` until ``release``:

    - it is named after its owner ("[<owner>] - <suffix>"), whatever renames;
    - it stays shown (or hidden, see ``visible``) and locked against
      deletion; removed anyway, it is added back;
    - it stays above its owner: the companions of an owner are stacked right
      above it, in the order they were added;
    - it is never selected: selecting it selects the owner;
    - it is removed with its owner (released).

    Adding it does not change the active layer.
    """

    def __init__(
        self,
        viewer,
        layer,
        owner,
        *,
        suffix: str = "overlay",
        visible: bool = True,
    ):
        self._viewer = viewer
        self._layer = layer
        self._owner = owner
        self._suffix = suffix
        self._released = False
        self._naming = False
        self._visible = visible
        layer.visible = visible
        _OWNERS[layer] = owner
        _STACKS.setdefault(owner, []).append(self)
        layer.name = self._name()
        layer.locked = True
        self._insert()

        layer.events.name.connect(self._on_name)
        owner.events.name.connect(self._on_name)
        layer.events.visible.connect(self._on_visible)
        layer.events.locked.connect(self._on_locked)
        viewer.layers.events.removed.connect(self._on_removed)
        viewer.layers.events.inserted.connect(self._on_reordered)
        viewer.layers.events.moved.connect(self._on_reordered)
        viewer.layers.selection.events.changed.connect(self._on_selection)

    @property
    def layer(self):
        return self._layer

    @property
    def visible(self) -> bool:
        return self._visible

    @visible.setter
    def visible(self, visible: bool) -> None:
        """Show or hide the layer: kept so whatever the user toggles."""
        self._visible = visible
        self._layer.visible = visible

    def release(self) -> None:
        """Untie the layer and remove it from the viewer."""
        if self._released:
            return
        self._released = True
        layer, layers = self._layer, self._viewer.layers
        layer.events.name.disconnect(self._on_name)
        self._owner.events.name.disconnect(self._on_name)
        layer.events.visible.disconnect(self._on_visible)
        layer.events.locked.disconnect(self._on_locked)
        layers.events.removed.disconnect(self._on_removed)
        layers.events.inserted.disconnect(self._on_reordered)
        layers.events.moved.disconnect(self._on_reordered)
        layers.selection.events.changed.disconnect(self._on_selection)
        _OWNERS.pop(layer, None)
        stack = _STACKS.get(self._owner, [])
        if self in stack:
            stack.remove(self)
        if not stack:
            _STACKS.pop(self._owner, None)
        if layer in layers:
            layer.locked = False
            if self._owner in layers:
                layers.remove(layer)
            else:
                # Released while its owner is removed: napari is still
                # removing layers (and keeps the locked ones selected).
                # A closure: Qt holds a bound method of an object nothing
                # else keeps only weakly, which would never run.
                def remove_layer():
                    if layer in layers:
                        layers.remove(layer)

                QTimer.singleShot(0, remove_layer)

    # -- Internals --

    def _alive(self) -> bool:
        return not self._released and self._owner in self._viewer.layers

    def _anchor(self):
        """The layer this one stays right above: its owner or the companion
        of its owner added before it."""
        stack = _STACKS.get(self._owner, [])
        rank = stack.index(self) if self in stack else 0
        return self._owner if rank == 0 else stack[rank - 1]._layer

    def _insert(self) -> None:
        """Insert the layer above its anchor, keeping the active layer."""
        layers = self._viewer.layers
        active = layers.selection.active
        anchor = self._anchor()
        index = layers.index(anchor) + 1 if anchor in layers else 0
        Workspace.of(self._viewer).add(Kind.OVERLAY, self._layer, index=index)
        if active is not None and active in layers:
            layers.selection.active = active

    def _name(self) -> str:
        return f"[{self._owner.name}] - {self._suffix}"

    def _on_name(self, _event=None) -> None:
        # Guarded: napari may make the name unique, which renames it again
        if self._naming or self._layer.name == self._name():
            return
        self._naming = True
        try:
            self._layer.name = self._name()
        finally:
            self._naming = False

    def _on_visible(self, _event=None) -> None:
        if self._layer.visible != self._visible:
            self._layer.visible = self._visible

    def _on_locked(self, _event=None) -> None:
        if not self._layer.locked:
            self._layer.locked = True

    def _on_removed(self, event) -> None:
        if event.value is self._layer:
            # Deferred: napari is still removing it
            QTimer.singleShot(0, self._restore)
        elif event.value is self._owner:
            # Removed with its owner (deferred: napari is still removing)
            QTimer.singleShot(0, lambda: self.release())

    def _restore(self) -> None:
        if self._alive() and self._layer not in self._viewer.layers:
            self._insert()

    def _on_reordered(self, _event=None) -> None:
        # Deferred: the layer list is still changing
        QTimer.singleShot(0, self._keep_above_anchor)

    def _keep_above_anchor(self) -> None:
        layers = self._viewer.layers
        anchor = self._anchor()
        if (
            not self._alive()
            or self._layer not in layers
            or anchor not in layers
        ):
            return
        index, anchor_index = layers.index(self._layer), layers.index(anchor)
        if index != anchor_index + 1:
            layers.move(index, anchor_index + 1)

    def _on_selection(self, _event=None) -> None:
        if self._layer in self._viewer.layers.selection:
            # Deferred: the layer list view is still changing the selection
            QTimer.singleShot(0, self._select_owner)

    def _select_owner(self) -> None:
        selection = self._viewer.layers.selection
        if self._released or self._layer not in selection:
            return
        # The owner in its place (added first: the selection never empties)
        if self._alive():
            selection.add(self._owner)
        selection.discard(self._layer)
