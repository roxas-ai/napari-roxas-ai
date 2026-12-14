"""
Ask for confirmation before layers with unsaved cells/rings changes are removed.

napari offers no cancellable hook before layers are removed, but every removal
from the UI (delete button, Delete key, shortcut) goes through
``viewer.layers.remove_selected()``, so that method is guarded per viewer.
"""
from typing import TYPE_CHECKING

from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._saving._operations import LayerSnapshot, save_layers
from napari_roxas_ai._workspace.keys import Kind, kind_in

if TYPE_CHECKING:
    import napari

# The editors' working layers: their edits are lost unless applied
EDIT_SESSION_KINDS = (Kind.CELLS_EDIT, Kind.RINGS_EDIT)


def install_unsaved_changes_guard(viewer: "napari.viewer.Viewer") -> None:
    """Guard the layer removal of the viewer (idempotent)."""
    layers = viewer.layers
    if getattr(layers.remove_selected, "_unsaved_changes_guard", False):
        return

    remove_selected = layers.remove_selected

    def guarded_remove_selected():
        if _confirm_removal(viewer, list(layers.selection)):
            remove_selected()

    guarded_remove_selected._unsaved_changes_guard = True
    layers.remove_selected = guarded_remove_selected


def _confirm_removal(viewer, removed_layers) -> bool:
    """Return True if the layers may be removed, saving them if requested."""
    removed_samples = [
        l
        for l in removed_layers
        if kind_in(l.metadata) in (Kind.CELLS, Kind.RINGS)
    ]
    dirty_layers = [
        l for l in removed_samples if l.metadata.get("_is_dirty", False)
    ]
    # Unapplied edits are lost when the edit session's working layer or the
    # cells/rings layers they would be applied to are removed. The editors
    # flag the working layer as dirty once the session contains edits.
    active_sessions = [
        layer.name
        for layer in viewer.layers
        if kind_in(layer.metadata) in EDIT_SESSION_KINDS
        and layer.metadata.get("_is_dirty", False)
        and (removed_samples or layer in removed_layers)
    ]
    if not dirty_layers and not active_sessions:
        return True

    lines = [f"• {l.name} (not saved)" for l in dirty_layers]
    lines += [f"• {name} (edits not applied)" for name in active_sessions]
    box = QMessageBox(
        QMessageBox.Icon.Warning,
        "Unsaved changes",
        "The following changes will be lost:\n\n" + "\n".join(lines),
    )
    # Unapplied edits cannot be saved: they must be applied in the editor first
    save_button = (
        box.addButton("Save Changes", QMessageBox.ButtonRole.AcceptRole)
        if dirty_layers and not active_sessions
        else None
    )
    discard_button = box.addButton(
        "Discard Changes", QMessageBox.ButtonRole.DestructiveRole
    )
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()

    clicked = box.clickedButton()
    if save_button is not None and clicked is save_button:
        # Saved synchronously: the layers must be written before removal
        for _event in save_layers(
            [LayerSnapshot.of(layer) for layer in dirty_layers]
        ):
            pass
        for layer in dirty_layers:
            layer.metadata["_is_dirty"] = False
        return True
    return clicked is discard_button
