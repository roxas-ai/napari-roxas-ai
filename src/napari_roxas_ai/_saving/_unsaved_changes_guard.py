"""
Ask for confirmation before removing layers loses unsaved changes.

napari offers no cancellable hook before layers are removed, but every removal
from the UI (delete button, Delete key, shortcut) goes through
``viewer.layers.remove_selected()``, so that method is guarded per viewer.

Changes are lost when the cells or rings layer of an unsaved change goes, when
the last data layer goes (the sample closes), or when the editors' working
layer, or what its edits would be applied to, goes with edits not applied.
"""
from typing import TYPE_CHECKING

from napari.utils.notifications import show_error
from qtpy.QtWidgets import QMessageBox

from napari_roxas_ai._jobs import Job, JobStatus, run_job_sync
from napari_roxas_ai._workspace import (
    DATA,
    DataFile,
    Workspace,
    kind_of,
    layer_file,
)

from ._operations import save_sample

if TYPE_CHECKING:
    import napari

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


def _lost_changes(viewer, removed_layers) -> tuple[list[str], list[str]]:
    """What removing the layers loses: unsaved changes, edits not
    applied."""
    workspace = Workspace.of(viewer)
    sample = workspace.sample
    removed_data = [
        layer for layer in removed_layers if kind_of(layer) in DATA
    ]
    unsaved = []
    if sample is not None and removed_data:
        closes = all(
            layer in removed_layers
            for layer in viewer.layers
            if kind_of(layer) in DATA
        )
        if closes:
            if sample.is_unsaved:
                unsaved.append(sample.name)
        else:
            unsaved += [
                layer.name
                for layer in removed_data
                if _is_unsaved(sample, layer)
            ]
    editing = workspace.editing
    not_applied = (
        [editing.name]
        if editing is not None
        and editing in viewer.layers
        and (removed_data or editing in removed_layers)
        else []
    )
    return unsaved, not_applied


def _is_unsaved(sample, layer) -> bool:
    """Whether ``layer`` shows a data file of the sample with unsaved
    changes."""
    file = layer_file(kind_of(layer))
    return isinstance(file, DataFile) and sample.unsaved(file.data)


def _confirm_removal(viewer, removed_layers) -> bool:
    """Return True if the layers may be removed, saving them if requested."""
    unsaved, not_applied = _lost_changes(viewer, removed_layers)
    if not unsaved and not not_applied:
        return True

    lines = [f"• {name} (not saved)" for name in unsaved]
    lines += [f"• {name} (edits not applied)" for name in not_applied]
    box = QMessageBox(
        QMessageBox.Icon.Warning,
        "Unsaved changes",
        "The following changes will be lost:\n\n" + "\n".join(lines),
    )
    # Unapplied edits cannot be saved: they must be applied in the editor first
    save_button = (
        box.addButton("Save Changes", QMessageBox.ButtonRole.AcceptRole)
        if unsaved and not not_applied
        else None
    )
    discard_button = box.addButton(
        "Discard Changes", QMessageBox.ButtonRole.DestructiveRole
    )
    box.addButton(QMessageBox.StandardButton.Cancel)
    box.exec()

    clicked = box.clickedButton()
    if save_button is not None and clicked is save_button:
        # Saved synchronously: the sample must be written before removal
        workspace = Workspace.of(viewer)
        snapshot = workspace.snapshot()
        outcome = run_job_sync(Job("Saving", save_sample, args=(snapshot,)))
        if outcome.status is not JobStatus.SUCCEEDED:
            show_error(f"Saving failed: {outcome.error}")
            return False
        workspace.sample.saved(outcome.result)
        return True
    return clicked is discard_button
