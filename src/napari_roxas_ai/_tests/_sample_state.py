"""Helpers for tests about what of a sample is saved."""

from napari_roxas_ai._workspace import Data, FileState, file_states


def as_saved(sample) -> None:
    """As if the sample's files held what it has (just read or saved)."""
    sample._on_disk.update(sample.current)


def unsaved(sample) -> set[Data]:
    """The data of the sample its files don't hold."""
    return {data for data in Data if sample.unsaved(data)}


def states(workspace) -> dict[str, FileState]:
    """The state of each file of the open sample, by file name."""
    return {
        file.name: status.state
        for file, status in file_states(workspace.snapshot())
    }


def redrawn(workspace) -> set[str]:
    """The files Save would redraw."""
    return {
        name
        for name, state in states(workspace).items()
        if state is FileState.REDRAWN
    }
