"""Helpers for tests about what of a sample is saved."""

from napari_roxas_ai._workspace import (
    SAMPLE_FILES,
    FileState,
    HeldFile,
    file_states,
)


def as_saved(sample, *files: HeldFile) -> None:
    """As if the sample's ``files`` (default: all) held what it has (just
    read or saved)."""
    for file in files or tuple(sample.current):
        if file in sample.current:
            sample._on_disk[file] = sample.current[file]


def unsaved(sample) -> set[HeldFile]:
    """The files of the sample that don't hold what it has."""
    return {
        file
        for file in SAMPLE_FILES
        if isinstance(file, HeldFile) and sample.unsaved(file)
    }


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
