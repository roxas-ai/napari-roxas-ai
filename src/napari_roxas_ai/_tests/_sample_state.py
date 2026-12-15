"""Helpers for tests about what of a sample is saved."""

from napari_roxas_ai._workspace import (
    SAMPLE_FILES,
    FileState,
    HeldFile,
    Sample,
    SampleMetadata,
    SamplePaths,
    Workspace,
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


def show(viewer, file, content, **attributes):
    """The layer of ``file`` (scan, cells, rings) showing ``content``, as
    the workspace draws it: the content of the open sample (an empty sample
    "sample" is opened first if none is). ``attributes``: set on the layer
    (e.g. ``visible``)."""
    workspace = Workspace.of(viewer)
    if workspace.sample is None:
        workspace.sample = Sample(SamplePaths("sample"), SampleMetadata())
    workspace.sample.set_content(file, content)
    layer = workspace.find(file.kind)
    for name, value in attributes.items():
        setattr(layer, name, value)
    return layer
