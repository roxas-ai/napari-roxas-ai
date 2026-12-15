"""
The state of each file of the open sample, as the saving widget shows it.
"""

from dataclasses import dataclass
from enum import Enum
from pathlib import Path

from napari_roxas_ai._workspace import (
    CELLS_TABLE,
    RINGS_TABLE,
    Kind,
    Output,
    Part,
    Workspace,
)


class FileState(Enum):
    # The file holds what the sample has
    SAVED = "saved"
    # Saving writes (or redraws) it
    UNSAVED = "unsaved"
    # Measurements of cells or rings that changed since: measure again
    # (saving keeps the file)
    OUTDATED = "outdated"
    # There is no such file, and saving writes none
    MISSING = "missing"


@dataclass(frozen=True)
class SampleFile:
    label: str
    path: Path
    state: FileState


def file_states(workspace: Workspace) -> list[SampleFile]:
    """The files of the open sample and their state; none without one."""
    sample = workspace.sample
    if sample is None:
        return []
    paths = sample.paths
    rings = workspace.find(Kind.RINGS)
    has_rings = rings is not None and not rings.features.empty

    def layer_file(kind: Kind, part: Part, path: Path) -> FileState:
        if part in sample.dirty and workspace.find(kind) is not None:
            return FileState.UNSAVED
        return _on_disk(path)

    out_of_date = sample.out_of_date

    def measurement_file(name: str, path: Path, measured_as: str) -> FileState:
        value = getattr(sample.measurements, name)
        if value is None and not path.exists():
            return FileState.MISSING
        if measured_as in out_of_date:
            return FileState.OUTDATED
        if value is not None and value is not getattr(
            sample.saved_measurements, name
        ):
            return FileState.UNSAVED
        return _on_disk(path)

    def output_file(output: Output, path: Path) -> FileState:
        # Drawn from the rings: without them, saving draws nothing
        if output in sample.stale and has_rings:
            return FileState.UNSAVED
        return _on_disk(path)

    metadata = (
        FileState.UNSAVED
        if Part.METADATA in sample.dirty
        else _on_disk(paths.metadata)
    )
    files = [
        ("Cells", paths.cells, layer_file(Kind.CELLS, Part.CELLS, paths.cells)),
        ("Rings", paths.rings, layer_file(Kind.RINGS, Part.RINGS, paths.rings)),
        ("Metadata", paths.metadata, metadata),
        (
            "Cells table",
            paths.cells_table,
            measurement_file("cells", paths.cells_table, CELLS_TABLE),
        ),
        (
            "Rings table",
            paths.rings_table,
            measurement_file("rings", paths.rings_table, RINGS_TABLE),
        ),
        (
            "CWT circles",
            paths.cwt,
            measurement_file("cwt", paths.cwt, CELLS_TABLE),
        ),
        (
            "Annotated image",
            paths.annotated_image,
            output_file(Output.ANNOTATED_IMAGE, paths.annotated_image),
        ),
        (
            "Reference plot",
            paths.reference_plot,
            output_file(Output.REFERENCE_PLOT, paths.reference_plot),
        ),
    ]
    return [SampleFile(*file) for file in files]


def _on_disk(path: Path) -> FileState:
    return FileState.SAVED if path.exists() else FileState.MISSING
