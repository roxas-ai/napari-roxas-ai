"""
Saving a sample: what its files say Save does (see ``_workspace.files``).
"""

from collections.abc import Callable
from typing import Any

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._workspace import (
    CELLS,
    METADATA,
    RINGS,
    SCAN,
    DataFile,
    Key,
    Output,
    RenderedFile,
    SampleSnapshot,
    SaveResult,
    files_to_save,
)
from napari_roxas_ai._writer.annotated import save_sample_annotated_image

from ._outputs import render_reference_plot

def _draw_annotated_image(snapshot: SampleSnapshot) -> dict[Key, Any]:
    save_sample_annotated_image(
        snapshot.paths,
        snapshot.TBR_rings,
        cells_data=snapshot.content(CELLS),
        scan_data=snapshot.content(SCAN),
    )
    return {}


def _draw_reference_plot(snapshot: SampleSnapshot) -> dict[Key, Any]:
    reference_series, _message = render_reference_plot(
        snapshot.paths,
        snapshot.TBR_rings,
        snapshot.content(RINGS).image_shape[1],
        snapshot.metadata,
    )
    if reference_series is None:
        return {}
    return {Key.REFERENCE_SERIES: reference_series}


# How each rendered file is drawn; returns the metadata values found
_DRAWERS: dict[str, Callable[[SampleSnapshot], dict[Key, Any]]] = {
    Output.ANNOTATED_IMAGE.value: _draw_annotated_image,
    Output.REFERENCE_PLOT.value: _draw_reference_plot,
}


def save_sample(snapshot: SampleSnapshot):
    """
    Write the data files whose content changed, then draw the rendered
    files whose inputs changed (see ``_workspace.files``).

    The metadata is written last: with the reference series the reference
    plot was drawn against, and what each drawn file was made from. Files
    that are out of date are written as they are, never removed.

    Returns what was written (``SaveResult``, see ``Sample.saved``).
    """
    paths = snapshot.paths
    files = files_to_save(snapshot)
    data_files = [
        file
        for file in files
        if isinstance(file, DataFile) and file is not METADATA
    ]
    rendered = [file for file in files if isinstance(file, RenderedFile)]
    total = len(data_files) + len(rendered) + 1
    paths.base.parent.mkdir(parents=True, exist_ok=True)

    written = {}
    for step, file in enumerate(data_files):
        yield Progress(step, total, f"Saving {file.label.lower()}…")
        file.write(paths, snapshot.content(file))
        written[file] = snapshot.current[file]

    values, drawn = {}, {}
    for step, file in enumerate(rendered, start=len(data_files)):
        yield Progress(step, total, f"Drawing {file.label.lower()}…")
        values.update(_DRAWERS[file.name](snapshot))
        # Made from the values it was drawn with (the reference series)
        drawn_with = snapshot.with_metadata(
            snapshot.metadata.with_values(values)
        )
        drawn[file.name] = file.inputs(drawn_with)

    yield Progress(total - 1, total, "Saving metadata…")
    if snapshot.unsaved(METADATA) or values or drawn:
        metadata = snapshot.metadata.with_values(values)
        if drawn:
            built_from = metadata.get(Key.BUILT_FROM) or {}
            metadata = metadata.with_values(
                {Key.BUILT_FROM: {**built_from, **drawn}}
            )
        METADATA.write(paths, metadata)
        written[METADATA] = METADATA.fingerprint(metadata)
    yield Progress(total, total)
    return SaveResult(written=written, values=values, drawn=drawn)
