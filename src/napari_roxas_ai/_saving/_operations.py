"""
Saving a sample: what is unsaved, then the outputs that are stale.
"""

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._measurements._sample_measurer import (
    save_cwt_visualization_json,
)
from napari_roxas_ai._workspace import Key, Output, Part, SampleSnapshot
from napari_roxas_ai._writer import (
    write_cells,
    write_cells_table,
    write_rings,
    write_rings_table,
)
from napari_roxas_ai._writer.annotated import save_sample_annotated_image

from ._outputs import render_reference_plot


def save_sample(snapshot: SampleSnapshot):
    """
    Write the unsaved parts of ``snapshot``, then draw its stale outputs.

    The measurement files hold what the sample has: each is written if it
    changed, and removed when the sample has none. The metadata is written
    last, with the reference series the reference plot was drawn against.

    Returns the metadata values found while saving (see ``Sample.saved``).
    """
    paths, dirty, stale = snapshot.paths, snapshot.dirty, snapshot.stale
    total = 3
    paths.base.parent.mkdir(parents=True, exist_ok=True)

    yield Progress(0, total, "Saving…")
    if Part.CELLS in dirty and snapshot.cells is not None:
        write_cells(paths, snapshot.cells)
    if Part.RINGS in dirty and snapshot.rings is not None:
        write_rings(paths, snapshot.rings, snapshot.image_shape)
    if Part.MEASUREMENTS in dirty:
        _write_measurements(snapshot)

    values = {}
    yield Progress(1, total, "Drawing…")
    if Output.ANNOTATED_IMAGE in stale and _has_rings(snapshot):
        save_sample_annotated_image(
            paths,
            snapshot.rings,
            cells_data=snapshot.cells,
            scan_data=snapshot.scan,
        )
    if Output.REFERENCE_PLOT in stale and snapshot.image_shape is not None:
        reference_series, _message = render_reference_plot(
            paths, snapshot.rings, snapshot.image_shape[1], snapshot.metadata
        )
        if reference_series is not None:
            values[Key.REFERENCE_SERIES] = reference_series

    yield Progress(2, total, "Saving…")
    if Part.METADATA in dirty or values:
        snapshot.metadata.with_values(values).save(paths)
    yield Progress(total, total)
    return values


def _has_rings(snapshot: SampleSnapshot) -> bool:
    return snapshot.rings is not None and not snapshot.rings.empty


def _write_measurements(snapshot: SampleSnapshot) -> None:
    paths = snapshot.paths
    new, saved = snapshot.measurements, snapshot.saved_measurements
    writers = (
        (new.cells, saved.cells, paths.cells_table, write_cells_table),
        (new.rings, saved.rings, paths.rings_table, write_rings_table),
        (new.cwt, saved.cwt, paths.cwt, _write_cwt),
    )
    for value, saved_value, path, write in writers:
        if value is None:
            path.unlink(missing_ok=True)
        elif value is not saved_value:
            write(paths, value)


def _write_cwt(paths, cwt: dict) -> None:
    save_cwt_visualization_json(paths.cwt, cwt)
