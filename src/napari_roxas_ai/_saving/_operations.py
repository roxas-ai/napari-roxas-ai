"""
Saving a sample: what its files say Save does (see ``_workspace.files``).
"""

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._workspace import (
    METADATA,
    DataFile,
    RenderedFile,
    SampleSnapshot,
    SaveResult,
    files_to_save,
    save_records,
)


def save_sample(snapshot: SampleSnapshot):
    """
    Write the data files whose content changed, then draw the rendered
    files whose inputs changed (see ``_workspace.files``).

    The metadata is written last: with the reference series the reference
    plot was drawn against, what each data file written holds and what each
    drawn file was made from (``save_records``). Files that are out of date
    are written as they are, never removed.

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

    values, drawn, notes = {}, {}, {}
    for step, file in enumerate(rendered, start=len(data_files)):
        yield Progress(step, total, f"Drawing {file.label.lower()}…")
        drawing = file.draw(snapshot)
        values.update(drawing.values)
        notes[file.name] = drawing.note
        # Made from the values it was drawn with (the reference series)
        drawn_with = snapshot.with_metadata(
            snapshot.metadata.with_values(values)
        )
        drawn[file.name] = file.inputs(drawn_with)

    yield Progress(total - 1, total, "Saving metadata…")
    records = save_records(snapshot.metadata, written, drawn)
    if snapshot.unsaved(METADATA) or values or records:
        metadata = snapshot.metadata.with_values({**values, **records})
        METADATA.write(paths, metadata)
        written[METADATA] = METADATA.fingerprint(metadata)
    yield Progress(total, total, "Saving metadata…")
    return SaveResult(written=written, values=values, drawn=drawn, notes=notes)
