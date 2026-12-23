# Saving & Traceability

This page describes how ROXAS AI holds an open sample, decides what Save writes, and tracks whether each file still matches the data it was made from. It documents the current behavior of the code. For the practical Save steps and the meaning of each light, see [Manual Editing → 8 – Save](../user_guide/manual_editing.md#8-save-cells-rings-editing); file contents are described in [File Formats](file_formats.md).

## Data Model

| Concept | Module | Description |
| :--- | :--- | :--- |
| `Workspace` | `_workspace/workspace.py` | Per-viewer singleton (`Workspace.of(viewer)`) holding **one open sample at a time**. Layers are views drawn from the sample and are never read back. |
| `Sample` | `_workspace/sample.py` | In-memory source of truth. Created by `Sample.read(paths)` (a generator yielding progress per file). Holds per file: the content, `_current` (fingerprint of what it holds) and `_on_disk` (fingerprint of what the file holds). |
| `SampleSnapshot` | `_workspace/sample.py` | Frozen view taken on the GUI thread by `Sample.snapshot()`; saving and file states are computed from it. It holds references, not copies. |
| `SamplePaths` | `_workspace/paths.py` | Frozen dataclass of the sample **stem**: a POSIX path without suffix, relative to the `project_directory` setting (absolute if the sample is outside the project). `SamplePaths.of_file(path)` accepts the scan or any sample file; `.base` is the absolute stem, `.name` its last component. |
| File names | `_workspace/file_names.py` | Fixed suffixes (not configurable), below. |

The sample name is `sample_name` from the metadata, else the stem's last component. Because the stem is relative to the project, moving or renaming the project folder does not change a sample's identity.

### Sample Files

`SAMPLE_FILES` (`_workspace/files/__init__.py`), in processing order:

| File | Suffix | Class kind | `made_from` |
| :--- | :--- | :--- | :--- |
| Scan | `<stem>.rxs<image ext>` (`SCAN_SUFFIX`, `IMAGE_EXTENSIONS`) | `InputFile` (read, never written) | – |
| Cells | `.cells.png` | `DataFile` | scan |
| Rings | `.rings.svg` | `DataFile` | scan |
| Metadata | `.metadata.json` | `DataFile` | – |
| Cells table | `.cells_data.csv` | `DataFile` | `MEASURED_FROM` |
| CWT | `.cwt.json` | `DataFile` | `MEASURED_FROM` |
| Rings table | `.rings_data.csv` | `DataFile` | `MEASURED_FROM` |
| Annotated image | `.annotated.jpg` | `RenderedFile` | scan, cells, rings, `rings_outmost_complete_year` |
| Crossdating plot | `.xdated_series.jpg` | `RenderedFile` | rings, `rings_outmost_complete_year`, `reference_series`, `spatial_resolution`, crossdating files |

`MEASURED_FROM` = cells, rings, `spatial_resolution`, `sample_type`. When only cells or only rings are measured, only that geometry input is recorded. `SamplePaths.scan` returns the first sorted match of the scan glob, or none. The crossdating files are an `OutsideInput` found by the upward search described in [Crossdating Internals](crossdating_internals.md#finding-crossdating-files-for-a-sample). `LAYER_FILES` (scan, cells, rings, CWT) are the files shown as layers.

## Fingerprints

All fingerprints are SHA-1 (`base.py::sha1`) unless stated otherwise.

| Input | What is hashed | Consequence |
| :--- | :--- | :--- |
| Scan | Shape, dtype and bytes of the **decoded pixels** | Re-encoding the image with identical pixels keeps the fingerprint. |
| Cells | Mask shape and `np.packbits(mask > 0)` | Only which pixels are cells counts, not the label numbers. On reading, the brightest value is taken as cells; an image of one value has no cells. |
| Rings | Boundary points `row,col` rounded to 3 decimals, `;`-joined, as `.rings.svg` stores them | Ring years are not included; the outermost year is a separate input. No boundaries → no fingerprint. |
| Tables, CWT | Encoded file bytes (`BytesFile`): tables as CSV with `;` and `utf-8-sig`; CWT as JSON, floats rounded to 2 decimals, indent 2 | When read from disk, the raw file bytes; an unreadable file counts as none. |
| Metadata values | JSON of the single value (`SampleMetadata.fingerprint(key)`) | Used for `Key` inputs such as `spatial_resolution`. The whole-file fingerprint excludes `files_version` and `None` values. |
| Crossdating files | SHA-256 of each found file's name and content SHA-256 (content hash cached by path, modification time and size) | Editing, adding or removing a crossdating file changes the crossdating plot's input. None if no file is found. |

Rendered files have no content fingerprint; they are tracked only by their `built_from` record. All fingerprints are identical after saving and reopening, so reopening a saved sample shows it as saved. A change of the outermost year alone renumbers the tables instead of making them out of date.

## Metadata Records

Two keys of `<sample>.metadata.json` record the file history:

**`built_from`**: `{file: {input: fingerprint}}`, the fingerprints of the inputs each file was made from when it was made. Input names are file names, metadata keys or `crossdating`.

| Recorded by | Files | Inputs |
| :--- | :--- | :--- |
| Segmentation (`_segmentation/_operations.py::apply_segmentation`, used by 3A and 3B) | `cells`, `rings` | scan (only if it has a fingerprint) |
| Rings editor (rings drawn from scratch) | `rings` | scan |
| Measurement (`_measurements/_operations.py::record_measurement`, 9A and 9B) | `cells_table`, `rings_table`, `cwt` | cells (after cleaning) and/or rings, `spatial_resolution`, `sample_type` |
| Save (`save_sample`) | `annotated_image`, `reference_plot` | the inputs used for drawing, including the reference series the draw found; recorded even when drawing was skipped (e.g. no crossdating file) |
| `record_files(paths, files)` (import of ROXAS Classic files in 1, legacy conversion) | existing files | current fingerprints |

**`written`**: `{file: fingerprint}`, the fingerprint of each data file with `made_from` (cells, rings, tables, CWT) as ROXAS AI last wrote it. Recorded by Save (also in the batch widgets, which save through `save_sample`) and by `record_files`. Not recorded for the scan, the metadata or rendered files.

**`files_version`**: `MetadataFile.encode` sets it to the running plugin version on **every** metadata write (Save, `record_files`, conversion). It is excluded from the metadata fingerprint. Samples without a version ≥ `0.2.3` are treated as old projects; see [Legacy Project Conversion](legacy_conversion.md).

## File States and Lights

`FileState` (`_workspace/files/base.py`) with `FileStatus(state, detail)`; `file_states` computes them in `SAMPLE_FILES` order, passing the states of earlier files as `upstream`. Colours are defined in `LIGHTS` (`_saving/_samples_saving_widget.py`):

| State | Light | Meaning for the user |
| :--- | :--- | :--- |
| `SAVED` | green `#3fb950` | File matches the open image. |
| `UNSAVED` | yellow `#e3b341` | Data changed; Save writes it. |
| `REDRAWN` | yellow | Overview image whose inputs changed or that has no record; Save redraws it. |
| `OUTDATED` | red `#f85149` | Made from data that has changed since, or of unknown origin; kept as it is until made again. |
| `MISSING` | gray ✕ | No such file, or an overview image that can't be drawn. |

### Rules for Data Files

`DataFile.status`, first matching rule wins:

1. No data and no file → `MISSING`.
2. Has `made_from` but no `built_from` record → `OUTDATED` (*not known what it was made from*).
3. File exists, has `made_from` and its on-disk fingerprint is known:
    - no `written` record → `OUTDATED` (*not known if it was changed outside the plugin*);
    - `written` ≠ on-disk fingerprint → `OUTDATED` (*changed outside the plugin*, e.g. replaced by hand).
4. A recorded input's fingerprint differs from the current one → `OUTDATED`. An input without a current fingerprint (e.g. no rings) does not count as changed.
5. A recorded input file is `OUTDATED` upstream → `OUTDATED` (**propagation**).
6. Content differs from the file (`sample.unsaved`) → `UNSAVED`.
7. File exists → `SAVED`, otherwise `MISSING`.

Consequences:

- Red wins over yellow for the same file, because the `OUTDATED` rules come first.
- Red spreads only between data files, through recorded inputs: e.g. tables and CWT become red when the cells or rings they were measured from are red. Cells and rings depend only on the scan, which is never red, so nothing spreads into them.
- Yellow (unsaved) inputs do not spread.
- Typical red causes: cells and rings after the scan changed (segment again); tables and CWT after the cells, rings, spatial resolution or sample type changed (measure again); a file of an older version that was not converted.
- Restoring the inputs (e.g. undoing an edit) makes the file green again.
- A gray cross can also mean an overview cannot be drawn because a required input is missing, such as a scan, rings, or crossdating file.

### Rules for Rendered Files

`RenderedFile.status` (annotated image: needs the scan and cells or rings; crossdating plot: needs the rings):

- A needed input is missing: `OUTDATED` if the file exists and its inputs changed or it has no record; `SAVED` if it exists and is unchanged; otherwise `MISSING`.
- No record → `REDRAWN` (whether or not the file exists).
- Recorded inputs changed, or an input became available (e.g. drawn without cells, cells now present) → `REDRAWN`.
- Otherwise `SAVED` if the file exists, else `MISSING`.

Rendered files do not read `upstream`: an overview drawn from a red file is yellow (redrawn on Save), not red. The annotated-image settings (`cell_opacity`, `scale_factor`, `quality`, …) and the sample name are not inputs; changing them does not trigger a redraw.

## Save

Changes to the open sample—including detection, applied edits, year changes, crossdating and measurements—remain in memory until Save writes them. An image loaded from disk starts saved.

`_saving/_actions.py::start_saving(viewer)`:

1. Takes `workspace.snapshot()` on the GUI thread; shows *Nothing to save.* if no file needs saving.
2. Submits `Job("Saving", save_sample, …)` to the shared job runner (background worker).
3. On the result, calls `sample.saved(result)` on the main thread and shows *Saved <sample>.* Changes made since the snapshot stay unsaved.

`_saving/_operations.py::save_sample(snapshot)` (generator yielding progress, returns a `SaveResult`):

1. Creates the parent folder.
2. Writes every data file that needs saving (except metadata), in `SAMPLE_FILES` order, and records `written[file] = current fingerprint`. A file whose content encodes to nothing (e.g. rings without boundaries) is not written but still recorded.
3. Draws every rendered file in state `REDRAWN` and records its inputs in `built_from`.
4. Writes the metadata last, if it changed, or the draw found values (reference series), or records exist.

`needs_saving`: data files whose content differs from disk (including red ones, which stay red after saving); rendered files in state `REDRAWN`. The Save button is enabled when any file needs saving.

The comparison uses content fingerprints, so an undone edit or a measurement that produces the same table does not require a write. Files that cannot be drawn are not created; an overview that is missing but can be drawn is created on the first Save.

| File | Written / redrawn by Save when |
| :--- | :--- |
| `<sample>.cells.png`, `<sample>.rings.svg` | changed |
| `<sample>.metadata.json` | changed (outermost year, reference series, segmentation and measurement runs, records) |
| `<sample>.cells_data.csv`, `<sample>.rings_data.csv`, `<sample>.cwt.json` | measured; never removed, only marked out of date |
| `<sample>.annotated.jpg` | scan, cells, rings or outermost year changed, or no record (drawn with `cell_opacity`, `cell_fill_color`, `year_label_size`, scale factor and JPEG quality from Settings) |
| `<sample>.xdated_series.jpg` | rings, outermost year, reference series, spatial resolution or crossdating files changed, or no record; it uses the image's reference series when available, otherwise the series whose name best matches the image name, which is then recorded. See [Crossdating Internals](crossdating_internals.md#exported-crossdating-plot). |

The batch widgets (3B, 9B) read each sample with `Sample.read`, change it in memory, and save it with the same `save_sample`, so their files and records follow the same rules.

## Unsaved Changes and Layer Removal

- **Kinds, not names**: each ROXAS AI layer stores its kind in `layer.metadata["roxas_kind"]` (`Kind`: `rxs`, `cells`, `rings`, `cells_edit`, `rings_edit`, `rings_years`, `cwt_circles`, `preview`, `overlay`). `Workspace.find` / `find_all` filter by kind; the displayed name `<sample>.<kind>` is cosmetic, so renaming a layer changes nothing. The data layers are `DATA = {rxs, cells, rings}`.
- **Guard** (`_saving/_unsaved_changes_guard.py::install_unsaved_changes_guard`, installed by `Workspace`, idempotent): wraps `viewer.layers.remove_selected`. Changes are lost when all data layers are removed while the sample is unsaved, or when an editing layer with unapplied edits (or the data layers during editing) is removed. The dialog offers **Save Changes**, **Discard Changes** and **Cancel**; Save is offered only when no edits are unapplied, and runs `save_sample` synchronously.
- `confirm_closing(viewer)` applies the same check when the viewer closes.
- Removing a layer never changes the sample: removing the scan, cells or rings layer hides it (its file is still saved by Save). The sample closes when its last data layer is removed. Direct `layers.remove` calls are not guarded.
- **Loading another sample** calls the same guard before replacing the open one; see [Widgets & Groups → Loading a Sample](widgets_and_groups.md#loading-a-sample).
