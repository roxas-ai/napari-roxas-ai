# Widgets & Groups

This page records how the widget groups are assembled, how the widgets inside the Manual Editing group exchange data with the open anatomical image, and how the project directory and the Batch Operations widgets work. It is the complete version: it repeats the controls and outputs listed in the user guide and adds the mechanisms behind them. It describes the current behaviour of the code. The user workflow is documented in [Project Directory](../user_guide/project_directory.md), [Manual Editing](../user_guide/manual_editing.md), [Batch Operations](../user_guide/batch_operations.md) and the [User Guide overview](../user_guide/widgets.md); the scientific method (variables, formulas, filters) is documented only in the Reference ([Output Variables](../reference/output_variables.md), [Measurement Methods](../reference/measurement_methods.md)). Visual crossdating (7) is documented in [Crossdating Internals](crossdating_internals.md).

## Launcher

The `napari-roxas` command starts napari pre-configured for ROXAS AI:

1. **Installs the shortcuts immediately**: viewport navigation (`W`, `A`, `S`, `D`, `Q`, `E`) and the group shortcuts (`Ctrl+Shift+M`, `Ctrl+Shift+B`, `Ctrl+Shift+W`).
2. **Docks the Manual Editing group** in the right sidebar.

When napari is started with the standard `napari` command, the shortcuts and the duplicate-prevention hooks are installed the first time any ROXAS AI widget or menu command is opened in that session.

## Group Composition and Layout

The group definitions are in `src/napari_roxas_ai/shortcuts/_shortcuts.py`:

| Group | Shortcut | Hosted widgets, in order |
| :--- | :--- | :--- |
| Manual Editing | `Ctrl+Shift+M` | `2/4 - Load image(s)`, `3A - Detect cells & rings (individual image)`, `5 - Edit cells`, `6 - Edit rings`, `9A - Measure cells & rings (individual image)`; footer: `8 - Save cells & rings editing` |
| Batch Operations | `Ctrl+Shift+B` | `1 - Prepare project images for analysis`, `3B - Batch detect cells & rings`, `9B - Batch measure & update` |

Standalone widgets, not part of a group: `0 - Define project directory`, `7 - Visual crossdating` and `ZZ - Settings`.

```mermaid
flowchart LR
    subgraph Manual_Editing ["Manual Editing Group (Ctrl+Shift+M)"]
        direction TB
        M1["2/4 - Load Image(s)"] --> M2["3A - Detect Cells & Rings"]
        M2 --> M3["5 - Edit Cells"]
        M3 --> M4["6 - Edit Rings"]
        M4 --> M5["9A - Measure Cells & Rings"]
    end

    subgraph Batch_Operations ["Batch Operations Group (Ctrl+Shift+B)"]
        direction TB
        B1["1 - Prepare Project Images"] --> B2["3B - Batch Detect Cells & Rings"]
        B2 --> B3["9B - Batch Measure & Update"]
    end

    Cross["7 - Visual Crossdating"]
    Settings["ZZ - Settings"]
    ProjDir["0 - Define Project Directory"]

    ProjDir -.-> Manual_Editing & Batch_Operations
    Manual_Editing <--> Cross
    Settings -.-> Manual_Editing & Batch_Operations & Cross
```

`create_manual_editing_group_widget` and `create_batch_operations_group_widget` construct these ordered lists. Both pass their widgets to `_build_group_scroll_container`, which creates a scroll area, adds a heading before each widget, and hosts each widget's native Qt widget. Manual Editing passes the Save widget as a footer; the helper places it below the scroll area so it remains visible while the workflow widgets scroll.

## Napari Menu Contributions

`src/napari_roxas_ai/napari.yaml` lists both group commands and the individual widget commands. The group members therefore remain launchable individually from napari's Plugins menu; the user guide recommends opening the group for the intended workflow. The manifest is unchanged by the documentation restructuring.

When a group is opened, its loader closes existing dock widgets before creating the group. `is_widget_already_present` checks for a widget class both as a standalone dock and among the classes hosted by a group. If an individual widget is opened while the same class is already present, the duplicate dock is removed and the notification `'<Widget Name>' is already active in the sidebar.` is shown.

## Shortcut Installation

`install_wasd_shortcuts` is installed when a group is loaded. It removes napari's default bindings for `Q`, `W`, `E`, `A`, `S` and `D`, then adds:

- `W`, `A`, `S`, `D` to pan the viewer; holding `Shift` pans farther.
- Arrow keys for the same pan directions; holding `Shift` pans farther.
- `Q` and `E` to decrease or increase the viewer zoom.
- `Ctrl+Shift+M` to open Manual Editing, `Ctrl+Shift+B` to open Batch Operations, and `Ctrl+Shift+W` to close all dock widgets.

The bindings are installed once per viewer. The workflow-group shortcuts are registered with `viewer.bind_key` and open the groups in the right sidebar. Widget-scoped shortcuts (editors 5 and 6) are listed below and in the [Shortcuts Reference](../reference/shortcuts.md).

## Project Directory (0)

`0 - Define project directory` is a menu command (`napari.yaml`: `napari_roxas_ai:open_project_directory_dialog`), not a dock widget. `_project_directory/_project_directory_dialog.py::open_project_directory_dialog` opens `QFileDialog.getExistingDirectory`, starting at the current setting. On confirmation it calls `settings.set("project_directory", path)` and shows *Project directory set to: <path>*; cancelling changes nothing. Because the function returns `None`, the package filters napari's *failed to process result None* warning for it.

The same dialog is opened by the **Project Directory** buttons of 1, 2/4, 3B and 9B and by the legacy conversion dialog's *Choose another directory*.

**Synchronization**: `SettingsManager.add_listener(key, callback)` holds weak references per top-level key. After a change is saved, listeners receive a deep copy of the new value, only if it differs from the old one; a failing listener is printed and skipped. Widgets 1, 3B and 9B register `_on_project_directory_changed`, which updates their directory, the elided path button (`_elide_path`, at most 40 characters, full path as tooltip) and their file list. The loader (2/4) and the legacy-project check ([Legacy Project Conversion](legacy_conversion.md)) also listen to this key.

**Inaccessible directory at startup**: `SettingsManager._load_settings` (after `upgrade_settings` and `sanitize_settings_floats`) checks the stored path with `_is_accessible_directory` (`Path.resolve()`, `is_dir()`, `os.access(R_OK | X_OK)`; `PermissionError`/`OSError` → not accessible; write access is not checked). If not accessible, it prints a `[settings]` message, issues a `RuntimeWarning`, tries `show_warning`, and resets `project_directory` to `None` (*Not set*). The file is saved only if the settings changed. This runs only when an existing settings file is read, before any listener exists, so no listener is notified.

## Loading a Sample

`SamplesLoadingWidget` lists prepared samples from the active project and opens the selected sample through the shared `Workspace`. A sample is identified relative to the project directory, so moving or renaming the project folder does not change the sample's internal file layout. The project-directory setting is observed by the loader and other widgets, keeping their directory state synchronized. A sample's metadata and associated scan, cell and ring data are loaded as the open sample; only one sample is active in a viewer. Replacing it calls the unsaved-changes guard before closing the current sample. The workspace holds sample metadata separately from the napari layers; layer visibility does not determine whether sample data are retained.

The loader's list displays available samples and a progress indicator while loading. The workspace also supplies high-contrast cell and ring colormaps, the ring-year overlay and, when CWT visualization is enabled and its data are present, the CWT circles layer. These layers are refreshed from sample data rather than being part of the editor's working geometry.

**Behaviour in detail**

- Samples are discovered by their `<sample>.metadata.json` files in the project directory.
- **Unsaved-changes guard**: if the open image is saved, it is closed right away; if it has unsaved changes (or edits not applied in an editor), the user is asked to **Save Changes**, **Discard Changes** or **Cancel** (the open image stays).
- The scan and the sample's metadata (scale, outermost ring year, ...) are read, and any available `.rings` and `.cells` data are loaded as layers. The metadata stays with the open image; the layers hold their data only.
- **Ring-year overlay**: layer tracking makes the `Rings Years` text overlay appear even if the ring editor is not docked.
- **CWT circles**: if `<sample>.cwt.json` is present and `cwt_visualization.enabled` is `true`, the `<sample>.cwt_circles` Shapes layer is created with hover tooltips.
- Colormaps: binary for cells, distinct colour cycling for rings.

**Controls**

| Control | Behaviour |
| :--- | :--- |
| Project Directory button | Shows and switches the active project directory (same dialog as `0 - Define project directory`). |
| Available Images list | Prepared samples in the project; 5 visible rows, scrolls beyond. Double-click loads the sample (same as **Load Selected Image**). |
| Load Selected Image | Loads the selected sample with its available cells and rings. |
| Progress bar | Loading progress. |

## Single-Sample Detection

`SingleSampleSegmentationWidget` exposes independent cell and ring options with model selectors and an optional decay model under cell detection. If neither cells nor rings are selected, the Run button is disabled. The selected model inference runs locally on CPU or GPU through the job runner; missing model weights are fetched as needed. Cell detection can run the decay model first, leaving out cells touching detected decay. The cell model is loaded as a packaged model, and the ring model follows the documented iterative regression approach based on Katzenmaier et al. (2025) to estimate continuous boundaries, enforce continuity across the sample width, order boundaries from bark to pith and construct labeled annual ring bands. Post-processing removes edge artefacts such as partial cells touching the image boundary. Results are returned to the active sample as cell and/or ring data, and the ring-year overlay is updated. Detection changes the open sample; persistence and redraw of derived files occur through Save. Existing measurements made from replaced geometry are marked out of date.

**Behaviour in detail**

- Models (PyTorch / PyTorch Lightning / SMP architectures) run in a non-blocking background worker thread. The cell model is a self-contained `torch.package` bundle (`.pt`). Missing weights are downloaded in the background and cached locally. Model details and citations: [Segmentation Models](../reference/segmentation_models.md).
- **Layers created or updated**: `<sample>.cells` (Labels), `<sample>.rings` (Labels) and the `Rings Years` text overlay.
- **Nothing is written**: the new layers, the segmentation metadata and the annotated image are saved with the image by Save. Measurements of replaced cells or rings are kept and marked out of date until measured again.

**Controls**

| Control | Behaviour |
| :--- | :--- |
| Cell Segmentation checkbox + model dropdown | Enables cell lumen detection with the chosen cell model (`.pt`). Unchecking disables the model dropdown and the decay analysis. |
| Use decay analysis checkbox + model dropdown | Under the cells row; detects decayed wood with the chosen decay model (`.pt`) and leaves out the cells touching it. The dropdown is enabled only while checked. |
| Ring Segmentation checkbox + model dropdown | Enables ring boundary detection with the chosen ring model (`.pt`). |
| Run Segmentation | Starts inference in a background worker; disabled if both options are unchecked. |

## Cell Editing

`CellsLayerEditorWidget` supports two edit paths:

- **Raster mode** copies the current cell mask into a temporary `Cells Modification` labels layer and applies paint/erase tools to that copy. The brush can be sized with `Ctrl`+mouse wheel or the brush-size control.
- **Vector mode** converts the cell mask to editable polygons using `vectorization.cells_tolerance`, then edits the polygon layer. The tolerance simplifies contours before editing.

During editing, ring, ring-year and CWT visualization layers are hidden and their prior visibility is restored when the session ends. Vector tools include lasso selection (`S`), line selection (`L`), vertex insertion/removal, polygon creation and deletion; raster tools include paint, erase and polygon drawing. Both modes provide a 50-edit undo history. Vector history snapshots shape coordinates and types, while raster history uses napari's label-paint history. Display colors, line widths and simplification tolerances come from Settings. **Cancel Cell Changes** removes the temporary layer without changing the sample. **Apply Cell Changes** rasterizes the edited polygons when needed, fills holes inside cells, updates the sample's cell mask and marks measurements and CWT circles out of date.

**Behaviour in detail**

- **Raster mode** paints directly on the label mask without geometric approximation. Brush diameter: 1–100 px; dimension-slider scrolling is suspended while resizing with `Ctrl`+wheel (`Cmd`+wheel on macOS).
- **Vector simplification affects saved data**: on Apply, all polygons, including unedited ones, are drawn back into a new cell raster, so a tolerance > 0 can change the saved geometry and therefore measurements.
- **Tools panel**: a toolbar under the Apply/Cancel buttons offers the tools of the mode (hover for name and shortcut); the options of the checked tool (**Brush size**, **Layer opacity**) are shown under it.
    - Vector mode: Pan/zoom, **Lasso select** (`S`: selects the cells with a vertex inside the loop; `Shift` adds to the selection), **Line select** (`L`: selects the cells the line crosses), Select vertices, Insert vertex, Remove vertex, Add polygons, Add polygons with a lasso, **Delete selected** and **Undo**.
    - Raster mode: Pan/zoom, Erase, Paint, Draw a polygon label and **Undo**.
- **Files**: nothing is written on Apply. Save writes `<sample>.cells.png` and redraws the annotated image. The cells table and `<sample>.cwt.json` of the old cells are kept, marked out of date.

**Controls**

| Control | Behaviour |
| :--- | :--- |
| Vector Mode / Raster (Pixel) Mode | Chooses how the next edit session edits the cells. |
| Edit Cells | Enters editing mode, hides ring layers and creates `Cells Modification`. |
| Delete Selected (tool) | Deletes the selected cell polygons (also `Delete` / `Backspace`). |
| Undo (tool) | Reverts the most recent edit of the session (also `Ctrl+Z`). |
| Apply Cell Changes | Commits edits, updates the `.cells` layer, restores layer visibility, exits editing mode. |
| Cancel Cell Changes | Discards edits, removes the working layer, restores visibility, exits editing mode. |

**Shortcuts (scope: `5 - Edit cells`)**: `Ctrl`+wheel brush size (raster); `S` lasso / `L` line select (vector); `Delete`/`Backspace` delete selected (vector); `Ctrl+Z` undo.

## Ring Editing

`RingsLayerEditorWidget` presents ring boundaries as editable paths in a temporary `Rings Modification` shapes layer. The boundaries are prepared from ring data, ordered left-to-right with `rearrange_coordinates`, and simplified according to `vectorization.rings_tolerance`; a custom vertex-insertion handler keeps inserted points near the boundary. Year features are retained for the `Rings Years` overlay. Cell and CWT visualization layers are hidden during editing and restored afterward.

The editor validates the edited boundaries before applying them to the sample. Tools include selecting shapes and vertices, lasso selection, inserting/removing vertices, adding paths or polylines, deleting and undoing. For overlapping boundaries, lasso deletion targets the topmost boundary. It supports multi-boundary movement, a 50-edit undo history (including boundary geometry, year metadata and transforms) and one-pixel or ten-pixel nudges with `Ctrl`+arrow keys or `Ctrl`+`Shift`+arrow keys. The year control ranges from `-100,000` to `9,999`. The user-facing procedure for a missing ring (a year without any cells) is to copy and paste an existing boundary exactly on top of the original, giving a zero-width ring that keeps the calendar-year series complete; for a wedging or incomplete ring, copy a boundary sharing the common contour, delete divergent vertices and extend the boundary along the observed trajectory. Display colors, line width and simplification tolerance come from Settings. Applying ring changes updates ring data and year labels in the open sample; if the outermost year changes, measurement years are renumbered and the existing measurements become out of date. It does not write files.

**Behaviour in detail**

- Proximity-based vertex insertion avoids self-intersecting loops.
- **On Apply** (`_apply_rings_geometries` → `rings_features` in `_utils/_rings_geometry.py`): `horizontal_rings_completion` extends every boundary that does not reach the left or right image edge with a straight horizontal segment from its first or last vertex. The boundaries are then sorted by `cells_above` (the area between boundary and image top) and dated back from the outermost year. Identical boundaries are not merged, so a pasted copy on top of the original becomes a zero-width ring with its own year (missing ring).
- Ring boundaries are simplified (only if the tolerance is > 0) before editing and are stored in their simplified form on Apply.
- **Tools panel** (under the Apply/Cancel buttons): Pan/zoom, Select shapes, Select vertices, **Lasso select vertices** (`S`; `Shift`+drag adds; drag the selection to move it; `Delete` deletes it), Insert vertex, Remove vertex, Add paths, Add polylines, **Delete selected** and **Undo**.
- **Movement**: several boundaries, or the whole layer, can be selected and moved by hand or by nudging, with transform undo tracking.
- **Lasso on overlapping boundaries**: vertices are removed only from the topmost boundary (highest shape index).
- **Undo** restores boundary geometries, calendar-year metadata, deleted-vertex markers and affine transforms.
- **Year changes**: a new outermost year renumbers the years of the measured rings and cells; after the boundaries change, the measurements are kept and marked out of date.
- **Files**: nothing is written until Save, which writes `<sample>.rings.svg`, `<sample>.metadata.json` and the tables, and redraws the annotated image (scan with boundaries, year labels and optional cell overlay: `cell_opacity`, `cell_fill_color`, `year_label_size`, scale factor, JPEG quality) and the crossdating plot.

**Controls**

| Control | Behaviour |
| :--- | :--- |
| Last Complete Ring Year (spin box) | Calendar year of the outermost complete ring, `-100,000` to `9,999`. |
| Update Year | Sets the outermost year and recalculates the year labels (saved with the image). |
| Edit Ring Boundaries | Enters vector editing and shows the boundary lines. |
| Lasso Select Vertices (tool, `S`) | Selects boundary vertices inside the loop (topmost boundary when overlapping). |
| Undo (tool) | Reverts the last shape edit, deletion or movement (also `Ctrl+Z`). |
| Perform Visual Crossdating | Opens `7 - Visual crossdating` for the active sample. |
| Apply Ring Changes | Validates topology and updates the `.rings` layer. |
| Cancel Ring Changes | Reverts to the original boundaries and restores layer states. |

**Shortcuts (scope: `6 - Edit rings`)**: `Ctrl`+arrows nudge 1 px; `Ctrl+Shift`+arrows nudge 10 px; `S` vertex lasso; `3`, `Delete` or `Backspace` delete selected vertices (napari's delete shortcut, configurable in the napari preferences); `Ctrl+Z` undo.

## Single-Sample Measurement

`SingleSampleMeasurementsWidget` checks that the requested cell or ring data and required metadata (including spatial resolution and sample type) are available, then calls the measurement workflow with the selected cell/ring options and measurement settings. Cell measurement produces the cell table and CWT data; ring measurement produces the ring table. Measuring only one type leaves the other type's existing table in place. The CWT quality-control layer is an additional viewer representation when cell measurement and visualization are enabled. The measurement operation also cleans non-measured edge artefacts from the cell mask. Results remain with the open sample until Save writes them. Scientific variable definitions and filters are documented in the Reference ([Output Variables](../reference/output_variables.md), [Measurement Methods](../reference/measurement_methods.md)).

**Behaviour in detail**

- Inputs: the `.cells` lumen mask, the `.rings` boundary geometry and the spatial resolution from the metadata.
- Outputs (definitions in the Reference): [cell-level variables](../reference/output_variables.md#cell-level-output-cells_datacsv), [ring-level variables](../reference/output_variables.md#ring-level-output-rings_datacsv), [CWT quality-control filtering](../reference/measurement_methods.md#cell-wall-thickness-cwt-quality-control-filtering).
- The `<sample>.cwt_circles` Shapes layer shows colour-coded inclusion (green) / exclusion (red) circles with hover tooltips (cell ID, sector, thickness, status, filter reasons). It is kept when the cells change (the measurements are then out of date).
- Saved with the image: `<sample>.cells_data.csv` (Measure Cells), `<sample>.rings_data.csv` (Measure Rings), `<sample>.cwt.json` and the measurement run in `<sample>.metadata.json`.

**Controls**

| Control | Behaviour |
| :--- | :--- |
| Measure Cells / Measure Rings | Select which measurements run. |
| Check Settings | Opens the Settings window as a floating widget (maximized with a margin over napari), expanded and scrolled to the measurement parameters. |
| Measure | Runs the analysis in a background worker with a spinner; cleans non-measured edge artefacts from the cell mask. Results are unsaved until Save. |

## Save Footer and File Lights {#save-footer-and-file-lights}

`SamplesSavingWidget` subscribes to workspace state changes and displays a status for the current image, metadata, CWT, cell and ring data, tables, annotated image and crossdating plot. The tooltip includes the file name and status detail. The Save button starts the shared save operation when at least one file needs saving.

The statuses are derived from sample-file state:

- `SAVED` is green; `UNSAVED` and `REDRAWN` are yellow. A yellow file is written or redrawn by Save.
- `OUTDATED` is red. It is retained rather than silently replaced; the data-producing operation must be repeated.
- `MISSING` is gray with a cross.

Save compares sample content with the records of what was written and what derived files were built from. Changed data files are written; eligible overview files are redrawn when their inputs change or the image is saved. The metadata records `written` and `built_from` values used to determine whether files remain current. A red data file can make downstream measurements out of date as well. See [File Formats](file_formats.md#3-processing-traceability) for the full schema and file lifecycle.

**Behaviour in detail**

- **Everything is kept in memory until saved**: segmentation, edits, year changes, crossdating and measurements change the open image only. An image loaded from disk starts saved.
- **Only what changed is written**, in a non-blocking background worker thread: each file is compared with the image by content fingerprint, so an undone edit or a measurement giving the same table leaves nothing to save. Overview images whose inputs changed are then redrawn; a missing overview image is drawn on the first save.
- **Layer removal**: removing the image's last layer while it has unsaved changes, or an editing layer with unapplied edits, asks to save, discard or cancel. Removing any other layer only hides it.
- **Lights**: Input Image, Metadata, CWT Circles; Cells Image, Cells Data, Annotated Image; Rings Image, Rings Data, xDating Plot.
- **Red causes**: cells and rings when the scan changed (segment again); measurement tables and CWT circles when the cells, rings, spatial resolution or sample type changed since measuring (measure again); a file without a record of what it was made from (older version, not converted).
- **Propagation**: red beats yellow and spreads to the data files (tables, CWT) made from a red file; overview images made from a red file turn yellow and are redrawn instead. The file is kept as it is and stays red after saving and reopening; restoring the inputs makes it green again.
- **Gray ✕**: no such file, or an overview image that can't be drawn (no scan, no rings, no crossdating file).
- **Files written**: `<sample>.cells.png` and `<sample>.rings.svg` when changed; `<sample>.metadata.json` when changed (outermost year, reference series, segmentation and measurement runs); measurement tables and `<sample>.cwt.json` when measured (never removed, only marked out of date); `<sample>.annotated.jpg` redrawn when cells, rings or year changed; `<sample>.xdated_series.jpg` redrawn when rings, year, reference series or crossdating files changed, against the image's reference series (else the best-matching series, which is then recorded).
- **Save button**: enabled when a light is yellow; reports "Saved <sample>.".

The full state rules, fingerprints and records are documented in [Saving & Traceability](saving_and_traceability.md).

## Batch Operations Group

The three batch widgets work on files, not on the open image: each sample is read with `Sample.read`, changed in memory with the same operations as the single-sample widgets, and saved with the same `save_sample` as Save (see [Saving & Traceability](saving_and_traceability.md#save)). They run as jobs on the shared job runner with a progress bar, and notify other widgets with `notify_project_files_changed` when they finish.

**Project file notifications**: `_utils/_project_files_events.py` provides `notify_project_files_changed` and `add_project_files_listener`. Widgets 1, 3B and the legacy conversion send notifications; 3B and 9B rescan their file lists for the same directory (`is_same_directory`) and keep the manual selection. This is not file-system watching: files added or changed outside the plugin appear only after the list is refreshed (e.g. by changing the project directory).

### Prepare Project Images (1)

`_preparation/_preparation_widget.py::PreparationWidget`; logic in `_preparation/_operations.py`; metadata dialog `_preparation/_metadata_dialog.py::MetadataDialog`; crossdating import in `_preparation/_crossdating_handler.py` (see [Crossdating Internals](crossdating_internals.md#importing-crossdating-files-widget-1)).

- **Discovery** (`discover_files` job): recursive glob for each extension of `IMAGE_EXTENSIONS` (`.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.png`, `.tif`, `.tiff`, `.bmp`, `.dib`, `.jp2`) in lower and upper case, de-duplicated and sorted.
- **Exclusions**: ROXAS AI outputs (`is_roxas_ai_output_file`: names ending, case-insensitively, in `.cells.png`, `.annotated.jpg` or `.xdated_series.jpg`) and ROXAS Classic outputs (`ROXAS_CLASSIC_OUTPUT_SUFFIXES`, case-sensitive: `_annotated.jpg`, `_annotated_cells.jpg`, `_annotated_twin.jpg`, `_ReferenceSeries.gif`, `_ReferenceSeries.jpg`, `_ReferenceSeriesLong.jpg`, `_Preview.jpg`). With *Process already processed files* unchecked, files already containing `.rxs` are skipped.
- **Metadata dialog**: one `MetadataDialog` per file, in the GUI thread, capturing spatial resolution, sample type, measurement geometry and outermost complete year. *Apply to all remaining samples* reuses the answer for the rest (with each sample's own name). Cancelling the first dialog prepares nothing; cancelling a later one prepares only the answered files.
- **Preparation** (`prepare_files` job, cancellable between files): extracts image metadata (`extract_image_metadata`: size, DPI, EXIF), merges and writes `<sample>.metadata.json` (`save_metadata`, `reference_series` set to `NA` if missing), then renames the image to `<sample>.rxs.<ext>` (original extension case kept; not renamed if it already contains `.rxs`).
- **Renaming** (`safe_rename_or_copy_delete`): creates the target folder, replaces an existing target, handles case-only renames on case-insensitive file systems via a temporary name, and falls back to copy + delete across devices (`EXDEV`). A rename failure is only printed; the metadata is already written. With a ROXAS Classic import, the original image is copied instead of moved.
- **ROXAS Classic import** (options in the metadata dialog): cells from `<image>_Vessels.scl` (`load_cells_from_roxas_scl`, border-touching cells removed); rings from `<image>_RingTraces.txt` with `<image>.cal` and `<image>_ROXAS_Settings.txt` (`_utils/_ringtraces_utils.py::ring_labels_from_roxas`), the outermost year from `<image>_Output_Rings.txt`. Missing files are skipped with a console message. Imported files are recorded with `record_files` once the scan has its final name, so they show as saved.

| Control | Behaviour |
| :--- | :--- |
| Project Directory button | Shows and switches the active project directory. |
| Process already processed files (with .rxs extension) | Checked by default: also lists images already named `.rxs`. |
| Manually select files to process | Shows the file list for a selection; otherwise all listed files are processed. |
| Reverse Selection | Inverts the selection. |
| Start Processing Image Files | Runs discovery, the metadata dialogs and the preparation job. |
| Start Processing Crossdating Files | Opens `CrossdatingSelectionDialog`. |

### Batch Detect Cells & Rings (3B)

`_segmentation/_batch_sample_segmentation.py::BatchSampleSegmentationWidget`.

- **Discovery**: `**/*.rxs.*`, excluding cells and rings files; with *Include Previously Segmented Images* unchecked, scans whose sample already has a cells or rings file are skipped.
- **Run**: the selected model files are checked (`ensure_file`), then `Job("Batch segmentation", segment_samples)` runs. `segment_samples` loads the models once (`Segmenter`); per scan: `Sample.read`, `segmenter.segment`, `apply_segmentation` (models and dates, outermost year, cells and rings, `built_from` the scan) and `save_sample`. These are the same functions as 3A followed by Save.
- **Files**: `<sample>.cells.png` and/or `<sample>.rings.svg`, `<sample>.metadata.json` with the models, dates, `rings_outmost_complete_year` and records; the annotated image and crossdating plot are redrawn when needed. Measurements of replaced cells or rings are kept and marked out of date.
- A failing sample is printed and skipped; the job ends with *[Batch Segmentation] Completed N of M …*.

| Control | Behaviour |
| :--- | :--- |
| Project Directory button | Shows and switches the active project directory. |
| Include Previously Segmented Images | Checked by default: also lists images with a cells or rings file. |
| Manually Select Files To Process | Shows the list (5 rows) for a selection; otherwise all listed images are processed. |
| Reverse Selection | Inverts the selection. |
| Cell Segmentation / Ring Segmentation + model dropdowns | As in 3A, with **Use decay analysis** and its model under the cells row. |
| Run Segmentation | Starts the batch job with overall progress. |

### Batch Measure & Update (9B)

`_measurements/_batch_sample_measurements.py::BatchSampleMeasurementsWidget`; per-sample logic in `_measurements/_batch_operations.py` (`measure_samples`, `BatchMeasurer`).

- **Discovery** (`find_samples`): files ending in `.cells.png` or `.rings.svg`, grouped by sample; samples with only cells or only rings are listed.
- **Run**: `config` is built from the `measurements.*` settings plus `cwt_visualization.sample_interval`; `Job("Batch measuring", measure_samples)` runs. Per sample: `Sample.read`; if a box is checked, `_operations.measure` and `record_measurement` (as 9A); then **always** `save_sample`. With both boxes unchecked, the sample is not measured, but Save still redraws the overview images that need it (and writes the metadata if the draw found a reference series).
- **Skips and failures**: *Measure Cells* without a cells file → *Measurement skipped (no cells file)* (likewise for rings); the sample is still saved. A missing `spatial_resolution` raises an error for that sample; the batch continues. On cancel, finished samples are already saved.
- **Files**: `<sample>.cells_data.csv` and `<sample>.cwt.json` (Measure Cells; plus the cleaned `<sample>.cells.png` when measuring changed it); `<sample>.rings_data.csv` (Measure Rings; `<sample>.rings.svg` is not rewritten); `<sample>.annotated.jpg` and `<sample>.xdated_series.jpg` when missing or out of date; `<sample>.metadata.json` with measurement timestamps and parameters, the reference series found and the records. The log lists what was measured and saved per sample.
- **Crossdating plot**: drawn from the measured rings table against the stored reference series or the best name match; see [Crossdating Internals](crossdating_internals.md#exported-crossdating-plot).
- The sample list is one `Select` widget that is refilled rather than rebuilt (a code comment notes a crash when the old list was garbage-collected in a worker thread).

| Control | Behaviour |
| :--- | :--- |
| Project Directory button | Shows and switches the active project directory. |
| Manually Select Files To Process | Shows the list (5 rows) for a selection; otherwise all listed samples are processed. |
| Reverse Selection | Inverts the selection. |
| Measure Cells / Measure Rings | Both checked by default. |
| Sync from metadata | Always on (disabled): each sample is saved as Save saves it. |
| Check Settings | `SettingsWidget.open_floating(viewer, section_name="measurements")`. |
| Measure & Update | Starts the batch job with a progress bar. |
