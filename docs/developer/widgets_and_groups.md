# Widgets & Groups

This page explains how the widget groups are assembled, how the widgets inside the Manual Editing group exchange data with the open anatomical image, and how the project directory and the Batch Operations widgets work. It describes the current behaviour of the code; planned changes are marked as such. Practical workflows are documented in [Project Directory](../user_guide/project_directory.md), [Manual Editing](../user_guide/manual_editing.md), [Batch Operations](../user_guide/batch_operations.md) and the [User Guide overview](../user_guide/widgets.md). The scientific method (variables, formulas, filters) is documented only in the Reference ([Output Variables](../reference/output_variables.md), [Measurement Methods](../reference/measurement_methods.md)). Visual crossdating (7) is documented in [Crossdating Internals](crossdating_internals.md).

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

- **Raster mode** copies the current cell mask into a temporary `Cells Modification` labels layer and paints directly on that copy, without geometric approximation.
- **Vector mode** converts the cell mask to editable polygons using `vectorization.cells_tolerance`, then edits the polygon layer. The tolerance simplifies contours before editing.

During editing, ring, ring-year and CWT visualization layers are hidden; their prior visibility is restored when the session ends. Both modes provide a 50-edit undo history: vector history snapshots shape coordinates and types, while raster history uses napari's label-paint history. Display colors, line widths and simplification tolerances come from Settings.

**Applying or cancelling changes**

**Cancel Cell Changes** removes the temporary layer without changing the sample. **Apply Cell Changes** ends editing, rasterizes the edited polygons when needed, fills holes inside cells, updates the sample's cell mask, restores layer visibility, and marks measurements and CWT circles out of date. In vector mode, all polygons—including unedited ones—are rasterized into the new cell mask; a tolerance greater than zero can therefore change saved geometry and measurements beyond the directly edited outlines. Applying does not write files; see [Manual Editing](../user_guide/manual_editing.md#5-edit-cells) for the user-facing Save outcome and the [Shortcuts Reference](../reference/shortcuts.md) for editing controls.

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

`SamplesSavingWidget` listens for changes to the open sample and shows lights for its files. Hovering over a light shows the file name and status detail; the Save button starts the shared save operation when a file needs saving. The lights represent Input Image, Metadata, CWT Circles; Cells Image, Cells Data, Annotated Image; Rings Image, Rings Data, and xDating Plot.

For the user-facing meaning of each light and what to do, see [Manual Editing → Save](../user_guide/manual_editing.md#8-save-cells-rings-editing). The status rules, file-writing behavior, and unsaved-change handling are documented in [Saving & Traceability](saving_and_traceability.md).

## Batch Operations Group

The batch widgets run the same processing operations as the single-image widgets, but on project files rather than the open image. Each sample is read with `Sample.read`, changed in memory, and saved with `save_sample` (see [Saving & Traceability](saving_and_traceability.md#save)). Jobs use the shared job runner and show progress. For practical instructions and user-visible outcomes, see the [Batch Operations User Guide](../user_guide/batch_operations.md).

**Project file notifications**: `_utils/_project_files_events.py` provides `notify_project_files_changed` and `add_project_files_listener`. Widgets 1, 3B and the legacy conversion send notifications; 3B and 9B rescan their file lists for the same directory (`is_same_directory`) and keep the manual selection. This is not file-system watching: files added or changed outside ROXAS AI appear only after the list is refreshed (for example, by changing the project directory); the user-facing refresh guidance is in the [Batch Operations User Guide](../user_guide/batch_operations.md).

### Prepare Project Images (1)

`_preparation/_preparation_widget.py::PreparationWidget`; logic in `_preparation/_operations.py`; metadata dialog `_preparation/_metadata_dialog.py::MetadataDialog`; crossdating import in `_preparation/_crossdating_handler.py` (see [Crossdating Internals](crossdating_internals.md#importing-crossdating-files-widget-1)). Practical steps and the effect of cancelling are in [Prepare Project Images](../user_guide/batch_operations.md#1-prepare-project-images-for-analysis).

- **Discovery** (`discover_files` job): recursively searches for every extension in `IMAGE_EXTENSIONS` (`.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.png`, `.tif`, `.tiff`, `.bmp`, `.dib`, `.jp2`), in lower and upper case, then de-duplicates and sorts the results.
- **Exclusions**: `is_roxas_ai_output_file` skips ROXAS AI outputs ending, case-insensitively, in `.cells.png`, `.annotated.jpg` or `.xdated_series.jpg`. `ROXAS_CLASSIC_OUTPUT_SUFFIXES` skips ROXAS Classic outputs, case-sensitively: `_annotated.jpg`, `_annotated_cells.jpg`, `_annotated_twin.jpg`, `_ReferenceSeries.gif`, `_ReferenceSeries.jpg`, `_ReferenceSeriesLong.jpg` and `_Preview.jpg`. With *Process already processed files* unchecked, files already containing `.rxs` are skipped.
- **Image information**: one `MetadataDialog` per file is shown on the GUI thread. It captures spatial resolution, sample type, measurement geometry and outermost complete year. *Apply to all remaining samples* reuses the answers for later images while keeping each image's own name.
- **Preparation job** (`prepare_files`, cancellable between files): `extract_image_metadata` reads image size, DPI and EXIF data; `save_metadata` merges and writes `<sample>.metadata.json` (setting `reference_series` to `NA` if missing); then the scan is renamed to `<sample>.rxs.<ext>` with its original extension case. A scan already containing `.rxs` is not renamed.
- **Safe rename** (`safe_rename_or_copy_delete`): creates the target folder, replaces an existing target, handles case-only renames on case-insensitive file systems via a temporary name, and falls back to copy + delete across devices (`EXDEV`). A rename failure is only printed; the metadata has already been written. With a ROXAS Classic import, the original scan is copied instead of moved.
- **ROXAS Classic import**: cells are read from `<image>_Vessels.scl` (`load_cells_from_roxas_scl`, which removes cells touching the border); rings are read from `<image>_RingTraces.txt` together with `<image>.cal` and `<image>_ROXAS_Settings.txt` (`_utils/_ringtraces_utils.py::ring_labels_from_roxas`); the outermost year comes from `<image>_Output_Rings.txt`. Missing files are skipped with a console message. `record_files` records imported files after the scan has its final name so they show as saved.

### Batch Detect Cells & Rings (3B)

`_segmentation/_batch_sample_segmentation.py::BatchSampleSegmentationWidget`. User steps and outcomes are in [Batch Detect Cells & Rings](../user_guide/batch_operations.md#3b-batch-detect-cells-rings).

- **Discovery**: `**/*.rxs.*`, excluding cells and rings files; with *Include Previously Segmented Images* unchecked, scans whose sample already has a cells or rings file are skipped. The file selector displays five rows.
- **Run**: the selected model files are checked (`ensure_file`), then `Job("Batch segmentation", segment_samples)` runs. `segment_samples` loads the models once (`Segmenter`); per scan: `Sample.read`, `segmenter.segment`, `apply_segmentation` (models and dates, outermost year, cells and rings, `built_from` the scan) and `save_sample`. These are the same functions as 3A followed by Save.
- `save_sample` writes changed results and refreshes overview images when needed. Existing measurements are retained and become out of date when their source results change; see the user-facing [outputs and outcomes](../user_guide/batch_operations.md#3b-batch-detect-cells-rings).
- A failing sample is printed and skipped; the job ends with *[Batch Segmentation] Completed N of M …*.

### Batch Measure & Update (9B)

`_measurements/_batch_sample_measurements.py::BatchSampleMeasurementsWidget`; per-sample logic in `_measurements/_batch_operations.py` (`measure_samples`, `BatchMeasurer`). User steps and outcomes are in [Batch Measure & Update](../user_guide/batch_operations.md#9b-batch-measure-update).

- **Discovery** (`find_samples`): files ending in `.cells.png` or `.rings.svg`, grouped by sample; samples with only cells or only rings are listed. The file selector displays five rows.
- **Run**: `config` is built from the `measurements.*` settings plus `cwt_visualization.sample_interval`; `Job("Batch measuring", measure_samples)` runs. Per sample: `Sample.read`; if a box is checked, `_operations.measure` and `record_measurement` (as 9A); then `save_sample` always runs.
- **No measurements selected**: the sample is not measured, but `save_sample` still runs. It can redraw overview images that need updating and write metadata when drawing finds a reference series.
- **Skips and failures**: *Measure Cells* without a cells file logs *Measurement skipped (no cells file)* (and likewise for rings); the sample is still saved. A missing `spatial_resolution` raises an error for that sample, but the batch continues. On cancel, finished samples are already saved. The log lists what was measured and saved per sample.
- **Records**: `<sample>.metadata.json` receives measurement timestamps, parameters, the reference series found and traceability records. Measurement file outputs are listed in the [User Guide](../user_guide/batch_operations.md#9b-batch-measure-update).
- **Settings control**: **Check Settings** opens `SettingsWidget.open_floating(viewer, section_name="measurements")`.
- **Crossdating plot**: drawn from the measured rings table against the stored reference series or the best name match; see [Crossdating Internals](crossdating_internals.md#exported-crossdating-plot).
- The sample list is one `Select` widget that is refilled rather than rebuilt (a code comment notes a crash when the old list was garbage-collected in a worker thread).
