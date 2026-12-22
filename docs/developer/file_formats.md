# File Formats

This page records the files ROXAS AI keeps for each sample, how each is encoded, the napari layers that show them, and every key of `<sample>.metadata.json`. It is the complete version: it repeats the user-level list in [Files & Folders](../reference/files_and_folders.md) and adds the format details. It describes the current behaviour of the code. How the files are written and how their records (`built_from`, `written`, `files_version`) decide the file lights is described in [Saving & Traceability](saving_and_traceability.md); what the measured variables mean is documented once, in [Output Variables](../reference/output_variables.md) and [Measurement Methods](../reference/measurement_methods.md).

## Naming

Each file of a sample is its **stem** (its path within the project, e.g. `SiteA/sample_01`) followed by a fixed suffix (`_workspace/file_names.py`). The names are not configurable. In this documentation `<sample>` stands for the stem.

| File | Suffix | Written by |
| :--- | :--- | :--- |
| Input image (RXS) | `.rxs<image ext>` | 1 – Prepare (renamed or copied); never written afterwards |
| Metadata | `.metadata.json` | 1 – Prepare; Save; conversion |
| Cells | `.cells.png` | Save (after 3A or 5); 3B |
| Rings | `.rings.svg` | Save (after 3A or 6); 3B |
| Cells table | `.cells_data.csv` | Save (after 9A); 9B |
| Rings table | `.rings_data.csv` | Save (after 9A); 9B |
| CWT circles | `.cwt.json` | Save (after 9A); 9B |
| Annotated image | `.annotated.jpg` | Save; 3B; 9B (redrawn when out of date) |
| Crossdating plot | `.xdated_series.jpg` | Save; 3B; 9B (redrawn when out of date) |
| Crossdating series | `<prefix>.xdating.txt` (default `rings_series.xdating.txt`), per project or folder, not per sample | 1 – Prepare (crossdating import) |

Supported input image formats (`IMAGE_EXTENSIONS`): **JPG** (`.jpg`, `.jpeg`, `.jpe`, `.jfif`), **PNG**, **TIFF** (`.tif`, `.tiff`), **BMP** (`.bmp`, `.dib`), **JP2**. Files of older versions with other names are renamed by the [Legacy Project Conversion](legacy_conversion.md).

## Image Orientation & Coordinates

Linear images are oriented with +/- horizontal rings and the bark side at the bottom. Layers, files and tables use row-major `(y, x)` pixel coordinates (origin `(0, 0)` at the top-left): the row `y` increases downward towards the bark, the column `x` from left to right.

## Files in Detail

### Spatial & Image Files

- **`<sample>.rxs.<ext>`**: the original high-resolution scan. ROXAS AI only reads it (its fingerprint covers the decoded pixels).
- **`<sample>.cells.png`**: the cells as a binary PNG, cells white (255) on black (0) (`_workspace/files/images.py::CellsFile`). Cell IDs are not stored: the `CID` in the cells table is assigned when measuring. On reading, pixels with the image's brightest value are cells; an image of a single value has no cells. Produced by the cell segmentation model ([Segmentation Models](../reference/segmentation_models.md)) or the cells editor.
- **`<sample>.rings.svg`**: the tree-ring boundaries found by the ring boundary model or drawn in the rings editor: one polyline per boundary (x = column, y = row, 3 decimals) in an SVG the size of the scan. The ring years are not stored here: they are counted back from `rings_outmost_complete_year` in the metadata.
- **`<sample>.annotated.jpg`**: the scan with ring boundaries and year labels overlaid, drawn with the **Annotated image** settings (cell opacity and fill colour, year label size, scale factor, JPEG quality). Redrawn when an image whose scan, cells, rings or outermost year changed is saved (8), and by 3B/9B.
- **`<sample>.xdated_series.jpg`**: the crossdating plot: the sample's ring widths, as dated, against its reference series (needs rings and a crossdating file). Redrawn on Save (8) and by 9B when the rings, the outermost year, the reference series, the spatial resolution or the crossdating files changed. Size and drawing: [Crossdating Internals](crossdating_internals.md#exported-crossdating-plot).

### Data & Metadata Files

- **`<sample>.metadata.json`**: sample information, imaging parameters, processing runs, measurement parameters and the file records; keys below.
- **`<sample>.cwt.json`**: the cell wall thickness quality-assurance circles: centroid coordinates, sector, thickness, inclusion/exclusion status and filter reason for sampled cells. JSON with floats rounded to 2 decimals, indent 2.
- **`<sample>.cells_data.csv`**: one row per cell.
- **`<sample>.rings_data.csv`**: one row per ring. Only measurement columns are written (`_workspace/files/_table_formats.py::format_rings_output_table`); the ring geometry (`RBXY`, `cells_above`, `enabled`) used internally while measuring is not part of the file, since the boundaries are kept in `.rings.svg`. Rings tables of older versions that still hold these columns lose them during conversion.

Both tables are written with `;` as delimiter, `.` as decimal separator and UTF-8 with BOM (`utf-8-sig`); missing values are blank. The columns are ordered and rounded as listed in `_table_formats.py`; the variables are defined in [Output Variables](../reference/output_variables.md).

### Crossdating Series

`<prefix>.xdating.txt` is a tab-separated table with the years (`YEAR`) as rows and one column per series, values in µm, missing values blank. Import, merge rules and how a sample finds its file: [Crossdating Internals](crossdating_internals.md).

## Napari Layers

When opening a sample or running segmentation, ROXAS AI creates these layers:

| Layer Name | Napari Layer Type | Description | Associated File |
| :--- | :--- | :--- | :--- |
| **`<sample>.rxs`** | `Image` | Raw high-resolution microsection scan displayed with spatial scale. | `<sample>.rxs.<ext>` |
| **`<sample>.cells`** | `Labels` | Segmented cell lumina (cells = 1), shown with a binary colormap. | `<sample>.cells.png` |
| **`<sample>.rings`** | `Labels` | Annual ring zones drawn from the ring boundaries. While editing (6), the boundaries are edited as polylines in a separate `Rings Modification` `Shapes` layer. | `<sample>.rings.svg` |
| **`Rings Years`** | `Points` | Persistent text overlay displaying calendar year numbers positioned at the lateral edges of each tree-ring boundary. Automatically updated upon nudging or year changes. | `<sample>.metadata.json` (the outermost year) |
| **`<sample>.cwt_circles`** | `Shapes` | Quality assurance overlay showing measured cell wall thickness circles (green = included, red = filtered/excluded) with interactive hover tooltips. | `<sample>.cwt.json` |

How these layers behave:

- **One image at a time**: the layers belong to the open image (opened through [2/4 - Load Image(s)](../user_guide/manual_editing.md#24-load-images) or **File > Open Sample**); loading another image replaces it, asking to save it if it has unsaved changes. napari's **File > Open** and drag-and-drop don't open ROXAS AI images.
- **Names are for display only**: ROXAS AI recognizes its layers by their kind, not their name, so renaming a layer changes nothing ([Saving & Traceability](saving_and_traceability.md#unsaved-changes-and-layer-removal)).
- **The sample's values live with the image, not in its layers**: the outermost year, the reference series, the spatial resolution and the other metadata are kept with the open image and saved to `<sample>.metadata.json`; the layers hold their data only.
- **View-only layers**: the scan, cells, rings, `Rings Years` and CWT circles can be selected (e.g. to change their opacity) but not painted or drawn on; cells and rings are edited in the editors (5 and 6).
- **The image holds its files, the layers show them**: opening an image reads all its files; the scan, cells and rings layers are views of what the image holds. Removing one of them hides it without changing the image (its file is still saved by **Save**); the image closes when its last layer goes, and only then asks about unsaved changes.
- **Saving**: [8 - Save Cells & Rings Editing](../user_guide/manual_editing.md#8-save-cells-rings-editing) saves the image. napari's **File > Save** saves a layer as napari does for any layer (with napari's own formats, wherever you choose); it does not save the sample.

### CWT Circles Layer and File

- **Data file (`<sample>.cwt.json`)**: measurement (9A or 9B) records the circle coordinates, wall thickness values, sector orientations, inclusion/exclusion status and filter exclusion reasons. 9A keeps them with the open image until it is saved (8); 9B writes `<sample>.cwt.json` directly.
- **Layer (`<sample>.cwt_circles`)**: drawn on sampled cells (default: every 25th cell, `cwt_visualization.sample_interval`, applied when measuring). Circles are colour-coded (green/lime for `included`, red for `excluded`).
- **Tooltips**: hovering over a circle shows `Cell ID`, `Sector` (Pith/Bark/Left/Right), `Thickness` (µm), `Status` and `Exclusion Reason`.
- **Automatic loading**: when a sample is loaded (2/4), the layer is added if `<sample>.cwt.json` exists and `cwt_visualization.enabled` is `true`.
- **Editor exclusion**: during cell editing (5) and ring editing (6), the layer is hidden to avoid visual clutter and accidental cross-layer edits, and restored when editing ends.
- **Synchronization**: measuring again (9A) recalculates the data and refreshes the layer; saving writes `<sample>.cwt.json`. After the cells change, the circles are kept and the file is marked out of date until measured again.

## Metadata Keys (`.metadata.json`)

### 1. Sample & Project Information
- **`sample_name`**: the unique identifier for the wood sample.
- **`sample_type`**: the type of wood (`conifer` or `angiosperm`; the `angiosperm` analysis is not implemented yet).
- **`meas_geometry`**: the measurement layout (`linear` or `circular`; the `circular` analysis is not implemented yet).
- **`rings_outmost_complete_year`**: the calendar year assigned to the most recent complete tree ring.
- **`reference_series`**: the crossdating reference series used (or `NA` if none).

### 2. Imaging & Spatial Metadata
- **`spatial_resolution`**: the conversion factor between pixels and micrometres, in px/µm. Required for all physical measurements.
- **`scan_size`**: the dimensions of the original image in pixels (height, width).
- **`scan_info`**: technical information about the image, including the detected **DPI**.
- **`scan_exif`**: metadata extracted from the image file (e.g. scanning software, capture date).

### 3. Processing & Traceability
- **`sw_version`**: the version of ROXAS AI used for the analysis.
- **`files_version`**: the version of ROXAS AI that last wrote the metadata file, written with every save. From `0.2.3` on, it tells that the sample's files have today's layout; samples without it (or with an older one) were written by an older version and are converted ([Legacy Project Conversion](legacy_conversion.md)).
- **`meas_by`**: the username or system identifier that ran the measurement.
- **`cells_segmentation_model`** & **`rings_segmentation_model`**: the model file names (`.pth` / `.pt`) used for detection.
- **`cells_decay_model`**: the decay model file name if **Use decay analysis** left out the cells touching decayed wood, `null` otherwise.
- **`meas_created_at`**: timestamp of when the measurement table was generated.
- **`built_from`**: for each file made from other data, the fingerprints (SHA-1) of what it was made from when it was made, by file name:
    - `cells`, `rings`: the scan, recorded by segmentation;
    - `cells_table`, `cwt`, `rings_table`: the cells, the rings, `spatial_resolution` and `sample_type`, recorded by measuring;
    - `annotated_image`: the scan, cells, rings and outermost year; `reference_plot`: the rings, outermost year, reference series, spatial resolution and the crossdating files (`crossdating`: the names and contents of the files found for the sample), recorded by Save when it draws them (also when it can't, e.g. without a crossdating file).

    When the image is opened or changes, the current fingerprints are compared with these: a difference marks the file out of date (red for data files, which are kept as they are until made again; yellow for overview images, which Save redraws). A file without a record (made before this key existed) is out of date: an overview image is redrawn on the next save, a data file is red until made again (older projects are converted first, which records them). Rings drawn from scratch in the rings editor are recorded as made from the scan. An overview image drawn without the cells or the rings is redrawn once the image has them.

    - The scan fingerprint covers its decoded pixels; the cells fingerprint which pixels are cells (the image size and the cell mask); the rings fingerprint the boundary points as `<sample>.rings.svg` stores them (3 decimals), not the ring years. The tables' and CWT's fingerprints cover their file bytes. All are therefore the same after saving and reopening; a change of the outermost year alone renumbers the tables instead.
    - The same fingerprints decide what Save writes: a file is written only when the image's content differs from what the file holds.
- **`written`**: for each file made from other data (`cells`, `rings`, the tables, `cwt`), its fingerprint as ROXAS AI last wrote it (recorded by Save and by the batch widgets). A file whose fingerprint differs from it was changed outside the plugin (e.g. replaced by hand) and is shown out of date (red); so is a file without a record, since it can't be known whether it was changed.
    - When both are measured, each table depends on the cells and the rings (cells per ring, the ring of each cell); measuring only the cells or only the rings records only that input.

The exact rules, including exceptions, are in [Saving & Traceability](saving_and_traceability.md#file-states-and-lights).

### 4. Analysis Parameters & Quality Control
Recorded when cells are measured; their meaning is described in [Measurement Methods](../reference/measurement_methods.md):

- **`cluster_dbl_cwt_threshold`**: distance threshold in µm for detecting vessel groupings in angiosperms.
- **`relwidth_cwt_integration`**: relative wall fraction used for thickness integration.
- **`lower_limit_cwt_iqr_multiplier`**, **`upper_limit_cwt_iqr_multiplier`**: multipliers for the lower and upper Tukey's fences.
- **`opposite_cwt_ratio_limit`**, **`opposite_cwt_percentile_exception`**: opposite wall ratio filter and its percentile exception.
- **`adjacent_cwt_ratio_limit`**: adjacent wall ratio filter.

The smoothing kernel size, the tangential angle and the CWT sample interval are not recorded ([Settings Schema](settings_schema.md)).
