# File Formats

This page documents exact file encodings, viewer layer types, and the full `<sample>.metadata.json` schema. It describes the current behavior of the code. For the user-facing file and layer inventory, see [Files & Folders](../reference/files_and_folders.md); save processing and file-status rules are in [Saving & Traceability](saving_and_traceability.md). Measured variables are defined in [Output Variables](../reference/output_variables.md) and [Measurement Methods](../reference/measurement_methods.md).

## Naming

Each sample file uses its **stem** (its path within the project, e.g. `SiteA/sample_01`) followed by a fixed, non-configurable suffix (`_workspace/file_names.py`). Here, `<sample>` stands for the stem. The user-facing list of names is in [Files & Folders](../reference/files_and_folders.md).

### Write Lifecycle

- **1 – Prepare** renames or copies the original scan to `<sample>.rxs<image ext>` and writes `<sample>.metadata.json`. Importing crossdating files writes `<prefix>.xdating.txt` in the project folder.
- **Save** writes changed cell and ring results after single-image detection (3A) and editing (5/6), and measurement tables and CWT data after 9A. It updates metadata and redraws overview images when needed.
- **3B** writes batch cell and ring results; **9B** writes batch measurements and CWT data. Both update metadata and overview images when needed.
- **Legacy Project Conversion** updates files from older layouts; see [Legacy Project Conversion](legacy_conversion.md).

For exact inputs, file states and refresh triggers, see [Saving & Traceability](saving_and_traceability.md).

Supported input image formats are listed in [Files & Folders](../reference/files_and_folders.md); they are defined by the `IMAGE_EXTENSIONS` constant.

## Image Orientation & Coordinates

Linear images are oriented with +/- horizontal rings and the bark side at the bottom. Layers, files and tables use row-major `(y, x)` pixel coordinates (origin `(0, 0)` at the top-left): the row `y` increases downward towards the bark, the column `x` from left to right.

## Files in Detail

### Spatial & Image Files

- **`<sample>.rxs.<ext>`**: the original high-resolution scan. ROXAS AI only reads it; its fingerprint covers the decoded pixels (see [Saving & Traceability](saving_and_traceability.md#file-states-and-lights)).
- **`<sample>.cells.png`**: the cells as a binary PNG, cells white (255) on black (0) (`_workspace/files/images.py::CellsFile`). Cell IDs are not stored: the `CID` in the cells table is assigned when measuring. On reading, pixels with the image's brightest value are cells; an image of a single value has no cells. Produced by the cell segmentation model ([Segmentation Models](../reference/segmentation_models.md)) or the cells editor.
- **`<sample>.rings.svg`**: the tree-ring boundaries found by the ring boundary model or drawn in the rings editor: one polyline per boundary (x = column, y = row, 3 decimals) in an SVG the size of the scan. The ring years are not stored here: they are counted back from `rings_outmost_complete_year` in the metadata.
- **`<sample>.annotated.jpg`**: the scan with ring boundaries and year labels overlaid, drawn with the **Annotated image** settings (cell opacity and fill colour, year label size, scale factor, JPEG quality). Refresh triggers are documented in [Saving & Traceability](saving_and_traceability.md#file-states-and-lights).
- **`<sample>.xdated_series.jpg`**: drawing requirements and plot details are documented in [Crossdating Internals](crossdating_internals.md#exported-crossdating-plot).

### Data & Metadata Files

- **`<sample>.metadata.json`**: sample information, imaging parameters, processing runs, measurement parameters and the file records; keys below.
- **`<sample>.cwt.json`**: see [CWT Circles Layer and File](#cwt-circles-layer-and-file) for the recorded fields and update behavior.
- **`<sample>.cells_data.csv`**: one row per cell.
- **`<sample>.rings_data.csv`**: one row per ring. Only measurement columns are written (`_workspace/files/_table_formats.py::format_rings_output_table`); the ring geometry (`RBXY`, `cells_above`, `enabled`) used internally while measuring is not part of the file, since the boundaries are kept in `.rings.svg`. Rings tables of older versions that still hold these columns lose them during conversion.

Both tables are written with `;` as delimiter, `.` as decimal separator and UTF-8 with BOM (`utf-8-sig`); missing values are blank. The columns are ordered and rounded as listed in `_table_formats.py`; the variables are defined in [Output Variables](../reference/output_variables.md).

### Crossdating Series

The reference-series file format and import/merge rules are documented in [Crossdating Internals](crossdating_internals.md#importing-crossdating-files-widget-1) and its [output format](crossdating_internals.md#output-file); file discovery is covered [there as well](crossdating_internals.md#finding-crossdating-files-for-a-sample).

## Viewer Layer Types

The visible layer names and their user-facing behavior are listed in [Files & Folders](../reference/files_and_folders.md). ROXAS AI uses these viewer layer types:

| Viewer layer type | ROXAS AI use |
| :--- | :--- |
| `Image` | The original scan. |
| `Labels` | Cell mask and ring zones. |
| `Points` | The `Rings Years` text overlay. |
| `Shapes` | CWT circles and the temporary `Rings Modification` layer used while editing ring boundaries. |

At runtime, viewer layers display data held by the in-memory sample; they are not the source used to save that data. ROXAS AI identifies its layers by their role, not their displayed name. For layer removal and Save behavior, see [Saving & Traceability](saving_and_traceability.md#unsaved-changes-and-layer-removal).

### CWT Circles Layer and File

- **Data file (`<sample>.cwt.json`)**: measurement (9A or 9B) records each sampled cell's circle coordinates, sector, wall thickness, inclusion/exclusion status, and filter reason. The JSON uses floats rounded to 2 decimals and an indent of 2. 9A keeps the data with the open image until Save (8); 9B writes the file directly.
- **Layer (`<sample>.cwt_circles`)**: drawn for sampled cells (every 25th by default, controlled by `cwt_visualization.sample_interval` during measurement). Its visible colors and tooltips are described in [Files & Folders](../reference/files_and_folders.md#layers-in-roxas-ai).
- **Loading and editing**: when a sample is loaded (2/4), the layer is added if the file exists and `cwt_visualization.enabled` is `true`. It is hidden during cell editing (5) and ring editing (6), then restored when editing ends.
- **Updating**: measuring again (9A) recalculates the data and refreshes the layer; Save writes `<sample>.cwt.json`. If cells change, the existing circles remain and their file is marked out of date until measured again.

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
