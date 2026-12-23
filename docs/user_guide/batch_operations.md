# Batch Operations

Use the **Batch Operations** group (`Ctrl+Shift+B`) to prepare many project images, detect cells and rings, and measure them without opening each one. ROXAS AI works directly with files in the [project directory](project_directory.md); no image needs to be open. For implementation details, see [In Depth → Widgets & Groups](../developer/widgets_and_groups.md#batch-operations-group).

![Screenshot: Batch Operations Workflow Group](../assets/user_guide/00_batch_operations_group_sidebar.png)

A typical batch run is **1 → 3B → 9B**. Images can then be checked and corrected one at a time in the [Manual Editing](manual_editing.md) group.

## 1 - Prepare Project Images for Analysis

Get project images ready for ROXAS AI, and optionally import reference ring-width series for crossdating.

=== "A: Main Interface"
    ![Screenshot: Prepare Project Images Widget](../assets/user_guide/01_prepare_project_images_widget.png)

=== "B: Image Information"
    ![Screenshot: Image information window](../assets/user_guide/01_metadata_dialog.png)

=== "C: Import Reference Ring-width Files"
    ![Screenshot: Crossdating file import window](../assets/user_guide/01_crossdating_processing_dialog.png)

*Figure 1: (A) Prepare project images widget, (B) image information window, and (C) reference ring-width file import window.*

**What to do**

1. Check the project directory shown on the **Project Directory** button.
2. Optionally select **Manually select files to process** and pick the images.
3. Click **Start Processing Image Files**.
4. For each image, enter its information in the window: spatial resolution (how many pixels correspond to one micrometre), sample type (for example, `conifer`), measurement geometry (for example, `linear`), and the calendar year of the outermost complete ring. Select **Apply to all remaining samples** to reuse these answers for the other images.
5. Optionally click **Start Processing Crossdating Files** to import reference series (see [Preparing Crossdating Files](crossdating.md#preparing-crossdating-files)).

If you cancel while entering image information, no images are prepared when you cancel the first window. If you cancel a later window, images whose information you already entered are prepared; the remaining images are not.

Supported image formats: `.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.png`, `.tif`, `.tiff`, `.bmp`, `.dib`, `.jp2`. Images in subfolders are included. ROXAS AI output images (cell images, annotated images, and crossdating plots) and ROXAS Classic output images (for example, `_annotated.jpg`, `_ReferenceSeries.jpg`, and `_Preview.jpg`) are skipped automatically.

**Importing ROXAS Classic results**

If ROXAS Classic results are next to an image, the image information window offers to import them instead of running detection again:

- **Load Cells from ROXAS output**: imports the cells from `<image>_Vessels.scl`.
- **Load Rings from ROXAS output**: imports the ring boundaries from `<image>_RingTraces.txt` (together with `<image>.cal` and `<image>_ROXAS_Settings.txt`) and the outermost year from `<image>_Output_Rings.txt`.

ROXAS AI saves the imported results as `<sample>.cells.png` and `<sample>.rings.svg`. It keeps the original image and creates a prepared copy with a new name.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Process already processed files (with .rxs extension)**: checked by default; also lists images that were prepared before. Uncheck it to skip them.
- **Manually select files to process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Start Processing Image Files**: prepares the images, with a progress bar.
- **Start Processing Crossdating Files**: opens the dialog to import reference series for visual crossdating.

**What you get**

- The prepared scan is named `<sample>.rxs.<ext>` with its original extension.
- A `<sample>.metadata.json` file holds the sample information you entered and the image information (size, sample type, spatial resolution, etc.).
- The prepared images appear in the lists of 2/4, 3B and 9B.

## 3B - Batch Detect Cells & Rings

Run cell and ring detection on many images at once.

![Screenshot: Batch Image Segmentation Widget](../assets/user_guide/03b_batch_segmentation_widget.png)

*Figure 2: Batch detect cells & rings.*

**What to do**

1. Select **Cell Segmentation**, **Ring Segmentation** or both, and choose a model for each. Optionally select **Use decay analysis** and its model under the cells row, as in [3A](manual_editing.md#3a-detect-cells-rings-individual-image).
2. Optionally select **Manually Select Files To Process** and pick the images.
3. Click **Run Segmentation**.

ROXAS AI downloads each detection model the first time it is needed. See [Segmentation Models](../reference/segmentation_models.md) for what the models detect and their scientific references.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Include Previously Segmented Images**: checked by default; also lists images that already have cells or rings. Uncheck it to process only new images.
- **Manually Select Files To Process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Run Segmentation**: starts the detection, with a progress bar.

**What you get**

ROXAS AI saves these results for each image:

- `<sample>.cells.png` and/or `<sample>.rings.svg` with the detected cells and ring boundaries;
- `<sample>.metadata.json` with the models used, the date and the outermost complete year;
- the annotated image (`<sample>.annotated.jpg`) and the crossdating plot (`<sample>.xdated_series.jpg`), redrawn when needed.

ROXAS AI keeps existing measurements when it replaces cells or rings, but those measurements no longer match the results; measure again in 9B. If processing one image fails, ROXAS AI skips it and continues with the others.

## 9B - Batch Measure & Update

Measure cells and rings in many images, and refresh their annotated images and crossdating plots.

![Screenshot: Batch Image Measurements Widget](../assets/user_guide/09b_batch_measurements_widget.png)

*Figure 3: Batch measure & update.*

**What to do**

1. Select **Measure Cells**, **Measure Rings** or both (both are selected by default). Leave both unchecked to only update the annotated images and crossdating plots.
2. Optionally click **Check Settings** to review the measurement parameters (see [Settings → Measurement Method](settings.md#measurement-method)).
3. Optionally select **Manually Select Files To Process** and pick the images.
4. Click **Measure & Update**.

The list shows each image that has cell or ring results. It refreshes after steps 1 and 3B finish. ROXAS AI uses each image's saved spatial resolution (pixels per micrometre) and sample type for measurement. Files added or changed outside ROXAS AI do not appear in the list automatically; change the project directory to refresh it.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Manually Select Files To Process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Measure Cells**: measures the cells and their walls.
- **Measure Rings**: measures the rings.
- **Sync from metadata** (always on; cannot be changed): uses each image's saved spatial resolution and sample type and keeps those details with its results. ROXAS AI refreshes annotated images and crossdating plots when they need updating or are missing.
- **Check Settings**: opens the Settings window at the measurement parameters.
- **Measure & Update**: measures and saves the images one after another, with a progress bar.

**What you get**

- **Measure Cells**: `<sample>.cells_data.csv` and `<sample>.cwt.json` (and the cleaned `<sample>.cells.png` when measuring removed edge artefacts).
- **Measure Rings**: `<sample>.rings_data.csv`. The ring boundaries are not changed.
- The annotated image and crossdating plot, when they are missing or no longer match the results. A crossdating plot needs measured rings and a reference ring-width file; it uses the image's reference series, or the series whose name best matches the image name (see [7 – Visual Crossdating](crossdating.md#the-exported-crossdating-plot)).
- `<sample>.metadata.json` with the measurement date and parameters and the reference series used.
- The log lists, per image, what was measured and saved.

If an image is missing the cell or ring results needed for a selected measurement, ROXAS AI reports this and still saves the image. If no spatial resolution is recorded, ROXAS AI reports the problem and skips that image; it continues with the other images. If you cancel, images already processed remain saved.

For the variables in the tables, see [cell-level outputs](../reference/output_variables.md#cell-level-output-cells_datacsv) and [ring-level outputs](../reference/output_variables.md#ring-level-output-rings_datacsv).

??? tip "Opening measurement tables in Excel or other spreadsheet software"
    ROXAS AI separates values in measurement tables with semicolons and writes decimal numbers with a period. If your spreadsheet uses commas for decimal marks, numbers may display incorrectly. The [CSV Table Formatting & Regional Settings](../reference/output_variables.md#csv-table-formatting-regional-settings) guide explains how to open the tables correctly and, if you wish, set up Windows or Excel to open them when you double-click a file.

In Depth: [Widgets & Groups → Batch Operations group](../developer/widgets_and_groups.md#batch-operations-group) and [Saving & Traceability](../developer/saving_and_traceability.md).
