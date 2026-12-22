# Batch Operations

Use the **Batch Operations** group (`Ctrl+Shift+B`) to process many images of a project without opening them one by one: prepare the images, detect cells and rings, and measure them. The batch widgets work directly on the files in the [project directory](project_directory.md); nothing needs to be open in the viewer. For implementation notes, see [In Depth → Widgets & Groups](../developer/widgets_and_groups.md#batch-operations-group).

![Screenshot: Batch Operations Workflow Group](../assets/user_guide/00_batch_operations_group_sidebar.png)

A typical batch run is **1 → 3B → 9B**. Images can then be checked and corrected one at a time in the [Manual Editing](manual_editing.md) group.

## 1 - Prepare Project Images for Analysis

Prepare the anatomical images of a project for ROXAS AI, and optionally import reference ring-width series for crossdating.

=== "A: Main Interface"
    ![Screenshot: Prepare Project Images Widget](../assets/user_guide/01_prepare_project_images_widget.png)

=== "B: Metadata Configuration Dialog"
    ![Screenshot: Interactive Metadata Dialog](../assets/user_guide/01_metadata_dialog.png)

=== "C: Crossdating Files Processing Dialog"
    ![Screenshot: Crossdating Files Processing Dialog](../assets/user_guide/01_crossdating_processing_dialog.png)

*Figure 1: (A) Prepare project images widget, (B) metadata dialog, and (C) crossdating files dialog.*

**What to do**

1. Check the project directory shown on the **Project Directory** button.
2. Optionally select **Manually select files to process** and pick the images.
3. Click **Start Processing Image Files**.
4. For each image, enter the sample information in the metadata dialog: spatial resolution ($\text{px}/\mu\text{m}$), sample type (e.g. `conifer`), measurement geometry (`linear`) and the outermost complete calendar year. Select **Apply to all remaining samples** to use the same answers for all remaining images.
5. Optionally click **Start Processing Crossdating Files** to import reference series (see [Preparing Crossdating Files](crossdating.md#preparing-crossdating-files)).

Supported image formats: `.jpg`, `.jpeg`, `.jpe`, `.jfif`, `.png`, `.tif`, `.tiff`, `.bmp`, `.dib`, `.jp2`. Images in subfolders are included. Output images of ROXAS AI (cells images, annotated images, crossdating plots) and of ROXAS Classic (e.g. `_annotated.jpg`, `_ReferenceSeries.jpg`, `_Preview.jpg`) are left out automatically.

**Importing ROXAS Classic results**

If ROXAS Classic results exist next to an image, the metadata dialog offers to import them instead of running the detection again:

- **Load Cells from ROXAS output**: imports the cells from `<image>_Vessels.scl`.
- **Load Rings from ROXAS output**: imports the ring boundaries from `<image>_RingTraces.txt` (together with `<image>.cal` and `<image>_ROXAS_Settings.txt`) and the outermost year from `<image>_Output_Rings.txt`.

The imported results are stored as `<sample>.cells.png` and `<sample>.rings.svg`. With an import, the original image is kept and a renamed copy is created.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Process already processed files (with .rxs extension)**: checked by default; also lists images that were prepared before. Uncheck it to skip them.
- **Manually select files to process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Start Processing Image Files**: prepares the images, with a progress bar.
- **Start Processing Crossdating Files**: opens the dialog to import reference series for visual crossdating.

**What you get**

- Each image is renamed to `<sample>.rxs.<ext>` (it keeps its extension).
- A `<sample>.metadata.json` file holds the sample information you entered and the image information (size, sample type, spatial resolution, etc.).
- The prepared images appear in the lists of 2/4, 3B and 9B.

## 3B - Batch Detect Cells & Rings

Detect cells and ring boundaries in many images with the deep-learning models.

![Screenshot: Batch Image Segmentation Widget](../assets/user_guide/03b_batch_segmentation_widget.png)

*Figure 2: Batch detect cells & rings.*

**What to do**

1. Select **Cell Segmentation**, **Ring Segmentation** or both, and choose a model for each. Optionally select **Use decay analysis** and its model under the cells row, as in [3A](manual_editing.md#3a-detect-cells-rings-individual-image).
2. Optionally select **Manually Select Files To Process** and pick the images.
3. Click **Run Segmentation**.

Models are downloaded automatically the first time they are needed. See [Segmentation Models](../reference/segmentation_models.md) for what they detect and their scientific references.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Include Previously Segmented Images**: checked by default; also lists images that already have cells or rings. Uncheck it to process only new images.
- **Manually Select Files To Process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Run Segmentation**: starts the detection, with a progress bar.

**What you get**

Each image is saved as [8 - Save](manual_editing.md#8-save-cells-rings-editing) saves it:

- `<sample>.cells.png` and/or `<sample>.rings.svg` with the detected cells and ring boundaries;
- `<sample>.metadata.json` with the models used, the date and the outermost complete year;
- the annotated image (`<sample>.annotated.jpg`) and the crossdating plot (`<sample>.xdated_series.jpg`), redrawn when needed.

Existing measurements of replaced cells or rings are kept but are out of date until you measure again (9B). An image that fails is skipped; the others are processed.

## 9B - Batch Measure & Update

Measure the cells and rings of many images, and bring their overview images up to date.

![Screenshot: Batch Image Measurements Widget](../assets/user_guide/09b_batch_measurements_widget.png)

*Figure 3: Batch measure & update.*

**What to do**

1. Select **Measure Cells**, **Measure Rings** or both. Leave both unchecked to only update the annotated images and crossdating plots.
2. Optionally click **Check Settings** to review the measurement parameters (see [Settings → Measurement Method](settings.md#measurement-method)).
3. Optionally select **Manually Select Files To Process** and pick the images.
4. Click **Measure & Update**.

The list shows every image with cells or rings. It is updated after 1 and 3B finish. The spatial resolution and sample type are taken from each image's metadata.

**Controls**

- **Project Directory**: shows and changes the project folder.
- **Manually Select Files To Process**: shows the list of images to choose from; otherwise all listed images are processed.
- **Reverse Selection**: inverts the selection in the list.
- **Measure Cells**: measures the cells and their walls.
- **Measure Rings**: measures the rings.
- **Sync from metadata** (always on): each image is saved as **Save** saves it, so the annotated image and crossdating plot are redrawn when something they show changed (for example, the outermost year or the reference series edited in `<sample>.metadata.json`, or the crossdating files) or when they are missing.
- **Check Settings**: opens the Settings window at the measurement parameters.
- **Measure & Update**: measures and saves the images one after the other, with a progress bar.

**What you get**

- **Measure Cells**: `<sample>.cells_data.csv` and `<sample>.cwt.json` (and the cleaned `<sample>.cells.png` when measuring removed edge artefacts).
- **Measure Rings**: `<sample>.rings_data.csv`. The ring boundaries are not changed.
- The annotated image and the crossdating plot, when they are missing or out of date. The crossdating plot needs measured rings and a crossdating file; it uses the image's reference series, or else the series whose name best matches the image name (see [7 – Visual Crossdating](crossdating.md#the-exported-crossdating-plot)).
- `<sample>.metadata.json` with the measurement date and parameters and the reference series used.
- The log lists, per image, what was measured and saved.

An image without the needed cells or rings file is reported and still saved. An image without spatial resolution is reported and skipped. If you cancel, the images finished so far are already saved.

For the variables in the tables, see [cell-level outputs](../reference/technical_reference.md#cell-level-output-cells_datacsv) and [ring-level outputs](../reference/technical_reference.md#ring-level-output-rings_datacsv).

??? tip "Opening measurement CSVs in Microsoft Excel or spreadsheet software?"
    ROXAS AI exports measurement CSVs using a globally invariant scientific standard (semicolon delimiter with period decimal separator) for universal reproducibility. If you are opening files in spreadsheet software with comma-decimal settings (where numbers might otherwise display with thousands-grouping like `XXX.XXX.XXX`) or wish to permanently configure Windows/Excel for automatic double-click opening, see the step-by-step guide in [CSV Table Formatting & Regional Settings](../reference/technical_reference.md#csv-table-formatting-regional-settings).

In Depth: [Widgets & Groups → Batch Operations group](../developer/widgets_and_groups.md#batch-operations-group) and [Saving & Traceability](../developer/saving_and_traceability.md).
