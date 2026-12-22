# Manual Editing

Use the **Manual Editing** group to work through one sample at a time: load it, detect cells and rings, correct the results, measure cells and rings, and save. Set the project directory with [0 – Define Project Directory](widgets.md#0-define-project-directory) before loading a sample. For implementation notes, see [Developer Documentation → Widgets & Groups](../developer/widgets_and_groups.md).

![Manual Editing group in the napari sidebar](../assets/user_guide/00_manual_editing_group_sidebar.png)

## 2/4 - Load Image(s)

Open a prepared sample and its existing cell and ring results.

![Samples Loading Widget](../assets/user_guide/02_samples_loading_widget.png)

**What to do**

1. Select the sample in the available images list.
2. Click **Load Selected Image**, or double-click the sample in the list.

**Controls**

- **Project Directory**: choose a different project folder.
- **Available Images**: select the prepared sample to work on.
- **Load Selected Image**: open the selected sample.
- **Progress bar**: shows loading progress.

**What you get**

The selected image opens with any available cell and ring results. Only one anatomical image is open at a time. If you load another image while the current one has unsaved changes, choose whether to save, discard or cancel; cancel leaves the current anatomical image open.

Technical details: [Developer Documentation → Loading a sample](../developer/widgets_and_groups.md#loading-a-sample).

## 3A - Detect Cells & Rings (Individual Image)

Run automatic detection on the open image. Cell and ring detection can be run together or separately.

![Single Sample Segmentation Widget](../assets/user_guide/03a_single_segmentation_widget.png)

**What to do**

1. Select **Cell Segmentation**, **Ring Segmentation**, or both, and choose the model for each selected task.
2. Optionally select **Use decay analysis** when detecting cells.
3. Click **Run Segmentation** and inspect the results.

The cell, ring and decay options each have their own model selector. At least one of cell or ring detection must be selected to run segmentation.

Models are downloaded automatically if they are not already available. See [Segmentation Models](../reference/segmentation_models.md) for what the models detect and their scientific references.

**What you get**

Cell and/or ring results appear on the open sample. They are not written to disk until you use **8 – Save cells & rings editing**. If detection replaces existing results, their measurements are out of date and should be measured again.

Technical details: [Developer Documentation → Single-sample detection](../developer/widgets_and_groups.md#single-sample-detection).

## 5 - Edit Cells

Correct cell lumen detections when the automatic results need adjustment.

=== "Vector mode"
    ![Cells editor in vector mode](../assets/user_guide/05_cells_layer_editor_vector_startup.png)

=== "Raster mode"
    ![Cells editor in raster mode](../assets/user_guide/05_cells_layer_editor_raster.png)

**What to do**

1. Choose **Raster** or **Vector** mode, then click **Edit Cells**.
2. Use the editing tools to paint, erase, add or remove cell shapes as needed. Hover over a tool to see its name and shortcut.
3. Click **Apply Cell Changes** to keep the edits in the open sample, or **Cancel Cell Changes** to discard them.

**What you get**

Applied edits update the cell results in the open sample. The existing cell measurements are out of date after the cell results change; measure again, then save.

For keyboard controls, see the [Shortcuts Reference](../reference/shortcuts.md).

!!! warning "Vector editing"
    Vector editing simplifies cell and ring outlines when editing starts, which may slightly change the saved geometry and measurements.

Technical details: [Developer Documentation → Cell editing](../developer/widgets_and_groups.md#cell-editing).

## 6 - Edit Rings

Correct annual ring boundaries and the calendar year assigned to the outermost complete ring.

![Rings editor in vector mode](../assets/user_guide/06_rings_layer_editor_vector.png)

**What to do**

1. If needed, enter the year of the outermost complete ring in **Last Complete Ring Year** and click **Update Year**.
2. Use **Perform Visual Crossdating** before editing if you need to check the dating against reference series.
3. Click **Edit Ring Boundaries**, then use the tools to adjust, add or remove boundary vertices. Hover over a tool to see its name and shortcut.
4. Click **Apply Ring Changes** to keep the edits in the open sample, or **Cancel Ring Changes** to discard them.

The year control accepts calendar years from **`-100,000`** to **`9,999`**.

**Missing ring** (a year in which no cells were formed): copy and paste an existing boundary and leave the copy exactly on top of the original. This adds a ring of zero width, so every calendar year stays in the ring series. For example, the series stays complete for cross-dating.

**Wedging or incomplete ring**: copy a boundary that shares the common contour, remove the divergent vertices with the lasso, and extend the boundary by tracing the trajectory.

**Boundaries not reaching the image edges**: if a drawn or edited boundary stops short of the left or right image edge, it is extended to that edge with a straight horizontal line when you click **Apply Ring Changes**. To follow the actual ring, place the outermost vertices as close to both image edges as you can.

**What you get**

Applied boundary edits update the ring boundaries and year labels in the open image; existing measurements then become out of date, so measure again before saving. Changing only the year of the outermost complete ring renumbers the rings rather than requiring new measurements. For details of the visual check, see [7 – Visual Cross-Dating](widgets.md#7-visual-cross-dating).

For keyboard controls, see the [Shortcuts Reference](../reference/shortcuts.md).

Technical details: [Developer Documentation → Ring editing](../developer/widgets_and_groups.md#ring-editing).

## 9A - Measure Cells & Rings (Individual Image)

Calculate anatomical and ring-level measurements for the open sample.

=== "Measurement controls"
    ![Single Sample Measurements Widget](../assets/user_guide/09a_single_measurements_widget.png)

=== "CWT quality control"
    ![CWT quality-control overlay](../assets/user_guide/09a_cwt_qa_overlay.png)

**What to do**

1. Select **Measure Cells**, **Measure Rings**, or both. The corresponding cell or ring results must be available.
2. Optionally click **Check Settings** to review the measurement parameters.
3. Click **Measure**.

**What you get**

The results include cell-level measurements, ring-level summaries and, when CWT visualization is enabled, a cell-wall-thickness quality-control view when cell measurement is selected. They remain with the open sample until you save. For variable definitions and methods, see [cell-level outputs](../reference/technical_reference.md#cell-level-output-cells_datacsv), [ring-level outputs](../reference/technical_reference.md#ring-level-output-rings_datacsv) and [CWT quality control](../reference/technical_reference.md#cell-wall-thickness-cwt-quality-control-filtering).

For guidance on opening measurement tables in spreadsheet software, see [CSV Table Formatting & Regional Settings](../reference/technical_reference.md#csv-table-formatting-regional-settings).

Technical details: [Developer Documentation → Single-sample measurement](../developer/widgets_and_groups.md#single-sample-measurement).

## 8 - Save Cells & Rings Editing

The **Save** footer is always visible at the bottom of the Manual Editing group. Use it to write the open image's pending changes and update the overview images when needed.

![Samples Saving Widget](../assets/user_guide/08_samples_saving_widget.png)

| Light | Meaning | What to do |
| :--- | :--- | :--- |
| Green | The file is up to date. | No action is needed. |
| Yellow | The file has changes to save or an overview that can be redrawn. | Click **Save**. |
| Red | The result is out of date; saving alone will not update it. | Hover for the reason, then repeat the relevant detection or measurement step. |
| Gray ✕ | No file is present or applicable. | No action is needed unless you still need to create that result. |

The lights cover the current image, metadata on the current image and analysis, CWT circles, cell results and table, annotated image, ring results and table, and reference plot. Hover over a light to see which file it represents and why it has that status. Saving writes pending cell and ring results, measurements and sample information, and redraws the annotated image or reference plot when needed. For the file formats, see the [Technical Reference](../reference/technical_reference.md#file-formats).

Technical details: [Developer Documentation → Save footer and file lights](../developer/widgets_and_groups.md#save-footer-and-file-lights).