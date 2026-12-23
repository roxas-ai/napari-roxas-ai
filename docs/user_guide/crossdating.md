# 7 - Visual Crossdating

Use **Visual Crossdating** to compare the ring-width pattern of an image with reference tree-ring records, and to check or correct the calendar years assigned to its rings. For implementation details, see [In Depth → Crossdating Internals](../developer/crossdating_internals.md).

You need:

1. a **crossdating file** (`*.xdating.txt`) containing reference ring-width records (see [Preparing Crossdating Files](#preparing-crossdating-files));
2. an image open in the [Manual Editing](manual_editing.md) group, with ring boundaries detected and [spatial resolution set](batch_operations.md#1-prepare-project-images-for-analysis).

## Preparing Crossdating Files

Use **Start Processing Crossdating Files** in [1 - Prepare Project Images](batch_operations.md#1-prepare-project-images-for-analysis) to import reference files. The window lists files in the project directory and its subfolders. ROXAS AI combines the selected files into one crossdating file and converts all widths to micrometres (µm).

![Screenshot: Crossdating reference file import window](../assets/user_guide/01_crossdating_processing_dialog.png)

*Figure 1: Crossdating reference file import window.*

### Supported Formats

- **Tucson / decadal files (`.rwl`, `.tuc`)**: a format used by tree-ring software such as COFECHA, ARSTAN and TSAP-Win. Files may use spaces or tabs between values. Each line gives a series name, the first year of a decade, and up to 10 ring widths. A series ends with `-9999`, `-999`, `9999` or `999`. Names up to 8 characters are read correctly, even when they touch the year.

    ```text
    Series01 2010   110  125  130  142  118  155   98  125  140  150
    Series01 2020   160  135  120 -9999
    ```

- **Tables (`.txt`)**: the first column holds the calendar year, the other columns one series each. Columns may be separated by tabs, commas or semicolons; a header row with the series names is optional.

    | YEAR | Series01 | Series02 |
    | :--- | :--- | :--- |
    | 2018 | 142 | 165 |
    | 2019 | 118 | 130 |
    | 2020 | 155 | 148 |

!!! warning "Keep the `.rwl` or `.tuc` extension"
    ROXAS AI identifies this format by the file extension. A Tucson file saved as `.txt` is treated as a table and will not import correctly.

### Units

Choose the unit used by the input files. ROXAS AI converts all widths to micrometres (µm):

| Unit option | Multiplier |
| :--- | :--- |
| `1 / 1 mm` | × 1000 |
| `1 / 10 mm` | × 100 |
| `1 / 100 mm` *(default)* | × 10 |
| `1 / 1000 mm` | × 1 |
| `divide values by 10` | × 0.1 |

### Output File

- ROXAS AI saves the combined file in the project directory. Its default name is `rings_series.xdating.txt`; you can change the part before `.xdating.txt`, for example to use a site or reference-series name (`TORN.PISY.xdating.txt`).
- It is a tab-separated table: a `YEAR` column with all years in ascending order, and one column per series in µm. Years a series does not cover are left empty.
- **Updating an existing file**: select the existing `.xdating.txt` file together with new files. Existing values are already in µm and are not rescaled; the unit option applies only to the new files. If the same series and year occur in both, the value from the new files is kept.

*Example output (`TORN.PISY.xdating.txt`, values in µm after × 10 from 1/100 mm):*

| YEAR | Series01 | Series02 |
| :--- | :--- | :--- |
| 2018 | 1420 | 1650 |
| 2019 | 1180 | 1300 |
| 2020 | 1550 | 1480 |

### Where to Put Crossdating Files

For each image, ROXAS AI looks for `*.xdating.txt` files in the image's folder, then checks the folders above it. **The closest folder with a crossdating file wins**; files in folders farther up are not used.

- One file at the project root serves all images.
- A file in a subfolder (e.g. `<project>/SiteA/rings_series.xdating.txt`) is used instead for the images in that subfolder.
- If several files are in the same folder, they are all offered in the **File** list, in path order; the first is selected by default.
- Any prefix is allowed, but the name must end exactly in `.xdating.txt`.

!!! warning "Use readable reference files"
    ROXAS AI lists files by their names and extensions; it does not check their contents when listing them. If a selected file cannot be read, ROXAS AI may fail to display its plot.

In Depth: [Import and merge mechanics](../developer/crossdating_internals.md#importing-crossdating-files-widget-1) and [file discovery](../developer/crossdating_internals.md#finding-crossdating-files-for-a-sample).

## Using Visual Crossdating

Open it with **Perform Visual Crossdating** in [6 - Edit Rings](manual_editing.md#6-edit-rings), or from **Plugins > ROXAS AI > 7 - Visual Crossdating**.

=== "A: Standard View"
    ![Screenshot: Visual Crossdating Widget](../assets/user_guide/07_cross_dating_plotter_startup.png)

=== "B: Best Statistical Matches"
    ![Screenshot: Visual Crossdating Best Statistical Matches](../assets/user_guide/07_cross_dating_candidates.png)

*Figure 2: (A) the image (red) against the reference series (yellow) and the average of all series (white); (B) the best statistical matches.*

**What to do**

1. Check the **File** and **Series** selected for comparison. ROXAS AI lists the series whose name most closely matches the image name first (for example, `TORN105` for `TORN.PISY_105_4_1`). If you previously saved a series for this image, it is selected again.
2. Compare the red image curve with the reference curve and the average of all series. The legend shows the image's years and two scores: Pearson correlation ($r$), which compares the widths, and Gleichläufigkeit (GLK), which shows how often year-to-year increases or decreases agree. A closer match is a useful clue, not proof of the correct dating; check the curves and surrounding years as well.
3. If the dating is wrong, shift the image: click one of the **Best Statistical Matches**, drag the curve, press the left/right arrow keys, or type the year in **Last Complete Ring Year**.
4. Click **Apply Year** (or **Apply & Close**) to accept the dating.
5. Save the image with [8 - Save](manual_editing.md#8-save-cells-rings-editing).

### The Interactive Crossdating Plot

The plot works like a video editor's timeline:

- **Detail view** (top): the selected years. It opens on the image with 10 years on either side; the first and last year of the image are marked in red. Scroll to zoom around the mouse pointer.
- **Timeline** (bottom): all years of the reference and the image. The highlighted window marks the years in the detail view; a red bar marks the image. Drag the window's edges to show more or fewer years, drag inside it to move it, click beside it to center it there, and double-click the timeline to center the view on the image again.
- **Width strip** (left): the range of ring widths (µm). The highlighted window marks the widths shown; a red bar marks those of the image. Drag the window to change it; double-click the strip to fit it to the data again.

### Shifting the Image

- **Drag** anywhere in the detail view: the image follows the mouse year by year, within the years shown.
- **Left/right arrow keys**: shift the image by one year, wherever the focus is in the window.
- **Last Complete Ring Year**: shows the year of the image's outermost ring at its current position. Type a year and press **Enter** to move the image there; its arrows shift it by one year. Years from **-100,000** to **9,999** are accepted.

### Best Statistical Matches

- The three positions with the highest Pearson correlation ($r$) between the image's ring widths and the selected comparison are listed with their years and scores (e.g. `#1   1900–1980   r=0.642  ·  glk=72`). They are updated whenever the image or reference changes. GLK is shown for comparison but does not determine the order; treat these positions as suggestions and check the curves before applying a year.
- **Compare With**: search against the selected **Reference series** or the **Mean of all series** in the file.
- Click a match to shift the image there. The match the image is at is highlighted.
- The image may extend beyond either end of the reference, but at least 5 years—or two-thirds of the image's years, whichever is greater—must overlap. The scores use only the overlapping years.

### Controls

- **File**: the crossdating files found for the image (hover for the full path).
- **Series**: the reference series of the file, best name matches first.
- **Compare With**: reference series or mean of all series for the best matches.
- **Best Statistical Matches**: the three best positions; click one to shift the image there.
- **Last Complete Ring Year**: the year of the outermost ring; enter a year to move the image there.
- **Apply Year**: accepts the new dating.
- **Apply & Close**: accepts the new dating and closes the window.

### What You Get

**Apply Year** sets the image's outermost complete year and selected reference series, and updates the ring years shown in ROXAS AI. This change is not saved to disk yet. **Save** writes the year and reference series to `<sample>.metadata.json`, updates the years in the measurement tables, and redraws the annotated image and crossdating plot. ROXAS AI does not store the crossdating file's location with the image, so you can move the project folder.

In Depth: [Matching calculations](../developer/crossdating_internals.md#best-statistical-matches) and [how a dating is applied](../developer/crossdating_internals.md#applying-a-dating).

## The Exported Crossdating Plot

When an image is saved (with **Save**, 3B or 9B), ROXAS AI creates `<sample>.xdated_series.jpg`, showing the image's ring widths, its reference series, and the average for your records.

![Screenshot: Exported Crossdating Plot](../assets/user_guide/07_cross_dating_reference_series.jpg)

*Figure 3: Crossdating plot `<sample>.xdated_series.jpg`.*

- It needs measured ring widths, the image's spatial resolution, and a crossdating file; otherwise ROXAS AI does not create it.
- It uses the reference series saved for the image. If none is saved, ROXAS AI uses the first series whose name appears in the image name, and saves that choice with the image. This is a name match, not a statistical match like the suggestions in the window.
- It shows the whole image with 10 years on either side, so rings outside the reference stay visible. The legend shows the image's full year span and the $r$ and GLK scores.
- It is redrawn whenever the rings, the outermost year, the reference series or the crossdating files change.

In Depth: [Exported plot mechanics](../developer/crossdating_internals.md#exported-crossdating-plot).
