# 7 - Visual Crossdating

Use **Visual Crossdating** to compare the tree-ring width (TRW) series of an image with reference series, and to check or correct the calendar dating of its rings. For implementation notes, see [In Depth → Crossdating Internals](../developer/crossdating_internals.md).

You need:

1. a **crossdating file** with reference series (`*.xdating.txt`), prepared once per project (see [Preparing Crossdating Files](#preparing-crossdating-files));
2. an image open in the [Manual Editing](manual_editing.md) group, with detected ring boundaries.

## Preparing Crossdating Files

Reference series are imported with **Start Processing Crossdating Files** in [1 - Prepare project images](batch_operations.md#1-prepare-project-images-for-analysis). The dialog lists the files in the project directory and its subfolders, and combines the selected files into one crossdating file with all widths in micrometres (µm).

![Screenshot: Crossdating Files Processing Dialog](../assets/user_guide/01_crossdating_processing_dialog.png)

*Figure 1: Crossdating files dialog.*

### Supported Formats

- **Tucson / decadal files (`.rwl`, `.tuc`)**: the standard decadal format of dendrochronology software (e.g. COFECHA, ARSTAN, TSAP-Win), space- or tab-separated. Each line holds the series name, the decade's start year and up to 10 ring widths; a series ends with `-9999`, `-999`, `9999` or `999`. Series names of up to 8 characters are read correctly, even when they touch the year.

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
    The format is recognized by the file extension. A Tucson file saved as `.txt` is read as a table and is not imported correctly.

### Units

Choose the unit of the input files in the dialog. All widths are converted to micrometres (µm):

| Unit option | Multiplier |
| :--- | :--- |
| `1 / 1 mm` | × 1000 |
| `1 / 10 mm` | × 100 |
| `1 / 100 mm` *(default)* | × 10 |
| `1 / 1000 mm` | × 1 |
| `divide values by 10` | × 0.1 |

### Output File

- The result is saved in the project directory as `<prefix>.xdating.txt`, by default `rings_series.xdating.txt`. You can change the prefix, e.g. to name the file after a site or chronology (`TORN.PISY.xdating.txt`).
- It is a tab-separated table: a `YEAR` column with all years in ascending order, and one column per series in µm. Years a series does not cover are left empty.
- **Updating an existing file**: select the existing `.xdating.txt` file together with new files. The existing file is already in µm and is not rescaled; the unit option applies only to the new files. If the same series and year occur in both, the value from the new files is kept.

*Example output (`TORN.PISY.xdating.txt`, values in µm after × 10 from 1/100 mm):*

| YEAR | Series01 | Series02 |
| :--- | :--- | :--- |
| 2018 | 1420 | 1650 |
| 2019 | 1180 | 1300 |
| 2020 | 1550 | 1480 |

### Where to Put Crossdating Files

For each image, ROXAS AI looks for `*.xdating.txt` files in the image's folder and then in the folders above it. **The closest folder with a crossdating file wins**; files in folders further up are then not used.

- One file at the project root serves all images.
- A file in a subfolder (e.g. `<project>/SiteA/rings_series.xdating.txt`) is used instead for the images in that subfolder.
- Several files in the same folder are all offered in the **File** list.
- Any prefix is allowed, but the name must end exactly in `.xdating.txt`.

## Using Visual Crossdating

Open it with **Perform Visual Crossdating** in [6 - Edit Rings](manual_editing.md#6-edit-rings), or from **Plugins > ROXAS AI > 7 - Visual crossdating**.

=== "A: Standard View"
    ![Screenshot: Visual Crossdating Widget](../assets/user_guide/07_cross_dating_plotter_startup.png)

=== "B: Best Statistical Matches"
    ![Screenshot: Visual Crossdating Best Statistical Matches](../assets/user_guide/07_cross_dating_candidates.png)

*Figure 2: (A) the image (red) against the reference series (yellow) and the average of all series (white); (B) the best statistical matches.*

**What to do**

1. Check the **File** and **Series** selected as reference. The series whose name best matches the image name is listed first (e.g. `TORN105` for the image `TORN.PISY_105_4_1`). A series saved earlier for the image is selected again.
2. Compare the red image curve with the reference. The legend shows the image's years and its Pearson correlation ($r$) and Gleichläufigkeit (GLK) with the reference and the average.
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

- The three positions of the image with the highest Pearson correlation ($r$) of the raw ring widths are listed with their years and scores (e.g. `#1   1900–1980   r=0.642  ·  glk=72`). They are updated whenever the image or the reference changes.
- **Compare With**: search against the selected **Reference series** or the **Mean of all series** in the file.
- Click a match to shift the image there. The match the image is at is highlighted.
- The image may extend beyond either end of the reference, as long as at least $\max(5, \lceil \frac{2}{3} \cdot N_{\text{sample}} \rceil)$ of its years overlap with it. $r$ and GLK are computed over the overlapping years.

### Controls

- **File**: the crossdating files found for the image (hover for the full path).
- **Series**: the reference series of the file, best name matches first.
- **Compare With**: reference series or mean of all series for the best matches.
- **Best Statistical Matches**: the three best positions; click one to shift the image there.
- **Last Complete Ring Year**: the year of the outermost ring; enter a year to move the image there.
- **Apply Year**: accepts the new dating.
- **Apply & Close**: accepts the new dating and closes the window.

### What You Get

**Apply Year** sets the image's outermost complete year and its reference series, and updates the ring years shown in the viewer. Nothing is written to disk yet: the image has unsaved changes. **Save** then writes the year and reference series to `<sample>.metadata.json`, renumbers the years in the measurement tables, and redraws the annotated image and the crossdating plot. Where the crossdating file is located is not stored, so the project folder can be moved.

## The Exported Crossdating Plot

When an image is saved (with **Save**, 3B or 9B), ROXAS AI draws `<sample>.xdated_series.jpg`: the image's ring widths against its reference series and the average, for your records.

![Screenshot: Exported Crossdating Plot](../assets/user_guide/07_cross_dating_reference_series.jpg)

*Figure 3: Crossdating plot `<sample>.xdated_series.jpg`.*

- It needs measured rings (a rings table) and a crossdating file; otherwise it is not drawn.
- It uses the reference series saved for the image. If none is saved, it uses the first series whose name is contained in the image name, and saves that series for the image. Unlike the best statistical matches in the window, this choice uses the names only.
- It shows the whole image with 10 years on either side, so rings outside the reference stay visible. The legend shows the image's full year span and the $r$ and GLK values.
- It is redrawn whenever the rings, the outermost year, the reference series or the crossdating files change.
