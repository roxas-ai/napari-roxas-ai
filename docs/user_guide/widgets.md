# User Guide: Widgets & Tools

**ROXAS AI** provides tools for preparing, editing and measuring wood cross-section images in napari. Most work is organized into the **Manual Editing** and **Batch Operations** groups.

Widgets are available from the napari **Plugins > ROXAS AI** menu and are numbered in their typical workflow order. The numbered menu entries for group-member widgets are the groups' individual parts; for the intended workflows, use the groups.

---

## Launch ROXAS AI

To launch napari with the Manual Editing group ready, run:

```bash
napari-roxas
```

You can also launch the application with the standard `napari` command, then open a group from **Plugins > ROXAS AI**.

---

## Workflow Groups

Use **Manual Editing** to work on one sample at a time. Its workflow is **2/4 – Load image(s)**, **3A – Detect cells & rings**, **5 – Edit cells**, **6 – Edit rings**, and **9A – Measure cells & rings**; **8 – Save cells & rings editing** stays at the bottom of the group.

Use **Batch Operations** to prepare and process multiple samples with **1 – Prepare project images**, **3B – Batch detect cells & rings**, and **9B – Batch measure & update**.

=== "Manual Editing Group (Ctrl+Shift+M)"
    ![Screenshot: Manual Editing Workflow Group](../assets/user_guide/00_manual_editing_group_sidebar.png)

=== "Batch Operations Group (Ctrl+Shift+B)"
    ![Screenshot: Batch Operations Workflow Group](../assets/user_guide/00_batch_operations_group_sidebar.png)

*Figure 1: Workflow widget groups docked in the napari right sidebar: (A) Manual Editing Group and (B) Batch Operations Group.*

---

## Widget Map

| Workflow or tool | Purpose | Guide |
| :--- | :--- | :--- |
| **0 – Define project directory** | Choose the active project folder. | [0 – Define Project Directory](#0-define-project-directory) |
| **Batch Operations** | Prepare, detect and measure multiple samples. | [1 – Prepare](#1-prepare-project-images-for-analysis), [3B – Batch detect](#3b-batch-detect-cells-rings), [9B – Batch measure](#9b-batch-measure-update) |
| **Manual Editing** | Load, detect, edit and measure one sample at a time; save from the group footer. | [Manual Editing workflow](manual_editing.md) |
| **7 – Visual Cross-Dating** | Compare a sample’s ring-width series with reference chronologies and adjust its dating. | [7 – Visual Cross-Dating](#7-visual-cross-dating) |
| **ZZ – Settings** | Review and change application settings. | [ZZ – Settings](#zz-settings) |

For keyboard and mouse controls, see the [Shortcuts Reference](../reference/shortcuts.md).

---

## 0 - Define Project Directory

The **Define Project Directory** widget configures the root folder where your sample images, metadata, and analysis tables reside.

![Screenshot: Project Directory Selector](../assets/user_guide/00_define_project_directory.png)

*Figure 2: Project directory selection dialog.*

### How It Works
When triggered from the menu or from any widget directory button, it opens a system folder browser. Selecting a folder updates the `project_directory` entry in `settings.json`. All subsequent loading, saving, and batch processing widgets default to this directory. Note that the exact same directory selection functionality is also triggered whenever selecting the project directory directly from within widgets [1 - Prepare Project Images](#1-prepare-project-images-for-analysis), [2/4 - Load Image(s)](manual_editing.md#24-load-images), [3B - Batch Detect Cells & Rings](#3b-batch-detect-cells-rings), and [9B - Batch Measure & Update](#9b-batch-measure-update).

### Inaccessible Directory Fallback
On multi-user systems, shared network drives, or when folders are moved or deleted, a previously saved directory path may become invalid or restricted:

- During startup and settings loading, ROXAS AI automatically validates read and execution permissions on the configured `project_directory`.
- If the directory cannot be accessed (e.g., `PermissionError` or non-existent path), ROXAS AI safely catches the error, notifies the user with a warning notification, and resets `project_directory` to `"Not set"` (`None`) rather than causing application crashes.

### Key Controls
- **Select Project Directory**: Prompts the user to pick a folder. Upon confirmation, a notification displays the chosen path.

### Converting Projects from Older Versions
Older versions of ROXAS AI kept a sample's files differently: the rings as an image (`.rings.tif`) with their boundaries in the rings table, older metadata key names (`sample_scale`, `sample_geometry`), no records of what each file was made from, and file names that could be changed in the settings. When the selected project directory holds such samples, a dialog opens before the project can be used:

- **Old file names**: what older versions appended to each sample's name, prefilled with their defaults (`.scan`, `.metadata.json`, `.cells.png`, `.cells_table.csv`, `.rings.tif`, `.rings_table.csv`, `.cwt.json`). If you had changed them in an older version, enter your names here; the number of samples to convert updates as you type.
- **Convert**: converts every old sample of the project, with a progress bar. Each sample's ring boundaries go to `<sample>.rings.svg`, its rings table keeps the measurements only (no table is kept if the rings were never measured), its metadata keys get today's names, and the records are written: the files are shown as saved. The annotated image and the reference plot are redrawn by the next Save.
- **Choose another directory**: leaves the project as it is and opens the folder browser again. The old project is offered for conversion again once the project directory is changed to it (after a restart too: choose another directory first).

The conversion makes no backup: make sure to back up important work before converting. A sample that fails to convert is left exactly as it was and listed with the reason in the summary shown at the end; the other samples are converted.

---

## 1 - Prepare Project Images for Analysis

The **Prepare Project Images** widget standardizes anatomical images and external cross-dating files into the structured file naming conventions and data structures required by ROXAS AI.

=== "A: Main Interface"
    ![Screenshot: Prepare Project Images Widget](../assets/user_guide/01_prepare_project_images_widget.png)

=== "B: Metadata Configuration Dialog"
    ![Screenshot: Interactive Metadata Dialog](../assets/user_guide/01_metadata_dialog.png)

=== "C: Cross-Dating Files Processing Dialog"
    ![Screenshot: Cross-Dating Files Processing Dialog](../assets/user_guide/01_crossdating_processing_dialog.png)

*Figure 3: Prepare project images widget and interactive configuration dialogs: (A) Main preparation widget interface, (B) Interactive metadata configuration dialog, and (C) Cross-dating files compilation and unit scaling dialog.*

### How It Works
1. Scans the selected project directory (and subdirectories) for supported image formats (`.jpg`, `.jpeg`, `.png`, `.tif`, `.tiff`, `.bmp`, `.jp2`).
2. Opens an interactive **Metadata Dialog** for each sample to capture physical dimensions, spatial resolution ($\mu\text{m}/\text{px}$), sample type (e.g., `conifer`), measurement geometry (`linear`), and the outermost complete calendar year.
    - **Apply to All Remaining Samples**: The metadata prompt provides an **Apply to all remaining samples** checkbox. Enabling this applies the current metadata choices across all remaining samples in the batch without prompting again.
    - **ROXAS Classic Migration / Output Loading**: If a sample folder contains legacy ROXAS Classic output files, the dialog displays **Load Cells from ROXAS output** (which imports vessel segmentation masks from `_Vessels.scl` / `.scl`) and **Load Rings from ROXAS output** (which reconstructs ring boundaries, years, and label maps from `_ringtraces.txt` / `_ringtraces.csv`). This allows instant migration of existing ROXAS projects into ROXAS AI files (`.cells.png` and `.rings.svg`) without re-running AI segmentation.
3. Automatically standardizes filenames to `<sample>.rxs.<ext>` (safely handling cross-device moves and case-insensitive filesystem renames) and creates a synchronized `<sample>.metadata.json`.
4. Discovers and merges external cross-dating series (e.g., Tucson `.rwl`, `.tuc`, or tabular `.txt`/`.csv` files) into a unified reference file (`rings_series.xdating.txt`) scaled to micrometers ($\mu\text{m}$).

### Cross-Dating Text Files Processing

The **Start Processing Crossdating Files** action allows you to import and compile one or more external tree-ring width (TRW) measurement files or master reference chronologies into a single synchronized project cross-dating file.

#### Supported Input File Formats
The cross-dating parser automatically recognizes and parses several standard dendrochronological and tabular formats:

- **Tabular Files (`.csv`, `.tsv`, `.txt`)**:
    - **Delimiters**: Auto-detected among tab (`\t`), comma (`,`), or semicolon (`;`).
    - **Structure**: Column-oriented or matrix tables where the first column or index contains the calendar year (`YEAR`), and additional columns contain tree-ring width series for individual trees, radii, or site chronologies.
    - **Header handling**: Automatically detects whether headers with series names exist or if the file contains pure numeric columns.

    *Example Tabular Input (`sample_series.txt` or `sample_series.csv`, values in $1/100\,\text{mm}$):*

    | YEAR | Series01 | Series02 |
    | :--- | :--- | :--- |
    | 2018 | 142 | 165 |
    | 2019 | 118 | 130 |
    | 2020 | 155 | 148 |
    | 2021 |  98 | 112 |
    | 2022 | 125 | 135 |

- **Tucson / Decadal Files (`.rwl`, `.tuc`)**:
    - **Raw Tucson Decadal Format**: Standard space-delimited format used by dendrochronology software (e.g., COFECHA, ARSTAN, TSAP-Win). Each line contains `series_id`, `start_year`, and up to 10 ring-width values followed by end-of-series sentinel markers (`-9999`, `-999`, `9999`, or `999`).
    - **8-Character Series Names**: Series names of up to 8 characters are fully supported without collapsing into the `YEAR` column. The parsing algorithm detects when long series IDs abut the decade column and splits them smartly.
    - **Tab-Delimited ("Doctored") Tucson Format**: Tucson decadal files where fields are separated by tab characters. The parser identifies sentinel stop values and pivots the decadal entries into continuous annual time series.

    > **ATTENTION**: Tucson/decadal files must be saved with the `.rwl` or `.tuc` extension. If an RWL file is saved or renamed with a `.txt` extension, it will not be processed correctly because the parser will attempt to read it as a standard tabular file rather than a decadal file.

    *Example Tucson Input (`site_chronology.rwl`, values in $1/100\,\text{mm}$):*

    ```text
    Series01 2010   110  125  130  142  118  155   98  125  140  150
    Series01 2020   160  135  120 -9999
    ```

#### Unit Scaling Conversion
Because tree-ring measurement devices export widths in varying units, the selection dialog allows specifying the unit scale of the input files to convert all values into standard **micrometers ($\mu\text{m}$)**:

| Selected Unit Option | Multiplier Applied | Resulting Unit |
| :--- | :--- | :--- |
| **`1 / 1 mm`** | $\times 1000.0$ | $\mu\text{m}$ |
| **`1 / 10 mm`** | $\times 100.0$ | $\mu\text{m}$ |
| **`1 / 100 mm`** *(default)* | $\times 10.0$ | $\mu\text{m}$ |
| **`1 / 1000 mm`** | $\times 1.0$ | $\mu\text{m}$ |
| **`divide values by 10`** | $\times 0.1$ | $\mu\text{m}$ |

#### Output File Structure & Merging Logic
The compiled series is saved in the project directory as `<prefix>.xdating.txt` (by default `rings_series.xdating.txt`):

- **Customizable Output Prefix**: Users can customize the filename prefix in the dialog (defaulting to `rings_series`). This allows naming the cross-dating file after a site, project, or chronology acronym (e.g., `TORN.PISY.xdating.txt` for a *Pinus sylvestris* chronology from the Torneträsk site).
- **Updating and Merging Existing Files with Unit Scaling Logic**: You can select multiple raw files alongside existing `.xdating.txt` files to merge them into a single reference file or update an existing project cross-dating file.
    - **Scaling suppression for existing `.xdating.txt` files**: Any selected file that is already a cross-dating output file (its name ends in `.xdating.txt`) is recognized as already converted to micrometers ($\mu\text{m}$). The chosen unit scaling multiplier is automatically **suppressed** (multiplier $= 1.0$) for these files.
    - **Selective scaling for raw inputs**: The selected unit scaling multiplier is applied **only to newly added raw measurement files** (`.rwl`, `.tuc`, standard `.txt`).
    - **Priority handling**: When merging, data from newly added raw files takes priority over older values in case of duplicate series and year combinations. This allows updating existing chronologies with new measurements while preserving previously imported data.
- **Format & Delimiter**: Tab-delimited plain text file (`\t` separator).
- **Index (`YEAR`)**: The first column is named `YEAR` and contains unique calendar years spanning the complete chronological range across all imported series, sorted in ascending order.
- **Series Columns**: Each imported file/series forms its own named column header (derived from series IDs or column labels in the source files).
- **Data Alignment & Missing Values**: Ring widths are aligned by year across all series in micrometers ($\mu\text{m}$). Years not covered by a given series are left empty (`NaN`), allowing seamless integration of chronologies with differing time spans.

*Example Output File (`TORN.PISY.xdating.txt`, tab-delimited, values in $\mu\text{m}$ after applying $\times 10.0$ scaling to raw 1/100 mm files):*

| YEAR | Series01 | Series02 |
| :--- | :--- | :--- |
| **2018** | 1420 | 1650 |
| **2019** | 1180 | 1300 |
| **2020** | 1550 | 1480 |
| **2021** |  980 | 1120 |
| **2022** | 1250 | 1350 |

### Key Controls & Options
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **Process already processed files (with .rxs extension)**: When checked (default), also lists the images that already have the `.rxs` extension; uncheck it to skip them.
- **Manually select files to process**: Expands a multi-selection list allowing selective processing of specific samples instead of the entire directory.
- **Reverse Selection**: Inverts the current file selection in the list.
- **Automatic Filtering of ROXAS Output Files**: The widget automatically ignores and excludes ROXAS AI output layers (`.cells.*`, `.rings.*`), annotated overviews (`.annotated.jpg`), cross-dating plots (`.xdated_series.jpg`), and ROXAS Classic output files (`_annotated.jpg`, `_annotated_cells.jpg`, `_annotated_twin.jpg`, `_ReferenceSeries.gif`, `_ReferenceSeries.jpg`, `_Preview.jpg`, etc.) from the candidate input list.
- **Start Processing Image Files**: Launches the preparation worker thread with a live progress bar.
- **Start Processing Crossdating Files**: Opens the cross-dating file selection, unit conversion, and custom filename prefix dialog to compile or update project reference series.

---

## 3B - Batch Detect Cells & Rings

The **Batch Sample Segmentation Widget** executes AI detection across multiple samples in the background without needing to load each image into the viewer.

!!! info "Automatic Background Model Downloads"
    If segmentation model weights are not present locally, they are automatically downloaded in the background when needed and cached for future runs.

![Screenshot: Batch Sample Segmentation Widget](../assets/user_guide/03b_batch_segmentation_widget.png)

*Figure 6: Batch sample segmentation interface.*

### How It Works
- Iterates over all discovered sample scans in the project directory.
- Applies the selected neural network models sequentially (see [Deep-Learning Segmentation Models](../reference/segmentation_models.md)).
- Each sample is read as [2/4 - Load Image(s)](manual_editing.md#24-load-images) opens it (without adding layers), segmented, and saved as [8 - Save Cells & Rings Editing](manual_editing.md#8-save-cells-rings-editing) saves it: the segmentation results (`.cells.png` and `.rings.svg`) and `.metadata.json` are written, and the annotated image and reference plot are redrawn.

### Files and Layers Saved
- **Cell Masks (`<sample>.cells.png`)**: Saved directly to disk when cell segmentation is enabled.
- **Ring Boundaries (`<sample>.rings.svg`)**: Saved directly to disk when ring segmentation is enabled.
- **Annotated Overview Images (`<sample>.annotated.jpg`)** and **Reference Series Plots (`<sample>.xdated_series.jpg`)**: redrawn with the cells and rings of the sample (new or already on disk), as **Save** does. Measurements of the replaced cells or rings are kept, marked out of date until measured again.
- **Metadata (`<sample>.metadata.json`)**: Updated on disk with the models and dates of the run, the outermost complete year (`rings_outmost_complete_year`) and the records of what was made (`built_from`, `written`).

### Key Controls
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **Include Previously Segmented Images**: When checked (default), also lists the images that already have a cells or rings file.
- **Manually Select Files To Process**: When checked, shows the list of images (5 rows) to pick from; otherwise every listed image is processed.
- **Reverse Selection**: Inverts current sample selections in the list.
- **Cell Segmentation / Ring Segmentation**: Checkboxes with the model dropdowns for the cells and rings; **Use decay analysis** with its decay model, under the cells row, as in [3A](manual_editing.md#3a-detect-cells-rings-individual-image).
- Each sample is saved as **Save** saves it, so the annotated image and reference plot are redrawn when they are missing or out of date (see [9B - Batch Measure & Update](#9b-batch-measure-update)).
- **Run Segmentation Button**: Launches the batch worker with overall progress tracking.

---

## 7 - Visual Cross-Dating

The **Visual Cross-Dating** widget plots the tree-ring width (TRW) series of the detected rings against reference chronologies, so you can check and correct the calendar dating of a sample.

!!! info "Prerequisites"
    To open the visual cross-dating window, ring boundaries must already be detected (with measurable ring widths), and at least one valid cross-dating file containing reference series must exist in the sample folder or one of its parent folders.

=== "A: Standard View"
    ![Screenshot: Visual Cross-Dating Widget](../assets/user_guide/07_cross_dating_plotter_startup.png)

=== "B: Best Statistical Matches"
    ![Screenshot: Visual Cross-Dating Best Statistical Matches](../assets/user_guide/07_cross_dating_candidates.png)

=== "C: Rendered Reference Plot"
    ![Screenshot: Exported Reference Series Plot](../assets/user_guide/07_cross_dating_reference_series.jpg)

*Figure 9: Visual cross-dating: (A) the plot with the sample (red) against the reference series (yellow) and the average (white), (B) the best statistical matches ranked by Pearson correlation (r) and Gleichläufigkeit (GLK), and (C) the reference plot exported as `<sample>.xdated_series.jpg`.*

### How It Works
- Computes the ring widths (µm) of the sample from the ring boundaries currently in the viewer and plots them (red) against the selected reference series (yellow) and the average of all series in the file (white).
- The legend shows the sample's year span and its Pearson correlation ($r$) and Gleichläufigkeit (GLK) with the reference series and the average, updated as the sample is shifted.
- Supports calendar years from **`-100,000`** (prehistoric/BCE) up to **`9,999`** (CE).

#### The Plot
The plot works like a video editor's timeline:

- **Detail View** (large, top): shows the selected years. It opens on the sample with **±10 years** on either side. The first and last year of the sample are marked in red.
    - **Scroll to Zoom**: scroll the mouse wheel inside the detail view to zoom in or out on the timeline around the mouse pointer.
- **Timeline** (bottom): shows every year of the reference and the sample. The highlighted window marks the years shown in the detail view, and a red bar marks the years of the sample.
    - Drag the window's **edges** to show more or fewer years.
    - Drag **inside** the window to move it.
    - **Click beside** the window to center it there.
    - **Double-click** the timeline to center the view on the sample again, with ±10 years on either side.
- **Width Strip** (left): shows the spread of all ring widths. The highlighted window marks the widths shown in the detail view, and a red bar marks the widths of the sample. The widths follow the visible data until you drag the window; **double-click** the strip to fit them to the data again.

#### Shifting the Sample
- **Drag anywhere in the detail view**: the red series follows the mouse year by year. It stays within the years shown; widen the timeline window or scroll out to shift it further.
- **Left/Right Arrow Keys**: shift the series by one year, wherever the focus is in the cross-dating window. The view follows the series when it reaches an edge.
- **Last Complete Ring Year** (top right): shows the year of the sample's last (outermost) ring at its current position. Type a year and press **Enter** (or click elsewhere) to move the sample's last ring there; its up/down arrows shift the sample by one year. Jumping between distant dates automatically adjusts the view window so that both the sample series and the reference margins remain visible.

#### Best Statistical Matches
- The three positions of the sample with the highest Pearson correlation ($r$) of the raw ring widths are found automatically whenever the sample or the reference changes, and listed above the plot with their year span and scores (e.g., `#1   1900–1980   r=0.642  ·  glk=72`).
- **Compare With**: find the overlaps with the selected **Reference series** or with the **Mean of all series** in the file.
- Click an overlap to shift the sample there. The highlighted overlap is the one the sample is at; none is highlighted after shifting it elsewhere.
- **Partial Overlap**: The sample may extend beyond either end of the reference (e.g., extra rings near the bark or pith that the reference lacks), as long as at least $\max(5, \lceil \frac{2}{3} \cdot N_{\text{sample}} \rceil)$ of its years overlap with it. $r$ and GLK are computed over the overlapping years.

#### Exported Reference Plot
- Reference plot images (`<sample>.xdated_series.jpg`) are drawn when the image is saved ([8 - Save Cells & Rings Editing](manual_editing.md#8-save-cells-rings-editing)) and by batch measurement runs in [9B - Batch Measure & Update](#9b-batch-measure-update). Applying a dating writes no files.
- They are 800 pixels high with a constant scale of **70 pixels per year**, spanning the whole (shifted) sample with a ±10-year margin, so rings outside the reference stay visible.
- The legend shows the full year span of the sample (`RXS: <sample> (<start_year>-<end_year>)`), including years beyond the reference.

### Cross-Dating Files Discovery & Folder Hierarchy Traversal

When a sample's tree-ring layer is selected in napari, the widget automatically locates associated cross-dating text files using an upward directory traversal algorithm:

1. **Starting Point**: The search begins in the directory containing the open sample's scan.
2. **Search Direction (Strictly Upward)**:
    - The search is strictly **upward** (from the sample's directory towards the root of the file system).
    - The widget does **not** search downwards into subdirectories.
3. **Search Pattern & Prefix Requirements**:
    - The search matches files using the pattern `*.xdating.txt`.
    - **Prefixes are supported**: Because of the leading wildcard `*`, any custom prefix before the extension is detected (e.g., `rings_series.xdating.txt`, `siteA_chronology.xdating.txt`, or `conifer_ref.xdating.txt`).
    - **Suffixes are NOT supported after the extension**: The file must end with `.xdating.txt`. If a file has an additional suffix after the extension (e.g., `.xdating.txt.bak`) or a different extension (such as `.csv`), it will not be matched.
4. **Upward Directory Tree Traversal Process**:
    - The widget first inspects the sample's immediate folder (`current_path.glob(pattern)`).
    - If one or more matching cross-dating files are found in that folder, search stops and those files are loaded.
    - If no matching file is found, it moves up to the parent directory (`current_path = current_path.parent`) and repeats the check.
    - The upward search continues through parent folders until matching files are found or it reaches the file system root.
    - **Architectural Workflow**: This allows placing a single global reference file at the project root directory (e.g., `<project_root>/rings_series.xdating.txt`) to serve all samples in subfolders, or placing local reference files in specific sample subfolders (e.g., `<project_root>/SiteA/rings_series.xdating.txt`), which automatically take priority for samples located within `SiteA`.

### Behavior When Multiple Cross-Dating Files Are Present

- **Multiple Files in the Same Directory**:
    - If two or more matching cross-dating files exist within the first directory where matches are found (e.g., `<project_root>/rings_series_site1.xdating.txt` and `<project_root>/rings_series_site2.xdating.txt`):
        - All of them are listed in the **File** dropdown, by file name (hover for the full path).
        - The first file is selected by default.
        - Selecting another file reads it, lists its series in the **Series** dropdown, and updates the plot and the best statistical matches.
- **Files in Different Directory Levels**:
    - Because traversal stops at the first directory containing matches, a cross-dating file located in a sample's local subfolder takes precedence over a cross-dating file located in parent or root directories.

### Files and Layers Saved
- **Nothing is written on Apply**: Clicking **Apply Year** (or **Apply & Close**) sets the sample's new outermost year and its reference series, updates the year labels on the `Rings Years` text overlay and shifts the `.rings` label indices. The image then has unsaved changes.
- **Saved with the image** ([8 - Save Cells & Rings Editing](manual_editing.md#8-save-cells-rings-editing)): the outermost year (`rings_outmost_complete_year`) and reference series (`reference_series`) in `<sample>.metadata.json`, the measurement tables with their years renumbered, and the annotated image and reference plot redrawn. The cross-dating file path itself is not stored, enabling portable directory hierarchies.

### Key Controls & Options
- **File Dropdown**: Selects among the cross-dating files found for the sample.
- **Series Dropdown**: Selects the reference series of the file. Series with names that best match the sample name are automatically detected and prioritized at the top of the list using fuzzy name matching (for example, sample image `TORN.PISY_105_4_1` will automatically match with reference series `TORN105` in `xdating.txt`). If a reference series was already saved for the sample in its metadata, it is preselected; otherwise, the top matching series is selected by default.
- **Compare With (Reference series / Mean of all series)**: Whether the best statistical matches are found with the selected series or with the mean of all series in the file.
- **Best Statistical Matches**: The three best positions of the sample; click one to shift the sample there.
- **Last Complete Ring Year**: The year of the sample's last ring; enter a year to move the sample there.
- **Detail View / Arrow Keys / Scroll Wheel**: Drag in the plot or press the left/right arrow keys to shift the sample by year; scroll the mouse wheel to zoom in or out on the timeline.
- **Timeline Window**: Selects the years shown: drag its edges to resize it, drag inside it to move it, click beside it to center it there, double-click the timeline to center it on the sample.
- **Width Strip Window**: Selects the ring widths (µm) shown; double-click the strip to fit them to the data again.
- **Apply Year Button**: Confirms the new dating: updates the ring years, shifts the `.rings` layer labels and sets the sample's outermost year (`rings_outmost_complete_year`) and reference series (`reference_series`), saved with the image.
- **Apply & Close Button**: Does what **Apply Year** does, then closes the cross-dating window.

---

## 9B - Batch Measure & Update

The **Batch Sample Measurements Widget** runs high-throughput anatomical trait extraction, annotated image generation, and reference plot synchronization across all samples in a project folder.

![Screenshot: Batch Sample Measurements Widget](../assets/user_guide/09b_batch_measurements_widget.png)

*Figure 12: Batch sample measurements and update interface.*

### How It Works
- Lists every sample of the project directory that has a cells or rings file (`.cells.png`, `.rings.svg`).
- **Real-Time Dynamic Sync**: Listens to project directory and project file changes so that samples generated by earlier steps (such as preparation or batch segmentation) appear immediately in the file list without closing or reopening the widget.
- Each sample is read as [2/4 - Load Image(s)](manual_editing.md#24-load-images) opens it (without adding layers), measured as [9A - Measure Cells & Rings](manual_editing.md#9a-measure-cells-rings-individual-image) measures it, and saved as [8 - Save Cells & Rings Editing](manual_editing.md#8-save-cells-rings-editing) saves it: the files that changed are written, and the annotated image and reference plot are redrawn when what they are drawn from changed (or they are missing).
- The image scale and sample type come from each sample's `.metadata.json`.
- With neither **Measure Cells** nor **Measure Rings** checked, the run only brings the annotated images and reference plots up to date.
- **How the Reference Plot Is Drawn**: When generating `<sample>.xdated_series.jpg`, ROXAS AI takes the sample's ring widths from its rings data (`<sample>.rings_data.csv`): the rings must have been measured. It discovers available cross-dating files in the directory hierarchy by searching strictly upwards from the sample folder for files matching `*.xdating.txt`. To determine which reference series to plot against:
    - If a specific reference series was previously saved in `<sample>.metadata.json` (`reference_series`), and that column exists in one of the discovered cross-dating files, it uses that stored reference series.
    - If no reference series is stored (or `reference_series` is `"NA"` or no longer present in the files), ROXAS AI automatically searches the series columns of the discovered cross-dating files for the best name match with the sample name.
    - If a matching reference series is identified, the plot is rendered and `<sample>.metadata.json` is updated with the selected `reference_series`. If no cross-dating files or matching series are found, reference plot creation is safely skipped.

### Files and Layers Saved
- **Cell Measurement Tables (`<sample>.cells_data.csv`)** and **CWT Visualization Files (`<sample>.cwt.json`)**: when **Measure Cells** is checked (with the cleaned cell mask, `<sample>.cells.png`, when the measurement changed it).
- **Ring Measurement Tables (`<sample>.rings_data.csv`)**: when **Measure Rings** is checked. The ring boundaries (`<sample>.rings.svg`) are not rewritten.
- **Annotated Overview Images (`<sample>.annotated.jpg`)** and **Reference Series Plots (`<sample>.xdated_series.jpg`)**: redrawn when they are missing or out of date, as **Save** does: after the rings, the outermost year, the reference series or the crossdating files changed.
- **Metadata (`<sample>.metadata.json`)**: the measurement timestamps and parameters, the reference series found, and the records of what each file was made from.
- The log lists, per sample, what was measured and saved.

??? tip "Opening measurement CSVs in Microsoft Excel or spreadsheet software?"
    ROXAS AI exports measurement CSVs using a globally invariant scientific standard (semicolon delimiter with period decimal separator) for universal reproducibility. If you are opening files in spreadsheet software with comma-decimal settings (where numbers might otherwise display with thousands-grouping like `XXX.XXX.XXX`) or wish to permanently configure Windows/Excel for automatic double-click opening, see the step-by-step guide in [CSV Table Formatting & Regional Settings](../reference/technical_reference.md#csv-table-formatting-regional-settings).

### Key Controls
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **Manually Select Files To Process**: When checked, shows the list of samples (5 rows) to pick from; otherwise every listed sample is processed.
- **Reverse Selection**: Inverts current sample selections in the list.
- **Operation Checkboxes**:
    - **Measure Cells**: Extracts cell lumen and cell wall thickness metrics to `<sample>.cells_data.csv` and saves `<sample>.cwt.json`.
    - **Measure Rings**: Extracts ring-width and ring-level aggregate metrics to `<sample>.rings_data.csv`.
    - **Sync from metadata** (always on): each sample is saved as **Save** saves it. The annotated image and reference plot are redrawn when what they are drawn from changed (the rings, the outermost year or the reference series edited in `<sample>.metadata.json`, the crossdating files) or when they are missing. Run with both measurements unchecked to only sync.
- **Check Settings Button**: Opens the floating Settings window focused directly on the measurement parameters.
- **Measure & Update Button**: Measures and saves the samples one after the other, with a progress bar.

---

## ZZ - Settings

The **Settings Widget** is a visual preferences manager that allows adjusting global defaults, visualization parameters, and hardware settings without manual editing of JSON files. File names are fixed (see [File Formats](../reference/technical_reference.md#file-formats)) and are not settings.

![Screenshot: Settings Manager Widget](../assets/user_guide/zz_settings_widget.png)

*Figure 13: Global settings manager widget with collapsible categories.*

### How It Works
- Directly manages `settings.json` with dedicated input editors matching each data type (spinboxes, color selectors, list editors, checkboxes).
- Prevents syntax errors, invalid datatypes, or formatting corruption.
- **Floating Presentation & Sizing Grip**: Opens automatically as a floating window centered on the active screen with comfortable 50 px vertical margins and a prominent diagonal sizing grip. It stays a separate window and cannot be docked into the napari sidebar.
- **Live Search & Filter**: Instant multi-term search filtering finds matching setting entries across all categories (e.g., typing `"gpu"` finds `try_to_use_gpu`, `"cwt"` finds `cwt_visualization` options), displaying the count of matching items and offering a clear button.
- **Expand All / Collapse All**: Toggles the expansion state of all setting categories at once.
- **Immediate Application Without Restart**: Applying changes writes `settings.json` to disk and immediately notifies all active widgets and listeners in the running session.

### Key Settings Categories
1. **Hardware & Processing**:
    - `try_to_use_gpu`: Toggle CUDA / MPS / XPU acceleration for deep-learning segmentation.
    - Worker thread and batch settings.
2. **Visualization & Vectorization**:
    - Default colormaps for cell lumen layers.
    - Ring color sequence (alternating colormap for adjacent annual rings).
    - Display line widths and point sizes.
    - Annotated image parameters (`cell_opacity`, `cell_fill_color`, `year_label_size`).
3. **CWT Quality Assurance & Visualization**:
    - `enabled`: Toggle creation and display of the CWT circles layer.
    - `sample_interval`: Stride interval for cell sampling (default: `25`).
    - `included_color` / `excluded_color`: Custom display colors for included and excluded measurement circles.
    - `edge_width`: Line width of visualization circles.
4. **Measurement Defaults**:
    - Default CWT integration widths, smoothing kernel sizes, IQR outlier rejection multipliers, opposite-wall percentile exception (`opposite_cwt_percentile_exception`, default `0.60`), and cluster thresholds.
5. **Metadata Schema**:
    - Default metadata prompts and fields presented during sample preparation.
6. **Remote Assets & Download Sources**:
    - `download_url`: Remote repository URL template for retrieving model weights and sample data archives (`cells_models.zip`, `rings_models.zip`, `sample_data.zip`). Defaults to official Hugging Face releases with dynamic `{archive}` and `{version}` substitution.

### Key Controls
- **Search Bar**: Live filter box matching any part of setting names or paths across categories.
- **Expand all / Collapse all**: Expands or collapses all category groups.
- **Apply**: Persists all settings to disk and applies them immediately across the running session.
- **Reload from file**: Discards unapplied UI changes and reloads current settings from `settings.json`.
- **Open settings.json**: Opens the raw configuration file in the system default text editor.
- **Reset to defaults**: Resets all settings to the factory default configuration (with confirmation prompt).

### Downloading & Updating Model Assets

ROXAS AI automatically downloads missing model checkpoints and sample data upon first access. To manually check, download, or update assets at any time (e.g., preparing for offline use or updating weights after changing the download URL), select **File > IO Utilities > Download / Update ROXAS AI Assets** from the napari menu.

### Troubleshooting: Settings Not Updating After an App Upgrade

When updating `napari-roxas-ai` over an older installation, existing configurations in `settings.json` are automatically preserved so custom user settings are not lost.

- **Reset from the UI**: To load the newest defaults, open the [ZZ - Settings](#zz-settings) widget and click **Reset to defaults**.
- **Clean Reinstall**: For step-by-step instructions on performing a complete clean reinstall, see the [Installation Guide](../getting_started/installation.md#troubleshooting-clean-reinstall).
