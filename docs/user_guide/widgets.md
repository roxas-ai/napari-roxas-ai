# User Guide: Widgets & Tools

**ROXAS AI** provides a modular suite of widgets within the napari environment designed to take your wood cross-section images through the entire Quantitative Wood Anatomy (QWA) pipeline—from raw anatomical image to deep-learning segmentation, interactive manual curation, visual cross-dating, and measurement of anatomical traits.

Widgets are accessible via the napari **Plugins > ROXAS AI** menu and are numbered according to their typical execution sequence.

---

## ROXAS AI Launcher & Startup

ROXAS AI provides a dedicated command-line entry point to launch napari pre-configured for wood anatomy workflows:

```bash
napari-roxas
```

### What `napari-roxas` Does:
1. **Installs Shortcuts Immediately**: Registers global viewport navigation (<kbd>WASD</kbd>, <kbd>Q</kbd>/<kbd>E</kbd>) and widget group shortcuts (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>M</kbd>/<kbd>B</kbd>/<kbd>W</kbd>) right from the start.
2. **Docks the Manual Editing Group**: Automatically opens the **Manual Editing** workflow container in the right sidebar, ready for immediate sample loading and inspection.

!!! info "Launching via standard `napari`"
    You can also launch the application using standard `napari`. In this case, plugin shortcuts and duplicate prevention hooks activate automatically the moment any ROXAS AI widget or menu command is opened for the first time in that session.

---

## Workflow Widget Groups & Dock Management

To eliminate sidebar clutter and streamline multi-step curation, ROXAS AI organizes individual tools into unified, scrollable **Workflow Widget Groups**:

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

### 1. Manual Editing Group (`Ctrl+Shift+M`)
Designed for interactive sample-by-sample analysis. It docks a single, scrollable container containing:
- **`2/4 - Load image(s)`**
- **`3A - Detect cells & rings (individual image)`**
- **`5 - Edit cells`**
- **`6 - Edit rings`**
- **`9A - Measure cells & rings (individual image)`**

Below them, outside the scrolled area and always in view, sits **`8 - Save cells & rings editing`**.

### 2. Batch Operations Group (`Ctrl+Shift+B`)
Designed for high-throughput batch processing across entire project directories without loading individual images into the viewer. It docks:
- **`1 - Prepare project images for analysis`**
- **`3B - Batch detect cells & rings`**
- **`9B - Batch measure & update`**

### 3. Global Dock Management & Duplicate Prevention
- **Close All Docks (<kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>W</kbd>)**: Instantly closes all open dock widgets in the napari viewer.
- **Duplicate Prevention**: If you attempt to open an individual widget that is already loaded (either standalone or inside an active group), ROXAS AI displays a notification (`'<Widget Name>' is already active in the sidebar.`) and prevents duplicate dock instances.

For a complete reference of all available keyboard and mouse shortcuts, see the dedicated [Shortcuts Reference](../reference/shortcuts.md).

=== "Manual Editing Group (Ctrl+Shift+M)"
    ![Screenshot: Manual Editing Workflow Group](../assets/user_guide/00_manual_editing_group_sidebar.png)

=== "Batch Operations Group (Ctrl+Shift+B)"
    ![Screenshot: Batch Operations Workflow Group](../assets/user_guide/00_batch_operations_group_sidebar.png)

*Figure 1: Workflow widget groups docked in the napari right sidebar: (A) Manual Editing Group and (B) Batch Operations Group.*

---

## Overview of Widgets & Tools

| Widget Number & Name | Primary Purpose | Dedicated Shortcut (Scope) | Input | Output |
| :--- | :--- | :--- | :--- | :--- |
| **0 - Define project directory** | Set or change the active project working directory | — | Folder path | Global project path in `settings.json` |
| **1 - Prepare project images for analysis** | Standardize filenames, assign physical resolution, parse cross-dating files | Part of Batch Group (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>) | Raw image files & reference series | `<sample>.scan.<ext>`, `.metadata.json`, `rings_series.crossdating.txt` |
| **2/4 - Load image(s)** | Load sample scans and associated cells/rings label layers | Part of Manual Group (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>M</kbd>) | Prepared sample files | Image & Labels layers in viewer |
| **3A - Detect cells & rings (individual image)** | Run deep-learning segmentation on the currently active scan | Part of Manual Group (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>M</kbd>) | Active scan image | `.cells` and `.rings` Labels layers |
| **3B - Batch detect cells & rings** | Run deep-learning segmentation across multiple samples in batch mode | Part of Batch Group (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>) | Project directory / selected files | `.cells.png`, `.rings.svg`, `.metadata.json`, `.annotated.jpg` |
| **5 - Edit cells** | Interactive curation of cell lumens (raster brush/eraser, vector polygons, lasso) | <kbd>Ctrl</kbd>+Wheel (Brush size), <kbd>Ctrl</kbd>+DblClick (Switch tool), <kbd>Ctrl</kbd>+<kbd>Z</kbd> (Undo) *(Scope: `5 - Edit cells`)* | `.cells` layer | Refined `.cells` layer |
| **6 - Edit rings** | Interactive curation of tree-ring boundaries, nudging, wedging rings, re-runs | <kbd>Ctrl</kbd>+Arrows (1 px Nudge), <kbd>Ctrl</kbd>+<kbd>Shift</kbd>+Arrows (10 px Nudge), <kbd>Ctrl</kbd>+<kbd>Z</kbd> (Undo) *(Scope: `6 - Edit rings`)* | `.rings` layer | Refined `.rings` layer & ring years |
| **7 - Visual crossdating** | Synchronize sample ring-width series against master reference chronologies | — | `.rings` layer & crossdating file | Synchronized ring years & reference plots |
| **8 - Save cells & rings editing** | Save the open image: its changes, measurements, metadata, annotated image and reference plot | — | The open image | `.cells.png`, `.rings.svg`, `.metadata.json`, measurement tables, `.cwt.json`, `.annotated.jpg`, `.xdated_series.jpg` |
| **9A - Measure cells & rings (individual image)** | Extract anatomical and tree-ring traits for the open image; show the CWT QA circles layer | Check Settings button *(Scope: `9A - Measure cells & rings`)* | `.cells` & `.rings` layers | Nothing until saved (8) |
| **9B - Batch measure & update** | Batch measurement extraction, `.cwt.json` export, annotated image generation, and reference plot updates | Part of Batch Group (<kbd>Ctrl</kbd>+<kbd>Shift</kbd>+<kbd>B</kbd>) | Project directory / selected files | Synchronized measurement tables, `.cwt.json` files, annotated images, and reference plots |
| **ZZ - Settings** | Preferences for hardware acceleration, visualization, tolerances, and measurements | Floating dialog via widgets or menu | User configuration | `settings.json` file |

---

## 0 - Define Project Directory

The **Define Project Directory** widget configures the root folder where your sample images, metadata, and analysis tables reside.

![Screenshot: Project Directory Selector](../assets/user_guide/00_define_project_directory.png)

*Figure 2: Project directory selection dialog.*

### How It Works
When triggered from the menu or from any widget directory button, it opens a system folder browser. Selecting a folder updates the `project_directory` entry in `settings.json`. All subsequent loading, saving, and batch processing widgets default to this directory. Note that the exact same directory selection functionality is also triggered whenever selecting the project directory directly from within widgets [1 - Prepare Project Images](#1-prepare-project-images-for-analysis), [2/4 - Load Image(s)](#24-load-images), [3B - Batch Detect Cells & Rings](#3b-batch-detect-cells-rings), and [9B - Batch Measure & Update](#9b-batch-measure-update).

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

Every file the conversion rewrites, renames or removes is first kept in a zip, `roxas_backup/<date_time>.zip` inside the project, under its path within the project (a zip, so the backed-up samples aren't listed as samples). A sample that fails to convert is left exactly as it was and listed with the reason in the summary shown at the end; the other samples are converted.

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
3. Automatically standardizes filenames to `<sample>.scan.<ext>` (safely handling cross-device moves and case-insensitive filesystem renames) and creates a synchronized `<sample>.metadata.json`.
4. Discovers and merges external cross-dating series (e.g., Tucson `.rwl`, `.tuc`, or tabular `.txt`/`.csv` files) into a unified reference file (`rings_series.crossdating.txt`, configured as `[".crossdating", ".txt"]` in `settings.json`) scaled to micrometers ($\mu\text{m}$).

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
The compiled series is saved in the project directory as `<prefix>.crossdating.txt` (by default `rings_series.crossdating.txt`):

- **Customizable Output Prefix**: Users can customize the filename prefix in the dialog (defaulting to `rings_series`). This allows naming the cross-dating file after a site, project, or chronology acronym (e.g., `TORN.PISY.crossdating.txt` for a *Pinus sylvestris* chronology from the Torneträsk site).
- **Updating and Merging Existing Files with Unit Scaling Logic**: You can select multiple raw files alongside existing `.crossdating.txt` files to merge them into a single reference file or update an existing project cross-dating file.
    - **Scaling suppression for existing `.crossdating.txt` files**: Any selected file that is already a cross-dating output file (e.g., `*.crossdating.txt` or containing `crossdating` in its filename) is recognized as already converted to micrometers ($\mu\text{m}$). The chosen unit scaling multiplier is automatically **suppressed** (multiplier $= 1.0$) for these files.
    - **Selective scaling for raw inputs**: The selected unit scaling multiplier is applied **only to newly added raw measurement files** (`.rwl`, `.tuc`, standard `.txt`).
    - **Priority handling**: When merging, data from newly added raw files takes priority over older values in case of duplicate series and year combinations. This allows updating existing chronologies with new measurements while preserving previously imported data.
- **Format & Delimiter**: Tab-delimited plain text file (`\t` separator).
- **Index (`YEAR`)**: The first column is named `YEAR` and contains unique calendar years spanning the complete chronological range across all imported series, sorted in ascending order.
- **Series Columns**: Each imported file/series forms its own named column header (derived from series IDs or column labels in the source files).
- **Data Alignment & Missing Values**: Ring widths are aligned by year across all series in micrometers ($\mu\text{m}$). Years not covered by a given series are left empty (`NaN`), allowing seamless integration of chronologies with differing time spans.

*Example Output File (`TORN.PISY.crossdating.txt`, tab-delimited, values in $\mu\text{m}$ after applying $\times 10.0$ scaling to raw 1/100 mm files):*

| YEAR | Series01 | Series02 |
| :--- | :--- | :--- |
| **2018** | 1420 | 1650 |
| **2019** | 1180 | 1300 |
| **2020** | 1550 | 1480 |
| **2021** |  980 | 1120 |
| **2022** | 1250 | 1350 |

### Key Controls & Options
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **Process already processed files**: When unchecked (default), skips files that already have the `.scan` extension.
- **Manually select files to process**: Expands a multi-selection list allowing selective processing of specific samples instead of the entire directory.
- **Reverse Selection**: Inverts the current file selection in the list.
- **Automatic Filtering of ROXAS Output Files**: The widget automatically ignores and excludes ROXAS AI output layers (`.cells.*`, `.rings.*`), annotated overviews (`.annotated.jpg`), cross-dating plots (`.xdated_series.jpg`), and ROXAS Classic output files (`_annotated.jpg`, `_annotated_cells.jpg`, `_annotated_twin.jpg`, `_ReferenceSeries.gif`, `_ReferenceSeries.jpg`, `_Preview.jpg`, etc.) from the candidate input list.
- **Start Processing Image Files**: Launches the preparation worker thread with a live progress bar.
- **Start Processing Crossdating Files**: Opens the cross-dating file selection, unit conversion, and custom filename prefix dialog to compile or update project reference series.

---

## 2/4 - Load Image(s)

The **Samples Loading Widget** loads prepared sample images (`.scan`), cell labels (`.cells`), and tree-ring labels (`.rings`) into napari with standardized colormaps, scaling, and navigation shortcuts.

![Screenshot: Samples Loading Widget](../assets/user_guide/02_samples_loading_widget.png)

*Figure 4: Samples loading widget interface.*

### How It Works
- Queries the project directory for prepared samples (their `<sample>.metadata.json` files).
- **Portable Projects**: A sample is identified by where its files are, relative to the project directory, so a project directory can be moved, renamed or copied to another computer/OS as it is.
- **Real-Time Directory Synchronization**: Changes to the project directory are automatically synchronized and updated across all widgets in real-time.
- **One Image at a Time**: Loading another image replaces the open one. If the open image is saved, it is closed right away; if it has unsaved changes (or edits not applied in an editor), you are asked to **Save Changes**, **Discard Changes** or **Cancel** (the open image stays).
- Reads the scan and the sample's metadata (scale in $\mu\text{m}/\text{px}$, outermost ring year, ...) and automatically loads any available associated `.rings` and `.cells` layers. The metadata stays with the open image; the layers hold their data only.
- **Automatic Ring Year Overlay Initialization**: Background tracking monitors loaded layers so that calendar year labels (`Rings Years` text overlay) appear automatically in the viewer even if the ring editor widget is not docked.
- **Automatic CWT Quality Assurance Circles**: If a `<sample>.cwt.json` file is present in the sample folder and CWT visualization is enabled in settings (`cwt_visualization.enabled = true`), ROXAS AI automatically generates and displays the `<sample>.cwt_circles` Shapes layer with interactive tooltips.
- Applies high-contrast colormaps (binary colormap for cells and distinct color cycling for rings).

### Key Controls
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **Available Images List**: Displays discovered sample scans in the current project directory. The list height dynamically adapts between 5 and 7 visible rows based on content. **Double-clicking** any sample entry immediately loads that image into the viewer along with its available associated rings and cells layers (identical to selecting the file and clicking **Load Selected Image**).
- **Load Selected Image**: Loads the currently selected sample file (along with available associated rings and cells layers) into the viewer.
- **Progress Bar**: Displays sample loading progress.

---

## 3A - Detect Cells & Rings (Individual Image)

The **Single Sample Segmentation Widget** performs automated deep-learning inference to identify tracheid cell lumens and annual tree-ring boundaries on the currently displayed image.

!!! info "Automatic Background Model Downloads"
    Pre-trained neural network models (`.pth` / `.pt` weights) are downloaded automatically in the background if they are missing. Once downloaded, models are cached locally for all subsequent operations.

![Screenshot: Single Sample Segmentation Widget](../assets/user_guide/03a_single_segmentation_widget.png)

*Figure 5: Single sample AI segmentation interface.*

### How It Works
- Runs neural network models (PyTorch / PyTorch Lightning / SMP architectures) locally on either GPU or CPU. For full architectural details and literature citations, see [Deep-Learning Segmentation Models](../reference/segmentation_models.md).
- **Cells Detection**: Runs the chosen cell model (a self-contained `torch.package` bundle) and outputs a mask layer (`<sample>.cells`). With **Use decay analysis**, the decay model runs first and the cells touching decayed wood are left out.
- **Rings Detection**: Detects continuous tree-ring boundaries using an iterative regression formulation based on Katzenmaier et al. (2025), sorts boundaries from bark to pith, enforces boundary continuity across the sample width, and constructs labeled annual ring bands (`<sample>.rings`).
- Post-processes masks to eliminate edge artefacts (e.g., boundary-touching partial cells).

### Files and Layers Saved
- **In-Memory Layers Created / Updated**: Adds or updates the `<sample>.cells` layer (Labels), `<sample>.rings` layer (Labels), and `Rings Years` text overlay layer in the active napari viewer.
- **Nothing is written**: the new layers, the segmentation metadata and the annotated image are saved with the image ([8 - Save Cells & Rings Editing](#8-save-cells-rings-editing)). Measurements of the replaced cells or rings no longer match them: they are kept and marked out of date until measured again.

### Key Controls & Options
- **Cell Segmentation Checkbox & Model Dropdown**: Checkbox to enable cell lumen detection, alongside a dropdown list to choose the trained cell model (`.pt`). Unchecking disables cell detection, the model dropdown and the decay analysis.
- **Use Decay Analysis Checkbox & Model Dropdown**: Under the cells row: detects decayed wood with the chosen decay model (`.pt`) and leaves out the cells touching it. The decay model dropdown is enabled only while it is checked.
- **Ring Segmentation Checkbox & Model Dropdown**: Checkbox to enable tree-ring boundary detection, alongside a dropdown list to choose the trained ring model (`.pt`). Unchecking disables ring detection and the model dropdown.
- **Run Segmentation Button**: Initiates the segmentation inference process in a non-blocking background worker thread. The button is automatically disabled if both segmentation options are unchecked.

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
- Each sample is read as [2/4 - Load Image(s)](#24-load-images) opens it (without adding layers), segmented, and saved as [8 - Save Cells & Rings Editing](#8-save-cells-rings-editing) saves it: the segmentation results (`.cells.png` and `.rings.svg`) and `.metadata.json` are written, and the annotated image and reference plot are redrawn.

### Files and Layers Saved
- **Cell Masks (`<sample>.cells.png`)**: Saved directly to disk when cell segmentation is enabled.
- **Ring Boundaries (`<sample>.rings.svg`)**: Saved directly to disk when ring segmentation is enabled.
- **Annotated Overview Images (`<sample>.annotated.jpg`)** and **Reference Series Plots (`<sample>.xdated_series.jpg`)**: redrawn with the cells and rings of the sample (new or already on disk), as **Save** does. Measurements of the replaced cells or rings are kept, marked out of date until measured again.
- **Metadata (`<sample>.metadata.json`)**: Updated on disk with the models and dates of the run, the outermost complete year (`rings_outmost_complete_year`) and the records of what was made (`built_from`, `written`).

### Key Controls
- **Project Directory Selection**: Choose the target folder containing prepared samples (triggering the same global project directory selection dialog).
- **File Selection Mode**: Toggle between **Batch Process All Samples** and handpicking subsets (**Manually select files to process**).
- **Reverse Selection**: Inverts current sample selections in the list.
- **Segmentation Targets**: Checkboxes for **Segment Cells** and **Segment Rings**.
- **Model Dropdowns**: Select weights for cell and ring models.
- **Sync from metadata** (always on): each sample is saved as **Save** saves it, so the annotated image and reference plot are redrawn when they are missing or out of date (see [9B - Batch Measure & Update](#9b-batch-measure-update)).
- **File Preview** (above the run button): what the run does to the files of each sample, following the checkboxes: a blue dot for a file it changes or may change (rendered files are redrawn if out of date), a gray circle for one it leaves as it is. Hover a file to see why (e.g. "redrawn: the rings change", or "out of date afterwards" for measurements of replaced cells or rings).
- **Run Segmentation Button**: Launches the batch worker with overall progress tracking.

---

## 5 - Edit Cells

The **Cells Layer Editor Widget** provides interactive manual editing tools to correct, split, merge, add, or erase cell lumen detections.

=== "A: Startup (Idle)"
    ![Screenshot: Cells Layer Editor Widget - Startup](../assets/user_guide/05_cells_layer_editor_startup.png)

=== "B: Vector Mode"
    ![Screenshot: Cells Layer Editor Widget - Vector Editing Startup](../assets/user_guide/05_cells_layer_editor_vector_startup.png)

=== "C: Lasso Selection"
    ![Screenshot: Cells Layer Editor Widget - Vector Editing with Lasso Delete](../assets/user_guide/05_cells_layer_editor_vector_lasso.png)

=== "D: Raster Mode"
    ![Screenshot: Cells Layer Editor Widget - Raster Editing](../assets/user_guide/05_cells_layer_editor_raster.png)

*Figure 7: Cells layer editor widget in its four operational states: (A) Startup, (B) Vector editing active, (C) Vector editing with lasso selection enabled, and (D) Raster editing mode.*

### How It Works
- **Mutual Editing Exclusion & Layer Guards**: Temporarily transfers the active `.cells` layer into an editable working state (`Cells Modification`), while automatically hiding tree-ring layers (`.rings` and `Rings Years`) as well as CWT visualization circles (`<sample>.cwt_circles`) to prevent visual clutter and accidental cross-layer modifications. Exiting editing mode automatically restores the previous visibility states.
- Supports two distinct editing paradigms:
    - **Edit As Raster**: Uses napari's native brush, paint bucket, and eraser tools directly on the label mask without geometric approximation.
        - **Brush Size Adjustment**: Adjust brush diameter smoothly between 1 and 100 px using <kbd>Ctrl</kbd> + Mouse Wheel (or trackpad scroll). Dimension slider scrolling is suspended during resizing.
    - **Edit As Vector**: Converts cell outlines into editable polygon shapes for precise vertex editing, shape adjustment, and deletion (individual shapes can be selected directly using napari's shape selection tool or via freehand lasso loops).
- **Lasso Selection & Union (OR) Behavior**: In Vector editing mode, drawing lasso loops encloses cells. Multiple overlapping lasso polygons combine (union / OR logic) rather than toggling/canceling, allowing seamless regional selection.
- **Undo Mechanism**: Supports a 50-step history stack (<kbd>Ctrl</kbd>+<kbd>Z</kbd> or **Undo Last Change** button) that snapshots polygon coordinates and shape types in Vector mode, and triggers napari's label brush history in Raster mode.
- When applied, rasterizes vectors back to label masks, fills any holes enclosed in a cell (so lumen measurements see solid cells) and updates the `.cells` layer: the image has unsaved changes, and if the cells changed, the cell measurements and CWT circles are marked out of date (measure again).
- **Customizable Tolerances & Colors**: Polygon smoothing tolerances, line widths, and display colors can be customized in [ZZ - Settings](#zz-settings) (see [Technical Reference: Visualization Settings](../reference/technical_reference.md#2-visualization-vectorization-rasterization)).

### Files and Layers Saved
- **In-Memory Modifications**: Changes made using Vector or Raster tools are committed to the in-memory `<sample>.cells` layer upon clicking **Apply Cell Changes**.
- **Saving to Disk**: **Save** in [8 - Save Cells & Rings Editing](#8-save-cells-rings-editing) saves the image: `<sample>.cells.png` and the annotated image. The cells table and `<sample>.cwt.json` of the old cells are kept, marked out of date.

### Key Controls & Options
- **Editing Mode**: Switch between `Vector` and `Raster` editing modes.
- **Edit Cells**: Enters editing mode, hides ring layers, and creates the working canvas (`Cells Modification`).
- **Lasso Select**: Checkbox (available during Vector editing) that activates a yellow `Lasso Selection` shapes layer for freehand polygon area selection.
- **Delete Selected Cells**: Deletes all cell polygons that intersect or touch the drawn lasso area, or those selected directly with the shape selection tool (can also be triggered using the <kbd>Delete</kbd> or <kbd>Backspace</kbd> key).
- **Undo Last Change**: Reverts the most recent edit (brush/eraser stroke, shape edit or lasso deletion) made during the active editing session (also available with <kbd>Ctrl</kbd>+<kbd>Z</kbd>).
- **Apply Cell Changes**: Commits edits, updates the `.cells` layer, restores layer visibility, and exits editing mode.
- **Cancel Cell Changes**: Discards pending modifications, removes the working layer, restores original layer visibility, and exits editing mode.

### Dedicated Shortcuts
For a complete summary of all shortcuts across the application, see the [Shortcuts Reference](../reference/shortcuts.md).

| Action | Dedicated Shortcut | Scope |
| :--- | :--- | :--- |
| **Adjust Brush Size** | <kbd>Ctrl</kbd> + Mouse Wheel *(macOS: <kbd>Cmd</kbd> + Wheel)* | Active in `5 - Edit cells` (Raster Mode) |
| **Delete Lasso Selection** | <kbd>Delete</kbd> or <kbd>Backspace</kbd> | Active in `5 - Edit cells` (Vector Mode) |
| **Undo Last Change** | <kbd>Ctrl</kbd> + <kbd>Z</kbd> | Active in `5 - Edit cells` |

---

## 6 - Edit Rings

The **Rings Layer Editor Widget** enables precise curation of annual tree-ring boundaries, outermost year re-numbering, fine nudging, handling of wedging rings, and targeted model-assisted re-detection.

!!! info "Automatic Background Model Downloads"
    Opening this widget checks for missing ring segmentation model weights (required for the **Rerun Ring Segmentation** feature) and downloads them automatically in the background without blocking the interface. Once downloaded, models are cached locally for subsequent use.

=== "A: Startup (Idle)"
    ![Screenshot: Rings Layer Editor Widget - Startup](../assets/user_guide/06_rings_layer_editor_startup.png)

=== "B: Vector Boundary Editing"
    ![Screenshot: Rings Layer Editor Widget - Vector Boundary Editing](../assets/user_guide/06_rings_layer_editor_vector.png)

=== "C: Lasso Vertex Deletion"
    ![Screenshot: Rings Layer Editor Widget - Lasso Vertex Deletion](../assets/user_guide/06_rings_layer_editor_lasso.png)

=== "D: Rerun Model from Year Workflow"
    ![Screenshot: Rings Layer Editor Widget - Rerun Model from Year Workflow](../assets/user_guide/06_rings_layer_editor_rerun_workflow.png)

*Figure 8: Rings layer editor widget in its four operational states: (A) Startup, (B) Vector polyline boundary editing, (C) Lasso vertex selection and deletion, and (D) Targeted model re-segmentation workflow.*

### How It Works
1. **Mutual Editing Exclusion & Layer Guards**: Enters vector polyline editing mode (`Rings Modification`) while automatically hiding cell layers (`.cells`) and CWT visualization circles (`<sample>.cwt_circles`) to prevent layer conflicts. Exiting ring editing mode automatically restores cell and CWT layer visibilities.
2. Converts the raster ring mask into continuous polyline shapes representing each ring boundary, enforcing strict left-to-right vertex ordering (`rearrange_coordinates`) and proximity-based vertex insertion to avoid self-intersecting loops.
3. Displays real-time calendar year labels (`Rings Years` overlay) along the sample.
4. Allows interactive vertex adjustments, insertion of missing boundaries, or deletion of false boundaries using napari shape tools.
5. **Fine-Positioning & Bulk Movement**:
    - **Fine Nudging (1 px)**: Press <kbd>Ctrl</kbd> + Arrow keys to nudge all selected boundary vertices by 1 pixel.
    - **Fast Nudging (10 px)**: Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + Arrow keys to nudge all selected boundary vertices by 10 pixels.
    - **Bulk Movement**: Multiple boundaries can be selected simultaneously and moved manually or with nudging operations with full transform undo tracking.
    - **Transformations**: The entire rings layer can be selected and moved manually or with nudging operations.
6. **Lasso Selection Priority on Overlapping Rings**:
    - When boundaries overlap or share coordinates, deleting vertices with the lasso tool selectively removes vertices strictly from the topmost ring boundary (highest shape index), leaving underlying boundaries intact.
7. **Adding Missing & Wedging/Incomplete Rings**:
    - **Missing Rings**: Select a ring boundary with the feature selection tool and copy-paste it; the added ring boundary will be perfectly on top.
    - **Wedging / Incomplete Rings**:
        1. Copy-paste the ring boundary that shares the common portion of the ring contour.
        2. Use the lasso tool to delete the diverging/erroneous vertices from the top ring.
        3. Extend the top ring by manually tracing the actual wedging trajectory.
8. **Undo Mechanism**:
    - Full 50-step undo history (<kbd>Ctrl</kbd>+<kbd>Z</kbd> or **Undo Last Change** button) restoring boundary geometries, calendar year metadata, deleted vertex markers, and affine transform states.
9. **Annotated Image Generation**:
    - Configurable annotated overview scans (`<sample>.annotated.jpg`) overlaid with ring boundaries, year labels, and optional semi-transparent cell lumen overlays (`cell_opacity`, `cell_fill_color`, `year_label_size`, scale factor, JPEG quality).
10. **Rerun Ring Segmentation**:
    - Re-runs the ring boundary detection AI specifically below a corrected reference ring boundary.
11. **Customizable Tolerances & Colors**:
    - Polyline smoothing tolerances, line thickness, and boundary colors can be customized in [ZZ - Settings](#zz-settings) (see [Technical Reference: Visualization Settings](../reference/technical_reference.md#2-visualization-vectorization-rasterization)).

### Files and Layers Saved
- **In-Memory Modifications**: Adding, deleting, or nudging ring boundaries updates the `<sample>.rings` labels layer and `Rings Years` text overlay upon clicking **Apply Ring Changes**, marking the `.rings` layer as modified.
- **Measurement Tables**: A new outermost year renumbers the years of the measured rings and cells; changed ring boundaries drop the ring measurements (measure again).
- **Saving to Disk**: Nothing is written until the image is saved (see [8 - Save Cells & Rings Editing](#8-save-cells-rings-editing)): `<sample>.rings.svg`, `<sample>.metadata.json`, the tables, and the annotated image and reference plot redrawn with the new years.

### Key Controls & Options
- **Last Complete Ring Year (SpinBox)**: Specifies the calendar year of the outermost complete annual ring. Supports calendar years from **`-100,000`** (prehistoric/BCE dates) up to **`9,999`** (CE).
- **Update Year**: Sets the outermost year of the image and recalculates the ring year labels in the viewer (saved with the image).
- **Edit Ring Boundaries**: Enters vector polyline editing mode and displays boundary lines.
- **Lasso Select**: Checkbox activating lasso-based vertex selection.
- **Delete Selected Ring Vertices**: Removes all boundary vertices enclosed by the lasso selection (deleting from the topmost boundary when layers overlap).
- **Undo Last Change**: Reverts the most recent shape edit, deletion, or movement (also available via <kbd>Ctrl</kbd>+<kbd>Z</kbd>).
- **Perform Visual Crossdating**: Opens the Visual Cross-Dating widget directly for the active sample (see [7 - Visual Cross-Dating](#7-visual-cross-dating)).
- **Rerun Model from Year Workflow**: Re-evaluates and automatically re-detects ring boundaries starting below a corrected reference ring boundary:
    1. **Initial Detection**: Run standard automated tree-ring segmentation on the sample (via [3A - Detect Cells & Rings](#3a-detect-cells-rings-individual-image)).
    2. **Inspect Boundaries**: Starting from the top (bark side), inspect the detected ring boundaries.
    3. **Correct Boundary Error**: If you notice a series of systematically incorrectly defined ring boundaries (e.g., jumps, jags; frequently starting from the top ring), delete the first/top erroneous boundary and manually redraw it correctly using the shape editing tools; then click **Apply Ring Changes**.
    4. **Re-enter Editing & Set Year**: Click **Edit Ring Boundaries** again and set **Rerun From Year:** to the calendar year of the manually added or corrected ring boundary.
    5. **Select Model & Re-run**: In the **Model:** dropdown, choose the ring model checkpoint (e.g., `linear_rings_conifers_v1.0.pt`) and click **Rerun Ring Segmentation**.
    6. **Iterative Re-detection**: All ring boundaries below the manually corrected ring boundary are automatically re-detected and reconstructed based on the corrected boundary geometry.
- **Apply Ring Changes**: Validates topology and updates the `.rings` layer (saved with the image).
- **Cancel Ring Changes**: Reverts to original ring boundaries and restores previous layer states.
- Saving is done with **Save** in [8 - Save Cells & Rings Editing](#8-save-cells-rings-editing).

### Dedicated Shortcuts
For a complete summary of all shortcuts across the application, see the [Shortcuts Reference](../reference/shortcuts.md).

| Action | Dedicated Shortcut | Scope |
| :--- | :--- | :--- |
| **Fine Nudge Boundary (1 px)** | <kbd>Ctrl</kbd> + <kbd>↑</kbd> / <kbd>↓</kbd> / <kbd>←</kbd> / <kbd>→</kbd> | Active in `6 - Edit rings` (Selected Boundaries) |
| **Fast Nudge Boundary (10 px)** | <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>↑</kbd> / <kbd>↓</kbd> / <kbd>←</kbd> / <kbd>→</kbd> | Active in `6 - Edit rings` (Selected Boundaries) |
| **Delete Lasso Vertices** | <kbd>3</kbd>, <kbd>Delete</kbd> or <kbd>Backspace</kbd> (napari's delete shortcut, set in the preferences) | Active in `6 - Edit rings` (Lasso Mode) |
| **Undo Last Change** | <kbd>Ctrl</kbd> + <kbd>Z</kbd> | Active in `6 - Edit rings` |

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
- Reference plot images (`<sample>.xdated_series.jpg`) are drawn when the image is saved ([8 - Save Cells & Rings Editing](#8-save-cells-rings-editing)) and by batch measurement runs in [9B - Batch Measure & Update](#9b-batch-measure-update). Applying a dating writes no files.
- They are 800 pixels high with a constant scale of **70 pixels per year**, spanning the whole (shifted) sample with a ±10-year margin, so rings outside the reference stay visible.
- The legend shows the full year span of the sample (`RXS: <sample> (<start_year>-<end_year>)`), including years beyond the reference.

### Cross-Dating Files Discovery & Folder Hierarchy Traversal

When a sample's tree-ring layer is selected in napari, the widget automatically locates associated cross-dating text files using an upward directory traversal algorithm:

1. **Starting Point**: The search begins in the directory containing the open sample's scan.
2. **Search Direction (Strictly Upward)**:
    - The search is strictly **upward** (from the sample's directory towards the root of the file system).
    - The widget does **not** search downwards into subdirectories.
3. **Search Pattern & Prefix Requirements**:
    - The search matches files using the pattern `*.crossdating.txt`.
    - **Prefixes are supported**: Because of the leading wildcard `*`, any custom prefix before the extension is detected (e.g., `rings_series.crossdating.txt`, `siteA_chronology.crossdating.txt`, or `conifer_ref.crossdating.txt`).
    - **Suffixes are NOT supported after the extension**: The file must strictly end with the configured cross-dating extension (e.g., `.crossdating.txt`). If a file has an additional suffix after the extension (e.g., `.crossdating.txt.bak`) or a different extension (such as `.csv`), it will not be matched.
4. **Upward Directory Tree Traversal Process**:
    - The widget first inspects the sample's immediate folder (`current_path.glob(pattern)`).
    - If one or more matching cross-dating files are found in that folder, search stops and those files are loaded.
    - If no matching file is found, it moves up to the parent directory (`current_path = current_path.parent`) and repeats the check.
    - The upward search continues through parent folders until matching files are found or it reaches the file system root.
    - **Architectural Workflow**: This allows placing a single global reference file at the project root directory (e.g., `<project_root>/rings_series.crossdating.txt`) to serve all samples in subfolders, or placing local reference files in specific sample subfolders (e.g., `<project_root>/SiteA/rings_series.crossdating.txt`), which automatically take priority for samples located within `SiteA`.

### Behavior When Multiple Cross-Dating Files Are Present

- **Multiple Files in the Same Directory**:
    - If two or more matching cross-dating files exist within the first directory where matches are found (e.g., `<project_root>/rings_series_site1.crossdating.txt` and `<project_root>/rings_series_site2.crossdating.txt`):
        - All of them are listed in the **File** dropdown, by file name (hover for the full path).
        - The first file is selected by default.
        - Selecting another file reads it, lists its series in the **Series** dropdown, and updates the plot and the best statistical matches.
- **Files in Different Directory Levels**:
    - Because traversal stops at the first directory containing matches, a cross-dating file located in a sample's local subfolder takes precedence over a cross-dating file located in parent or root directories.

### Files and Layers Saved
- **Nothing is written on Apply**: Clicking **Apply Year** (or **Apply & Close**) sets the sample's new outermost year and its reference series, updates the year labels on the `Rings Years` text overlay and shifts the `.rings` label indices. The image then has unsaved changes.
- **Saved with the image** ([8 - Save Cells & Rings Editing](#8-save-cells-rings-editing)): the outermost year (`rings_outmost_complete_year`) and reference series (`reference_series`) in `<sample>.metadata.json`, the measurement tables with their years renumbered, and the annotated image and reference plot redrawn. The cross-dating file path itself is not stored, enabling portable directory hierarchies.

### Key Controls & Options
- **File Dropdown**: Selects among the cross-dating files found for the sample.
- **Series Dropdown**: Selects the reference series of the file. Series with names that best match the sample name are automatically detected and prioritized at the top of the list using fuzzy name matching (for example, sample image `TORN.PISY_105_4_1` will automatically match with reference series `TORN105` in `crossdating.txt`). If a reference series was already saved for the sample in its metadata, it is preselected; otherwise, the top matching series is selected by default.
- **Compare With (Reference series / Mean of all series)**: Whether the best statistical matches are found with the selected series or with the mean of all series in the file.
- **Best Statistical Matches**: The three best positions of the sample; click one to shift the sample there.
- **Last Complete Ring Year**: The year of the sample's last ring; enter a year to move the sample there.
- **Detail View / Arrow Keys / Scroll Wheel**: Drag in the plot or press the left/right arrow keys to shift the sample by year; scroll the mouse wheel to zoom in or out on the timeline.
- **Timeline Window**: Selects the years shown: drag its edges to resize it, drag inside it to move it, click beside it to center it there, double-click the timeline to center it on the sample.
- **Width Strip Window**: Selects the ring widths (µm) shown; double-click the strip to fit them to the data again.
- **Apply Year Button**: Confirms the new dating: updates the ring years, shifts the `.rings` layer labels and sets the sample's outermost year (`rings_outmost_complete_year`) and reference series (`reference_series`), saved with the image.
- **Apply & Close Button**: Does what **Apply Year** does, then closes the cross-dating window.

---

## 8 - Save Cells & Rings Editing

The **Samples Saving Widget** shows the state of each file of the open image and saves it: everything changed since it was opened or last saved, and the overview images drawn from it. In the Manual Editing group it stays at the bottom, always in view.

![Screenshot: Samples Saving Widget](../assets/user_guide/08_samples_saving_widget.png)

*Figure 10: Samples saving widget interface.*

### How It Works
- **Everything is kept in memory until saved**: segmentation, edits, year changes, cross-dating and measurements change the open image only. An image loaded from disk starts saved.
- **Only what changed is written**, in a non-blocking background worker thread: a file is compared with the image by its content (a fingerprint), so an edit undone, or a measurement that gives the same table, leaves nothing to save. Then the overview images whose inputs changed are redrawn (an overview image missing on disk is drawn on the first save).
- Removing the image's last layer while it has unsaved changes, or an editing layer with edits not applied, asks whether to save, discard or cancel. Removing any other layer only hides it: the image keeps its content.

### File Lights
Each file of the image (scan, cells, rings, metadata, cells table, CWT circles, rings table, annotated image, reference plot) has a light, updated as the image changes; hover it for the file name and why it has that state:
- **Green dot**: saved, the file holds what the image has.
- **Yellow dot**: unsaved changes, or an overview image drawn from cells, rings or values that changed since; **Save** writes or redraws it.
- **Red dot**: out of date, made from something that changed since, and saving can't fix it:
    - the cells and rings, when the scan changed: segment again;
    - the measurement tables and CWT circles, when the cells, the rings, the spatial resolution or the sample type changed since they were measured: measure again;
    - a file without a record of what it was made from (made by an older version, not converted): segment or measure again.

    Red beats yellow, and spreads to what is made from a red file (measurements of cells that are out of date are out of date too). The file is kept as it is, and stays red after saving and reopening (see `built_from` in the [Technical Reference](../reference/technical_reference.md#3-processing-traceability)). Changing the inputs back as they were makes it green again.
- **Gray ✕**: no such file (e.g. never measured), or an overview image that can't be drawn (no scan, no rings, no cross-dating file); saving writes none.

### Files and Layers Saved
- **Cell Masks (`<sample>.cells.png`)** and **Ring Boundaries (`<sample>.rings.svg`)**: when changed.
- **Metadata (`<sample>.metadata.json`)**: when changed (outermost year, reference series, segmentation and measurement runs).
- **Measurements** (`<sample>.cells_table.csv`, `<sample>.rings_table.csv`, `<sample>.cwt.json`): written when measured. They are never removed: after the cells or ring boundaries change they are kept and marked out of date.
- **Annotated Overview Image (`<sample>.annotated.jpg`)**: redrawn when the cells, rings or year changed.
- **Reference Series Plot (`<sample>.xdated_series.jpg`)**: redrawn when the rings, year or reference series changed, against the image's reference series (else the best matching series of the cross-dating file, which is then recorded).

### Key Controls
- **Save**: Saves the open image and reports "Saved <sample>.". It is enabled when a light is yellow.

---

## 9A - Measure Cells & Rings (Individual Image)

The **Single Sample Measurements Widget** computes the full suite of Quantitative Wood Anatomy (QWA) metrics for the sample currently loaded in napari.

=== "A: Measurement Controls"
    ![Screenshot: Single Sample Measurements Widget](../assets/user_guide/09a_single_measurements_widget.png)

=== "B: In-Viewer CWT QA Layer"
    ![Screenshot: Interactive CWT Quality Assurance Overlay](../assets/user_guide/09a_cwt_qa_overlay.png)

*Figure 11: Single sample measurements and quality assurance interface: (A) Trait measurement controls and (B) Interactive CWT Quality Assurance shapes overlay in the napari viewer displaying color-coded inclusion (green)/exclusion (red) circles and hover tooltips.*

### How It Works
- Combines the `.cells` lumen mask, `.rings` boundary geometry, and spatial resolution metadata ($\mu\text{m}/\text{px}$) to compute anatomical and ring-width traits:
    - **Cell-Level Metrics**: Lumen dimensions, conduit hydraulic diameter, theoretical conductance, and cell wall thickness. See [Cell-Level Output (`.cells_table.csv`)](../reference/technical_reference.md#cell-level-output-cells_tablecsv) for complete variable definitions.
    - **Ring-Level Aggregates**: Mean ring width, cell count, cell density, conductive area percentage, Mork's index, and anatomical density. See [Ring-Level Output (`.rings_table.csv`)](../reference/technical_reference.md#ring-level-output-rings_tablecsv) for complete variable definitions.
    - **CWT Quality Control & QA Layer**: Applies multi-stage outlier and ray-artifact filtering (see [CWT Quality Control & Filtering](../reference/technical_reference.md#cell-wall-thickness-cwt-quality-control-filtering)) and generates a non-destructive `<sample>.cwt_circles` Shapes layer with color-coded circles and interactive hover tooltips (displaying Cell ID, sector, thickness, status, and filter reasons) for visual quality control.
- **Nothing is written**: the measurements are kept with the open image until it is saved ([8 - Save Cells & Rings Editing](#8-save-cells-rings-editing)).

### Files and Layers Saved
- **Saved with the image**: the cell table (`<sample>.cells_table.csv`, when **Measure Cells** is enabled), the ring table (`<sample>.rings_table.csv`, when **Measure Rings** is enabled), the CWT visualization data (`<sample>.cwt.json`) and the measurement run in `<sample>.metadata.json`. Measuring only the cells keeps the existing ring table, and the other way round.
- **CWT Circles Shapes Layer (`<sample>.cwt_circles`)**: Added to the napari viewer for interactive visual quality control; kept when the cells change (the measurements are then out of date).

??? tip "Opening measurement CSVs in Microsoft Excel or spreadsheet software?"
    ROXAS AI exports measurement CSVs using a globally invariant scientific standard (semicolon delimiter with period decimal separator) for universal reproducibility. If you are opening files in spreadsheet software with comma-decimal settings (where numbers might otherwise display with thousands-grouping like `XXX.XXX.XXX`) or wish to permanently configure Windows/Excel for automatic double-click opening, see the step-by-step guide in [CSV Table Formatting & Regional Settings](../reference/technical_reference.md#csv-table-formatting-regional-settings).

### Key Controls
- **Measure Cells / Measure Rings**: Checkboxes selecting whether to measure cell anatomical metrics, tree-ring boundary metrics, or both.
- **Check Settings Button**: Launches the Settings window (see [ZZ - Settings](#zz-settings)) as a floating widget that appears maximized with a comfortable margin on top of napari, automatically expanding and scrolling to the measurement parameters.
- **Measure Button**: Launches analysis in a background worker with an animated processing spinner and cleans non-measured edge artefacts from the cell mask. The results are unsaved until the image is saved.

---

## 9B - Batch Measure & Update

The **Batch Sample Measurements Widget** runs high-throughput anatomical trait extraction, annotated image generation, and reference plot synchronization across all samples in a project folder.

![Screenshot: Batch Sample Measurements Widget](../assets/user_guide/09b_batch_measurements_widget.png)

*Figure 12: Batch sample measurements and update interface.*

### How It Works
- Discovers all matched pairs of `.cells` and `.rings` files in the project directory.
- **Real-Time Dynamic Sync**: Listens to project directory and project file changes so that samples generated by earlier steps (such as preparation or batch segmentation) appear immediately in the file list without closing or reopening the widget.
- Each sample is read as [2/4 - Load Image(s)](#24-load-images) opens it (without adding layers), measured as [9A - Measure Cells & Rings](#9a-measure-cells-rings-individual-image) measures it, and saved as [8 - Save Cells & Rings Editing](#8-save-cells-rings-editing) saves it: the files that changed are written, and the annotated image and reference plot are redrawn when what they are drawn from changed (or they are missing).
- The image scale and sample type come from each sample's `.metadata.json`.
- With neither **Measure Cells** nor **Measure Rings** checked, the run only brings the annotated images and reference plots up to date.
- **How the Reference Plot Is Drawn**: When generating `<sample>.xdated_series.jpg`, ROXAS AI extracts the sample's measured mean ring width (`MRW`) series from `<sample>.rings_table.csv` (or calculates it from the `.rings` mask). It discovers available cross-dating files in the directory hierarchy by searching strictly upwards from the sample folder for files matching `*.crossdating.txt`. To determine which reference series to plot against:
    - If a specific reference series was previously saved in `<sample>.metadata.json` (`reference_series`), and that column exists in one of the discovered cross-dating files, it uses that stored reference series.
    - If no reference series is stored (or `reference_series` is `"NA"` or no longer present in the files), ROXAS AI automatically searches the series columns of the discovered cross-dating files for the best name match with the sample name.
    - If a matching reference series is identified, the plot is rendered and `<sample>.metadata.json` is updated with the selected `reference_series`. If no cross-dating files or matching series are found, reference plot creation is safely skipped.

### Files and Layers Saved
- **Cell Measurement Tables (`<sample>.cells_table.csv`)** and **CWT Visualization Files (`<sample>.cwt.json`)**: when **Measure Cells** is checked (with the cleaned cell mask, `<sample>.cells.png`, when the measurement changed it).
- **Ring Measurement Tables (`<sample>.rings_table.csv`)**: when **Measure Rings** is checked. The ring boundaries (`<sample>.rings.svg`) are not rewritten.
- **Annotated Overview Images (`<sample>.annotated.jpg`)** and **Reference Series Plots (`<sample>.xdated_series.jpg`)**: redrawn when they are missing or out of date, as **Save** does: after the rings, the outermost year, the reference series or the crossdating files changed.
- **Metadata (`<sample>.metadata.json`)**: the measurement timestamps and parameters, the reference series found, and the records of what each file was made from.
- The log lists, per sample, what was measured and saved.

??? tip "Opening measurement CSVs in Microsoft Excel or spreadsheet software?"
    ROXAS AI exports measurement CSVs using a globally invariant scientific standard (semicolon delimiter with period decimal separator) for universal reproducibility. If you are opening files in spreadsheet software with comma-decimal settings (where numbers might otherwise display with thousands-grouping like `XXX.XXX.XXX`) or wish to permanently configure Windows/Excel for automatic double-click opening, see the step-by-step guide in [CSV Table Formatting & Regional Settings](../reference/technical_reference.md#csv-table-formatting-regional-settings).

### Key Controls
- **Project Directory Button**: Displays and allows switching the active project directory (triggering the same global project directory selection dialog).
- **File Selection Mode**: Toggle between processing all samples and handpicking subsets (**Select individual files:**).
- **Reverse Selection**: Inverts current sample selections in the list.
- **Operation Checkboxes**:
    - **Measure Cells**: Extracts cell lumen and cell wall thickness metrics to `<sample>.cells_table.csv` and saves `<sample>.cwt.json`.
    - **Measure Rings**: Extracts ring-width and ring-level aggregate metrics to `<sample>.rings_table.csv`.
    - **Sync from metadata** (always on): each sample is saved as **Save** saves it. The annotated image and reference plot are redrawn when what they are drawn from changed (the rings, the outermost year or the reference series edited in `<sample>.metadata.json`, the crossdating files) or when they are missing. Run with both measurements unchecked to only sync.
- **Check Settings Button**: Opens the floating Settings window focused directly on the measurement parameters.
- **File Preview** (above the run button): what the run does to the files of each sample, following the checkboxes: a blue dot for a file it changes or may change (the cell mask too: measuring cleans it; the annotated image, reference plot and metadata always: they are synced), a gray circle for one it leaves as it is. Hover a file to see why.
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
7. **Remote Assets & Download Sources**:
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
