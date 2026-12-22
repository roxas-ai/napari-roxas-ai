# Tutorials & Workflows

Step-by-step guides for quantitative wood anatomy (QWA) and dendrochronological analysis using ROXAS AI in napari.

!!! tip "Choosing the Right Workflow"
    - **Standard Workflow (Section 1)**: Best for detailed visual inspection, manual touch-ups of cell lumens and tree-ring boundaries, and interactive visual crossdating using the **Manual Editing Group** (`Ctrl+Shift+M`).
    - **Batch Processing Workflow (Section 2)**: Best for multi-image datasets where segmentation, measurements, quality assurance data (`.cwt.json`), and overview plots are run automatically in sequence using the **Batch Operations Group** (`Ctrl+Shift+B`).

New to ROXAS AI? Start with the [Quickstart](../getting_started/quickstart.md) on the bundled sample. Each widget is described in full in the User Guide: [Batch Operations](../user_guide/batch_operations.md), [Manual Editing](../user_guide/manual_editing.md) and [Visual Crossdating](../user_guide/crossdating.md).

---

## 1. Standard Workflow: Tree-Ring & Cell Anatomy Time Series

This comprehensive protocol describes the standard end-to-end workflow for generating publication-quality dendroclimatic and wood anatomical time series from raw microsections or surface scans.

```mermaid
flowchart TD
    P1["Step 1: Project Setup & Image Preparation (Widget 1 / Ctrl+Shift+B)"] --> P2["Step 2: Loading & Automated Segmentation (Widgets 2/4 & 3A / Ctrl+Shift+M)"]
    P2 --> P3["Step 3: High-Accuracy Lumen & Cell Wall Editing (Widget 5)"]
    P3 --> P4["Step 4: Tree-Ring Editing & Boundary Curation (Widget 6)"]
    P4 --> P5["Step 5: Visual Crossdating (Widget 7)"]
    P5 --> P6["Step 6: Save Annotations & Metadata (Widget 8)"]
    P6 --> P7["Step 7: Trait Extraction & Chronology Export (Widget 9A)"]
```

---

### Step 1: Project Setup & Image Preparation

1. Launch napari via `napari-roxas`.
2. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>B</kbd> to open the **Batch Operations Group**.
3. In **1 - Prepare project images for analysis**:
    - Select your project directory (or use **0 - Define project directory**).
    - Enter physical spatial resolution ($\text{px}/\mu\text{m}$), anatomy type (`conifer`), geometry (`linear`), and the outermost complete calendar year.
    - *(Optional)* Click **Start Processing Crossdating Files** to import reference ring-width series (`.rwl`, `.tuc` or `.txt`).
4. Click **Start Processing Image Files**. The images are renamed to `<sample>.rxs.<ext>` and get a `<sample>.metadata.json`; imported reference series are saved to `rings_series.xdating.txt`.

Details: [1 – Prepare project images](../user_guide/batch_operations.md#1-prepare-project-images-for-analysis).

---

### Step 2: Loading & Automated Segmentation

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>M</kbd> to switch to the **Manual Editing Group**.
2. In **2/4 - Load image(s)**, select your prepared image in the list and click **Load Selected Image** (or double-click it). One image is open at a time: loading another asks to save the open one if it has unsaved changes.
3. In **3A - Detect cells & rings (individual image)**, select the neural network models and click **Run Segmentation**.
4. Cell lumen masks (`<sample>.cells`), ring boundary contours (`<sample>.rings`), and the `Rings Years` calendar year text overlay will populate as interactive napari layers in the viewer.

Details: [2/4 – Load image(s)](../user_guide/manual_editing.md#24-load-images).

![Screenshot: Loaded segmentation layers](../assets/user_guide/03a_single_segmentation_widget.png)

*Figure 1: Automated cell and ring predictions visualized in napari.*

---

### Step 3: High-Accuracy Lumen & Cell Wall Editing

Refine cell lumen annotations using **5 - Edit cells** in the Manual Editing group ([details](../user_guide/manual_editing.md)).

![Screenshot: Cell layer editor raster mode](../assets/user_guide/05_cells_layer_editor_raster.png)

*Figure 2: Cell layer editor displaying raster brush/eraser controls and vector polygon conversion.*

#### Raster vs. Vector Editing Modes

| Mode | Best Used For | Tooling & Mechanics | Dedicated Shortcuts |
| :--- | :--- | :--- | :--- |
| **Raster (Pixel) Mode** | Rapid mask cleaning, separating merged cells, filling voids | Paint, erase and polygon tools operating directly on the cells layer. | <kbd>Ctrl</kbd> + Wheel (Brush size: 1–100 px)<br><kbd>Ctrl</kbd>+<kbd>Z</kbd> (Undo stroke) |
| **Vector Mode** | High-precision boundary adjustments, polygon vertex editing, batch deletion | Interactive polygon contours with vertex editing, shape addition, lasso and line selection. | <kbd>S</kbd> (Lasso select), <kbd>L</kbd> (Line select)<br><kbd>Delete</kbd> / <kbd>Backspace</kbd> (Delete selected cells)<br><kbd>Ctrl</kbd>+<kbd>Z</kbd> (Undo up to 50 operations) |

#### Core Editing Techniques
1. **Separating Merged Lumens**:
    - In Raster mode, pick the eraser, hold <kbd>Ctrl</kbd> + mouse wheel to size the brush to 3–8 px, and draw a dividing cut through the shared wall.
2. **Batch-Removing False Detections & Clearing Resin Ducts**:
    - In Vector mode, pick the **Lasso select** tool (<kbd>S</kbd>) and encircle unwanted objects (hold <kbd>Shift</kbd> to add more loops to the selection), or cross them with the **Line select** tool (<kbd>L</kbd>). Press <kbd>Delete</kbd> or <kbd>Backspace</kbd> to delete all selected cells at once.
3. **Restoring Overlooked Tracheids**:
    - In Raster mode, pick the paint brush and fill faint or damaged cell lumens.
4. **Undo History**:
    - Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> at any time to revert changes (supporting up to 50 undo steps).

![Screenshot: Lasso selection and multi-cell cleanup](../assets/user_guide/05_cells_layer_editor_vector_lasso.png)

*Figure 3: Using lasso selection in vector mode to batch-remove resin canal cells and preparation artifacts.*

---

### Step 4: Tree-Ring Editing & Boundary Curation

Expand **6 - Edit rings** in the Manual Editing group ([details](../user_guide/manual_editing.md#6-edit-rings)).

#### Boundary Curation, Nudging & Wedging Rings
- **Fine & Fast Nudging**: Select one or more ring boundaries and press <kbd>Ctrl</kbd> + Arrow keys (1 px shift) or <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + Arrow keys (10 px shift) to align boundaries perfectly along the terminal latewood tracheid row.
- **Adding Missing Rings** (years without any cells formed): Select an existing boundary, then **copy-paste** it and leave the copy exactly on top of the original. This adds a zero-width ring and keeps the calendar-year series complete. See [Manual Editing → 6 - Edit Rings](../user_guide/manual_editing.md#6-edit-rings).
- **Boundaries Not Reaching the Image Margins**: When you apply changes, ROXAS AI extends any boundary that stops short of the left or right image margin to that margin ($x=0$ or $x=\text{width}$) with a straight horizontal line. To follow the actual ring, place the outermost vertices close to both margins.
- **Handling Wedging / Incomplete Rings**:
    1. Select and **copy-paste** the existing boundary that shares the common portion of the ring boundary.
    2. Pick the **Lasso select vertices** tool (<kbd>S</kbd>) and draw a loop around the diverging section of the duplicated (topmost) ring.
    3. Press <kbd>Delete</kbd> or <kbd>Backspace</kbd>. Only the vertices of the **topmost** boundary are deleted, so the underlying shared boundary stays intact.
    4. Use the path tool to extend and accurately trace the wedging branch.
- **Updating Outermost Calendar Year**: Adjust the outermost year in the widget and click **Update Year** (supports calendar years from `-100,000` to `9,999`).
- **Undo (<kbd>Ctrl</kbd> + <kbd>Z</kbd>)**: Reverts any drawing, nudging, affine transformation, or deletion (up to 50 undo steps).

![Screenshot: Ring vector boundary editing in napari canvas](../assets/tutorials/04_ring_vector_curation_canvas.png)

*Figure 4: A ring boundary in the rings editor: the vertices selected with **Lasso select vertices** (<kbd>S</kbd>) in blue, the others in white. Drag the selection to move it, or press <kbd>Delete</kbd> to remove it.*

---

### Step 5: Visual Crossdating & Ring Synchronization

Open **Plugins > ROXAS AI > 7 - Visual crossdating** to verify ring counts and calendar year assignments against master chronologies ([details](../user_guide/crossdating.md)).

![Screenshot: Visual crossdating interface](../assets/user_guide/07_cross_dating_plotter_startup.png)

*Figure 5: Visual crossdating window showing the image's ring widths against reference series.*

1. **Where the reference series come from**:
    - ROXAS AI uses the `.xdating.txt` file in the image's folder or, if there is none, in the closest folder above it.
2. **Reference Series Selection**:
    - Select the reference series in the **Series** dropdown. Series with names matching the image name (even with slight differences in formatting or suffixes, e.g. image `TORN.PISY_105_4_1` matching reference series `TORN105`) are listed first.
3. **Inspect the Standard View ($\pm 10$ Years)**:
    - The plot opens on the image's series (red) with $\pm 10$ years on each side. The timeline below the plot shows all years; drag the edges of its window to show more or fewer years, drag inside it to move it, or scroll the mouse wheel in the main plot to zoom in and out.
4. **Shift the Series**:
    - Drag anywhere in the plot, or press the left/right arrow keys, to shift the image's series year by year. The legend updates $r$ and GLK as you go.
    - To jump to a known date, type the year of the image's last ring into **Last Complete Ring Year** (above the plot) and press **Enter**.
5. **Best Statistical Matches**:
    - The three best positions, ranked by Pearson correlation ($r$), are listed above the plot. Choose whether they are found with the **Reference series** or the **Mean of all series**, and click one to shift the series there.
6. **Confirm Dating**:
    - Click **Apply Year** to set the image's outermost complete year and reference series and shift the ring years of the `.rings` layer. **Apply & Close** does the same and closes the window. Nothing is written until the image is saved.

---

### Step 6: Saving Verified Annotations

Click **Save** in **8 - Save cells & rings editing**, at the bottom of the Manual Editing group. Its lights show which files are saved (green), unsaved or redrawn by Save (yellow), out of date until made again (red) or absent (gray ✕). See [8 – Save](../user_guide/manual_editing.md#8-save-cells-rings-editing).

- **Everything is kept in memory until saved**: segmentation, edits, year changes, crossdating and measurements. Saving writes only what changed:
    - `.cells.png`, `.rings.svg` and `.metadata.json`;
    - the measurement tables and `.cwt.json` (kept, and shown out of date, when the cells or ring boundaries changed after measuring);
    - `<sample>.annotated.jpg` and `<sample>.xdated_series.jpg`, redrawn when what they show changed.
- Removing the image's last layer while it has unsaved changes asks whether to save them first; removing other layers keeps the image's content.

![Screenshot: Save editing dialog](../assets/user_guide/08_samples_saving_widget.png)

*Figure 6: Saving finalized annotation layers to disk.*

---

### Step 7: Anatomical Traits Extraction & Chronology Export

1. In the Manual Editing group, scroll to **9A - Measure cells & rings (individual image)**.
2. Check **Measure Cells** and/or **Measure Rings**.
3. *(Optional)* Click **Check Settings** to review or customize measurement parameters and quality control thresholds.
4. Click **Measure**.
5. ROXAS AI measures the cells and rings (see [Measurement Methods](../reference/measurement_methods.md)) and removes cells at the image edge that cannot be measured. The tables and quality assurance data are kept with the image; click **Save** to write them:
    - **[`<sample>.cells_data.csv`](../reference/output_variables.md#cell-level-output-cells_datacsv)**: Individual cell metrics (`CID`, `YEAR`, `LA`, `CWTRAD`, `CWTTAN`, `CWTALL`, `RTSR`, `KH`, `DH`).
    - **[`<sample>.rings_data.csv`](../reference/output_variables.md#ring-level-output-rings_datacsv)**: Ring summary metrics (`YEAR`, `MRW`, `CNO`, `MLA`, `CD`, `CWTALL`, `RWD`, `RCTA`).
    - **[`<sample>.cwt.json`](../reference/files_and_folders.md#data-files)**: the cell wall thickness quality-assurance circles with their thickness values, inclusion/exclusion status and exclusion reasons.
    - **`<sample>.cwt_circles` layer**: the circles in the viewer, with tooltips showing Cell ID, sector, thickness ($\mu\text{m}$), status, and exclusion reason.

=== "A: Measurement Controls"
    ![Screenshot: Final measurement tables and visual summary](../assets/user_guide/09a_single_measurements_widget.png)

=== "B: In-Viewer CWT QA Layer"
    ![Screenshot: In-viewer trait extraction and CWT QA circles overlay](../assets/tutorials/07_traits_extraction_canvas.png)

*Figure 7: Single image trait extraction and quality assurance: (A) Measurement control panel and (B) In-viewer CWT circles overlay with hover tooltips alongside extracted feature tables.*

---

## 2. Production Workflow: Batch Processing Multi-Sample Studies

When analyzing dozens or hundreds of wood sections, the Batch Operations group detects and measures all images of a project in one go, and keeps their files consistent ([details](../user_guide/batch_operations.md)).

```mermaid
flowchart TD
    B1["1. Batch Preparation (Widget 1 / Ctrl+Shift+B)"] --> B2["2. Batch AI Detection (Widget 3B)"]
    B2 --> B3["3. Targeted Quality Control (Group Ctrl+Shift+M)"]
    B3 --> B4["4. Batch Measure & Synchronize (Widget 9B)"]
```

---

### Step 1: Batch Preparation & Standardization

1. Organize raw cross-section scans into your project folder.
2. Launch `napari-roxas` and press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>B</kbd> to open the **Batch Operations Group**.
3. In **1 - Prepare project images for analysis**:
    - Select your project directory (or use **0 - Define project directory**).
    - Assign spatial resolution ($\text{px}/\mu\text{m}$), sample type, and geometry, once per image or for all remaining images at once.
    - Import reference crossdating series if available.
4. Click **Start Processing Image Files** to rename the images (`<sample>.rxs.<ext>`) and create `<sample>.metadata.json` for the entire dataset.

---

### Step 2: Batch Cell & Ring Segmentation

1. In the same batch container, scroll to **3B - Batch detect cells & rings**.
2. The image list is updated automatically after 1 – Prepare has finished, so newly prepared images appear in it.
3. Select your deep-learning models (`linear_cells_conifers_v1.0.pt` and `linear_rings_conifers_v1.0.pt`).
4. Click **Run Segmentation**.
5. The images are processed one after the other in the background; for each, `<sample>.cells.png` and `<sample>.rings.svg` are written.

---

### Step 3: Targeted Quality Control

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>M</kbd> to switch to the **Manual Editing Group**.
2. In **2/4 - Load image(s)**, go through the images to inspect the automated detection.
3. Perform targeted curation as needed:
    - **5 - Edit cells**: In Vector mode, select with the lasso (<kbd>S</kbd>) and press <kbd>Delete</kbd> to batch-remove resin canal cells or preparation defects.
    - **6 - Edit rings**: Nudge boundaries (<kbd>Ctrl</kbd>+Arrows), add missing rings, or curate wedging rings.
    - **7 - Visual crossdating**: Verify ring counts and synchronize calendar dating against master chronologies.
4. Click **Save** in **8 - Save cells & rings editing** to save your corrections.

---

### Step 4: Automated Batch Measurement & File Synchronization

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>B</kbd> to return to the **Batch Operations Group**.
2. In **9B - Batch measure & update**:
    - Check **Measure Cells** and **Measure Rings**.
    - Each image is saved as **Save** saves an open image: the measurement tables and `.cwt.json` are written, and the annotated images (`.annotated.jpg`) and crossdating plots (`.xdated_series.jpg`) are redrawn when they are out of date, so they always match the measurements.
    - **Crossdating plots**: each image uses the crossdating file in its folder or the closest folder above it, and is plotted against its confirmed reference series or, if none, the series whose name best matches the image name.
3. Click **Measure & Update**.
4. All selected images are processed; `.cells_data.csv`, `.rings_data.csv`, `.cwt.json`, `.annotated.jpg` and `.xdated_series.jpg` are written next to each image.

A project folder after batch processing (one image shown):

```text
Site_A/
├── rings_series.xdating.txt         reference series (from 1 - Prepare)
└── Species_XYZ/
    ├── XYZ_1_1.rxs.jpg              scan
    ├── XYZ_1_1.metadata.json        metadata
    ├── XYZ_1_1.cells.png            cells (3B)
    ├── XYZ_1_1.rings.svg            ring boundaries (3B)
    ├── XYZ_1_1.cells_data.csv       cell measurements (9B)
    ├── XYZ_1_1.rings_data.csv       ring measurements (9B)
    ├── XYZ_1_1.cwt.json             CWT circles (9B)
    ├── XYZ_1_1.annotated.jpg        annotated image
    └── XYZ_1_1.xdated_series.jpg    crossdating plot
```

All files are described in [Files & Folders](../reference/files_and_folders.md).
