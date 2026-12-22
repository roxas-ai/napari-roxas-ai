# Tutorials & Workflows

Step-by-step guides for quantitative wood anatomy (QWA) and dendrochronological analysis using ROXAS AI in napari.

!!! tip "Choosing the Right Workflow"
    - **Interactive / Single-Sample Workflow (Section 1 & 2)**: Best for detailed visual inspection, manual touch-ups of cell lumens and tree-ring boundaries, and interactive visual cross-dating using the **Manual Editing Group** (`Ctrl+Shift+M`).
    - **Batch Processing Workflow (Section 3)**: Best for multi-sample datasets where segmentation, measurements, quality assurance data (`.cwt.json`), and overview plots are run automatically in sequence using the **Batch Operations Group** (`Ctrl+Shift+B`).

---

## 1. Quickstart: 5-Minute Single Sample Walkthrough

This fast-track walkthrough guides you from raw anatomical image to measured cellular and tree-ring traits using the bundled conifer sample and the **Manual Editing Group** (`Ctrl+Shift+M`).

```mermaid
flowchart TD
    S1["Step 1: Launch napari-roxas & Open Sample Data"] --> S2["Step 2: Run Deep Learning Detection (Widget 3A)"]
    S2 --> S3["Step 3: Quick Visual Verification & Curation (Widgets 5 & 6)"]
    S3 --> S4["Step 4: Extract Cell & Ring Measurements (Widget 9A)"]
```

### Step 1: Launch ROXAS AI & Open Built-in Sample Data

1. Open your terminal or conda prompt with the `roxas-ai` environment active and start the application:
   ```bash
   napari-roxas
   ```
   *This starts napari, registers viewport navigation shortcuts (<kbd>WASD</kbd>, <kbd>Q</kbd>/<kbd>E</kbd>), and docks the **Manual Editing Group** in the right sidebar.*
2. Navigate to the top menu: **File > Open Sample > ROXAS AI**.
3. ROXAS AI downloads the sample data on first use, then opens the conifer cross-section scan with its cells, rings, CWT circles and metadata (spatial resolution in $\text{px}/\mu\text{m}$, outermost year).

![Screenshot: Built-in sample loaded in napari](../assets/user_guide/02_samples_loading_widget.png)

*Figure 1: Conifer sample dataset loaded into the napari viewer.*

---

### Step 2: Run Deep Learning Detection

1. In the docked sidebar, locate **3A - Detect cells & rings (individual image)**.
2. Select the deep-learning models:
    - **Cells Model**: `linear_cells_conifers_v1.0.pt`; check **Use decay analysis** to leave out the cells touching decayed wood (`linear_decay_conifers_v1.0.pt`)
    - **Rings Model**: `linear_rings_conifers_v1.0.pt` (Iterative boundary regression; `linear_rings_angiosperms_v1.0.pt` for angiosperms)
3. Click **Run Segmentation**.

   !!! info "Automatic Model Weights Download"
       If you are running segmentation for the first time, ROXAS AI automatically downloads pre-trained model weights in the background and caches them locally for all subsequent runs.

4. Deep-learning inference populates the interactive napari layers:
    - **`<sample>.cells`**: Labeled cell lumen instances (`Labels` layer).
    - **`<sample>.rings`**: Labeled annual tree-ring bands and boundaries (`Labels` layer).
    - **`Rings Years`**: Persistent calendar year text overlay along detected boundaries (`Points` layer).

![Screenshot: Automated DL detection result](../assets/user_guide/03a_single_segmentation_widget.png)

*Figure 2: Automated cell lumen and tree-ring boundary segmentation layers.*

---

### Step 3: Quick Visual Verification & Curation

1. Navigate across the sample using single-key shortcuts:
    - **Pan**: <kbd>W</kbd>, <kbd>A</kbd>, <kbd>S</kbd>, <kbd>D</kbd> or Arrow keys (hold <kbd>Shift</kbd> for fast panning at 400 px/step).
    - **Zoom**: <kbd>Q</kbd> to zoom out, <kbd>E</kbd> to zoom in ($0.25\times$ zoom step).
2. Expand **5 - Edit cells** or **6 - Edit rings** in the sidebar to make quick adjustments:
    - **Cell Editing (Raster Mode)**: Hold <kbd>Ctrl</kbd> + **Mouse Wheel** to dynamically resize the brush (1–100 px). Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> to undo any stroke.
    - **Ring Editing**: Select a boundary and press <kbd>Ctrl</kbd> + Arrow keys to nudge it by 1 pixel (or <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + Arrow keys for 10 pixels). Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> to undo.

---

### Step 4: Extract Cell & Ring Measurements

1. In the sidebar, scroll to **9A - Measure cells & rings (individual image)**.
2. Verify that **Measure Cells** and **Measure Rings** are checked.
3. *(Optional)* Click **Check Settings** to review or customize measurement parameters and quality control thresholds.
4. Click **Measure**.
5. The measurement engine computes the semicolon-delimited CSV tables and CWT quality assurance data, saved with the image (**8 - Save cells & rings editing**):
    - **[`<sample>.cells_data.csv`](../reference/technical_reference.md#cell-level-output-cells_datacsv)**: Lumen Area (`LA`), Cell Wall Thickness (`CWTALL`, `CWTRAD`, `CWTTAN`), Mork's Index (`RTSR`), Theoretical Hydraulic Conductance (`KH`), and Hydraulic Diameter (`DH`).
    - **[`<sample>.rings_data.csv`](../reference/technical_reference.md#ring-level-output-rings_datacsv)**: Mean Ring Width (`MRW`), Cell Count (`CNO`), Mean Lumen Area (`MLA`), Cell Density (`CD`), and Relative Anatomical Density (`RWD`).
    - **[`<sample>.cwt.json`](../reference/technical_reference.md#data-metadata-files)**: Circle geometries, wall thickness values, inclusion/exclusion status, and filter reasons for sampled cells.
    - **`<sample>.cwt_circles` Shapes Layer**: Non-destructive viewer layer displaying green (included) and red (excluded) measurement circles. Hover over any circle to view an interactive tooltip with Cell ID, wall sector, thickness ($\mu\text{m}$), status, and exclusion reason.
6. Click **Save** in **8 - Save cells & rings editing** to write them: until then, everything is kept in memory.

![Screenshot: Extracted anatomical measurement tables](../assets/user_guide/09a_single_measurements_widget.png)

*Figure 3: Single sample measurement interface and extracted output tables.*

---

## 2. Standard Workflow: Tree-Ring & Cell Anatomy Time Series

This comprehensive protocol describes the standard end-to-end workflow for generating publication-quality dendroclimatic and wood anatomical time series from raw microsections or surface scans.

```mermaid
flowchart TD
    P1["Step 1: Project Setup & Image Preparation (Widget 1 / Ctrl+Shift+B)"] --> P2["Step 2: Loading & Automated Segmentation (Widgets 2/4 & 3A / Ctrl+Shift+M)"]
    P2 --> P3["Step 3: High-Accuracy Lumen & Cell Wall Editing (Widget 5)"]
    P3 --> P4["Step 4: Tree-Ring Editing & Boundary Curation (Widget 6)"]
    P4 --> P5["Step 5: Visual Cross-Dating (Widget 7)"]
    P5 --> P6["Step 6: Save Annotations & Metadata (Widget 8)"]
    P6 --> P7["Step 7: Trait Extraction & Chronology Export (Widget 9A)"]
```

---

### Step 1: Project Setup & Image Preparation

1. Launch napari via `napari-roxas`.
2. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>B</kbd> to open the **Batch Operations Group**.
3. In **1 - Prepare project images for analysis**:
    - Select your project directory (or use **0 - Define project directory**).
    - Enter physical spatial resolution ($\text{px}/\mu\text{m}$ or $\mu\text{m}/\text{px}$), anatomy type (`conifer`), geometry (`linear`), and the outermost complete calendar year.
    - *(Optional)* Click **Start Processing Crossdating Files** to import reference ring-width chronologies (`.rwl`, `.tuc`, or tabular `.txt`/`.csv`). Series names of up to 8 characters are parsed automatically.
4. Click **Start Processing Image Files**. The images are standardized to `<sample>.rxs.<ext>`, initialized with `<sample>.metadata.json`, and parsed reference chronologies saved to `rings_series.xdating.txt`.

---

### Step 2: Loading & Automated Segmentation

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>M</kbd> to switch to the **Manual Editing Group**.
2. In **2/4 - Load image(s)**, select your prepared sample in the list and click **Load Selected Image** (or double-click it). One image is open at a time: loading another asks to save the open one if it has unsaved changes.
3. In **3A - Detect cells & rings (individual image)**, select the neural network models and click **Run Segmentation**.
4. Cell lumen masks (`<sample>.cells`), ring boundary contours (`<sample>.rings`), and the `Rings Years` calendar year text overlay will populate as interactive napari layers in the viewer.

![Screenshot: Loaded segmentation layers](../assets/user_guide/03a_single_segmentation_widget.png)

*Figure 4: Automated cell and ring predictions visualized in napari.*

---

### Step 3: High-Accuracy Lumen & Cell Wall Editing

Refine cell lumen annotations using **5 - Edit cells** in the Manual Editing group.

![Screenshot: Cell layer editor raster mode](../assets/user_guide/05_cells_layer_editor_raster.png)

*Figure 5: Cell layer editor displaying raster brush/eraser controls and vector polygon conversion.*

#### Raster vs. Vector Editing Modes

| Mode | Best Used For | Tooling & Mechanics | Dedicated Shortcuts |
| :--- | :--- | :--- | :--- |
| **Raster (Pixel) Mode** | Rapid mask cleaning, separating merged cells, filling voids | Paint, erase and polygon tools operating directly on the label raster. | <kbd>Ctrl</kbd> + Wheel (Brush size: 1–100 px)<br><kbd>Ctrl</kbd>+<kbd>Z</kbd> (Undo stroke) |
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

*Figure 6: Using lasso selection in vector mode to batch-remove resin canal cells and preparation artifacts.*

---

### Step 4: Tree-Ring Editing & Boundary Curation

Expand **6 - Edit rings** in the Manual Editing group.

#### Boundary Curation, Nudging & Wedging Rings
- **Fine & Fast Nudging**: Select one or more ring boundaries and press <kbd>Ctrl</kbd> + Arrow keys (1 px shift) or <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + Arrow keys (10 px shift) to align boundaries perfectly along the terminal latewood tracheid row.
- **Adding Missing Rings** (years without any cells formed): Select an existing boundary, then **copy-paste** it and leave the copy exactly on top of the original. This adds a zero-width ring and keeps the calendar-year series complete. See [Manual Editing → 6 - Edit Rings](../user_guide/manual_editing.md#6-edit-rings).
- **Boundaries Not Reaching the Image Margins**: When you apply changes, ROXAS AI extends any boundary that stops short of the left or right image margin to that margin ($x=0$ or $x=\text{width}$) with a straight horizontal line. To follow the actual ring, place the outermost vertices close to both margins.
- **Handling Wedging / Incomplete Rings**:
    1. Select and **copy-paste** the existing boundary that shares the common portion of the ring boundary.
    2. Pick the **Lasso select vertices** tool (<kbd>S</kbd>) and draw a loop around the diverging section of the duplicated (topmost) ring.
    3. Press <kbd>Delete</kbd> or <kbd>Backspace</kbd>. ROXAS AI's top-priority lasso logic deletes vertices **strictly from the topmost ring**, keeping the underlying shared boundary completely intact.
    4. Use the path tool to extend and accurately trace the wedging branch.
- **Updating Outermost Calendar Year**: Adjust the outermost year in the widget and click **Update Year** (supports calendar years from `-100,000` to `9,999`).
- **Undo (<kbd>Ctrl</kbd> + <kbd>Z</kbd>)**: Reverts any drawing, nudging, affine transformation, or deletion (up to 50 undo steps).

![Screenshot: Ring vector boundary editing in napari canvas](../assets/tutorials/04_ring_vector_curation_canvas.png)

*Figure 7: A ring boundary in the rings editor: the vertices selected with **Lasso select vertices** (<kbd>S</kbd>) in blue, the others in white. Drag the selection to move it, or press <kbd>Delete</kbd> to remove it.*

---

### Step 5: Visual Cross-Dating & Ring Synchronization

Open **Plugins > ROXAS AI > 7 - Visual crossdating** to verify ring counts and calendar year assignments against master chronologies.

![Screenshot: Visual cross-dating interface](../assets/user_guide/07_cross_dating_plotter_startup.png)

*Figure 8: Visual cross-dating plotter showing sample ring widths synchronized against reference series.*

1. **Automatic File Discovery & Upward Traversal**:
    - The plotter searches strictly upwards from the sample folder through parent project directories to auto-discover all available `.xdating.txt` files.
2. **Reference Series Selection**:
    - Select the reference series in the **Series** dropdown. Series with names matching the sample name (even with slight differences in formatting or suffixes, e.g. sample `TORN.PISY_105_4_1` matching reference series `TORN105`) are prioritized and listed first.
3. **Inspect the Standard View ($\pm 10$ Years)**:
    - The plot opens on the sample (red) with $\pm 10$ years on each side. The timeline below the plot shows all years; drag the edges of its window to show more or fewer years, drag inside it to move it, or scroll the mouse wheel in the main plot to zoom in and out.
4. **Shift the Sample**:
    - Drag anywhere in the plot, or press the left/right arrow keys, to shift the sample year by year. The legend updates $r$ and GLK as you go.
    - To jump to a known date, type the year of the sample's last ring into **Last Complete Ring Year** (above the plot) and press **Enter**.
5. **Best Statistical Matches**:
    - The three best positions, ranked by Pearson correlation ($r$), are listed above the plot. Choose whether they are found with the **Reference series** or the **Mean of all series**, and click one to shift the sample there.
6. **Confirm Dating**:
    - Click **Apply Year** to set the sample's outermost complete year and reference series and shift the ring years of the `.rings` layer. **Apply & Close** does the same and closes the window. Nothing is written until the image is saved.

---

### Step 6: Saving Verified Annotations

Click **Save** in **8 - Save cells & rings editing**, at the bottom of the Manual Editing group. Its lights show which files are saved (green), unsaved or redrawn by Save (yellow), out of date until made again (red) or absent (gray ✕).

- **Everything is kept in memory until saved**: segmentation, edits, year changes, cross-dating and measurements. Saving writes only what changed:
    - `.cells.png`, `.rings.svg` and `.metadata.json`;
    - the measurement tables and `.cwt.json` (kept, and shown out of date, when the cells or ring boundaries changed after measuring);
    - `<sample>.annotated.jpg` and `<sample>.xdated_series.jpg`, redrawn from what changed.
- Removing the image's last layer while it has unsaved changes asks whether to save them first; removing other layers keeps the image's content.

![Screenshot: Save editing dialog](../assets/user_guide/08_samples_saving_widget.png)

*Figure 9: Saving finalized annotation layers to disk.*

---

### Step 7: Anatomical Traits Extraction & Chronology Export

1. In the Manual Editing group, scroll to **9A - Measure cells & rings (individual image)**.
2. Check **Measure Cells** and/or **Measure Rings**.
3. *(Optional)* Click **Check Settings** to review or customize measurement parameters and quality control thresholds.
4. Click **Measure**.
5. The measurement engine computes anatomical traits via CWT and wall profiling and cleans non-measured edge artefacts. Its tables and quality assurance data are kept with the image; click **Save** to write them:
    - **[`<sample>.cells_data.csv`](../reference/technical_reference.md#cell-level-output-cells_datacsv)**: Individual cell metrics (`CID`, `YEAR`, `LA`, `CWTRAD`, `CWTTAN`, `CWTALL`, `RTSR`, `KH`, `DH`).
    - **[`<sample>.rings_data.csv`](../reference/technical_reference.md#ring-level-output-rings_datacsv)**: Ring summary metrics (`YEAR`, `MRW`, `CNO`, `MLA`, `CD`, `CWTALL`, `RWD`, `RCTA`).
    - **[`<sample>.cwt.json`](../reference/technical_reference.md#data-metadata-files)**: Exported CWT quality assurance dataset containing circle coordinates, wall thickness values, inclusion/exclusion flags, and exclusion reasons.
    - **`<sample>.cwt_circles` Shapes Layer**: Interactive viewer layer with hover tooltips displaying Cell ID, sector, thickness ($\mu\text{m}$), status, and exclusion reason for visual QA inspection.

=== "A: Measurement Controls"
    ![Screenshot: Final measurement tables and visual summary](../assets/user_guide/09a_single_measurements_widget.png)

=== "B: In-Viewer CWT QA Layer"
    ![Screenshot: In-viewer trait extraction and CWT QA circles overlay](../assets/tutorials/07_traits_extraction_canvas.png)

*Figure 10: Single sample trait extraction and quality assurance: (A) Measurement control panel and (B) In-viewer CWT circles overlay with hover tooltips alongside extracted feature tables.*

---

## 3. Production Workflow: Batch Processing Multi-Sample Studies

When analyzing dozens or hundreds of wood sections, ROXAS AI provides an automated batch processing pipeline to maximize throughput while guaranteeing complete file synchronization across all sample folders.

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
    - Batch-assign physical spatial resolution ($\text{px}/\mu\text{m}$), sample type, and geometry across all matching images.
    - Import reference cross-dating chronologies if available.
4. Click **Start Processing Image Files** to standardize filenames (`<sample>.rxs.<ext>`) and initialize `<sample>.metadata.json` across the entire dataset.

---

### Step 2: Batch Cell & Ring Segmentation

1. In the same batch container, scroll to **3B - Batch detect cells & rings**.
2. **Real-Time Dynamic Sync**: The widget automatically listens to the project directory so all newly prepared samples appear immediately in the file list.
3. Select your deep-learning models (`linear_cells_conifers_v1.0.pt` and `linear_rings_conifers_v1.0.pt`).
4. Click **Run Segmentation**.
5. The multi-threaded background queue processes each sample sequentially, creating `<sample>.cells.png` and `<sample>.rings.svg` without loading full-resolution images into memory.

---

### Step 3: Targeted Quality Control

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>M</kbd> to switch to the **Manual Editing Group**.
2. In **2/4 - Load image(s)**, iterate through samples to inspect automated predictions.
3. Perform targeted curation as needed:
    - **5 - Edit cells**: In Vector mode, select with the lasso (<kbd>S</kbd>) and press <kbd>Delete</kbd> to batch-remove resin canal cells or preparation defects.
    - **6 - Edit rings**: Nudge boundaries (<kbd>Ctrl</kbd>+Arrows), add missing rings, or curate wedging rings.
    - **7 - Visual cross-dating**: Verify ring counts and synchronize calendar dating against master chronologies.
4. Click **Save** in **8 - Save cells & rings editing** to persist curated layers.

---

### Step 4: Automated Batch Measurement & File Synchronization

1. Press <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + <kbd>B</kbd> to return to the **Batch Operations Group**.
2. In **9B - Batch measure & update**:
    - Check **Measure Cells** and **Measure Rings**.
    - Each sample is saved as **Save** saves an open image: the measurement tables and `.cwt.json` are written, and the annotated images (`.annotated.jpg`) and reference plots (`.xdated_series.jpg`) are redrawn when they are out of date, so they always match the measurements.
    - **Reference Plot Auto-Generation**: ROXAS AI automatically searches upwards through the directory tree for cross-dating files and matches sample stems to reference chronologies (or uses the validated `reference_series` in metadata).
3. Click **Measure & Update**.
4. The batch engine executes across all samples, writing `.cells_data.csv`, `.rings_data.csv`, `.cwt.json`, `.annotated.jpg`, and `.xdated_series.jpg` directly to each sample folder.

A sample folder after batch processing (one sample shown):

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
    └── XYZ_1_1.xdated_series.jpg    xDating plot
```
