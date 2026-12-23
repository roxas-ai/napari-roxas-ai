# Quickstart: 5-Minute Walkthrough

This fast-track walkthrough guides you from raw anatomical image to measured cellular and tree-ring traits using the bundled conifer sample and the **Manual Editing Group** (`Ctrl+Shift+M`). It assumes ROXAS AI is [installed](installation.md). Each step is described in full in [Manual Editing](../user_guide/manual_editing.md).

```mermaid
flowchart TD
    S1["Step 1: Launch napari-roxas & Open Sample Data"] --> S2["Step 2: Run Deep Learning Detection (Widget 3A)"]
    S2 --> S3["Step 3: Quick Visual Verification & Curation (Widgets 5 & 6)"]
    S3 --> S4["Step 4: Extract Cell & Ring Measurements (Widget 9A)"]
```

## Step 1: Launch ROXAS AI & Open Built-in Sample Data

1. Open your terminal or conda prompt with the `roxas-ai` environment active and start the application:
   ```bash
   napari-roxas
   ```
   *This starts napari, activates the navigation shortcuts (<kbd>WASD</kbd>, <kbd>Q</kbd>/<kbd>E</kbd>), and docks the **Manual Editing Group** in the right sidebar.*
2. Navigate to the top menu: **File > Open Sample > ROXAS AI**.
3. ROXAS AI downloads the sample data on first use, then opens the conifer cross-section scan with its cells, rings, CWT circles and metadata (spatial resolution in $\text{px}/\mu\text{m}$, outermost year).

---

## Step 2: Run Deep Learning Detection

1. In the docked sidebar, locate **3A - Detect cells & rings (individual image)**.
2. Select the deep-learning models:
    - **Cells Model**: `linear_cells_conifers_v1.0.pt`; check **Use decay analysis** to leave out the cells touching decayed wood (`linear_decay_conifers_v1.0.pt`)
    - **Rings Model**: `linear_rings_conifers_v1.0.pt` (`linear_rings_angiosperms_v1.0.pt` for angiosperms)
3. Click **Run Segmentation**.

    !!! info "Automatic Model Download"
        The first time you run detection, ROXAS AI downloads the models and keeps them on your computer for all later runs.

4. The results appear as layers:
    - **`<sample>.cells`**: the detected cell lumina.
    - **`<sample>.rings`**: the annual rings between the detected boundaries.
    - **`Rings Years`**: the calendar year of each ring.

![Screenshot: Automated DL detection result](../assets/user_guide/03a_single_segmentation_widget.png)

*Figure 1: Automated cell lumen and tree-ring boundary segmentation layers.*

---

## Step 3: Quick Visual Verification & Curation

1. Navigate across the image using single-key shortcuts:
    - **Pan**: <kbd>W</kbd>, <kbd>A</kbd>, <kbd>S</kbd>, <kbd>D</kbd> or Arrow keys (hold <kbd>Shift</kbd> for fast panning at 400 px/step).
    - **Zoom**: <kbd>Q</kbd> to zoom out, <kbd>E</kbd> to zoom in ($0.25\times$ zoom step).
2. Expand **5 - Edit cells** or **6 - Edit rings** in the sidebar to make quick adjustments:
    - **Cell Editing (Raster Mode)**: Hold <kbd>Ctrl</kbd> + **Mouse Wheel** to resize the brush (1–100 px). Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> to undo any stroke.
    - **Ring Editing**: Select a boundary and press <kbd>Ctrl</kbd> + Arrow keys to nudge it by 1 pixel (or <kbd>Ctrl</kbd> + <kbd>Shift</kbd> + Arrow keys for 10 pixels). Press <kbd>Ctrl</kbd>+<kbd>Z</kbd> to undo.

All shortcuts are listed in [Shortcuts](../reference/shortcuts.md).

---

## Step 4: Extract Cell & Ring Measurements

1. In the sidebar, scroll to **9A - Measure cells & rings (individual image)**.
2. Verify that **Measure Cells** and **Measure Rings** are checked.
3. *(Optional)* Click **Check Settings** to review or customize measurement parameters and quality control thresholds.
4. Click **Measure**.
5. ROXAS AI computes the measurement tables and the CWT quality-assurance circles; they are kept with the image until you save it (**8 - Save cells & rings editing**):
    - **[`<sample>.cells_data.csv`](../reference/output_variables.md#cell-level-output-cells_datacsv)**: Lumen Area (`LA`), Cell Wall Thickness (`CWTALL`, `CWTRAD`, `CWTTAN`), Mork's Index (`RTSR`), Theoretical Hydraulic Conductance (`KH`), and Hydraulic Diameter (`DH`).
    - **[`<sample>.rings_data.csv`](../reference/output_variables.md#ring-level-output-rings_datacsv)**: Mean Ring Width (`MRW`), Cell Count (`CNO`), Mean Lumen Area (`MLA`), Cell Density (`CD`), and Relative Anatomical Density (`RWD`).
    - **[`<sample>.cwt.json`](../reference/files_and_folders.md#data-files)**: the cell wall thickness circles of sampled cells, with their status and exclusion reasons.
    - **`<sample>.cwt_circles` layer**: green (included) and red (excluded) measurement circles. Hover over any circle to see the Cell ID, wall sector, thickness ($\mu\text{m}$), status, and exclusion reason.
6. Click **Save** in **8 - Save cells & rings editing** to write them: until then, everything is kept in memory.

![Screenshot: Extracted anatomical measurement tables](../assets/user_guide/09a_single_measurements_widget.png)

*Figure 2: Single image measurement interface and extracted output tables.*

## Next Steps

- Work through your own images with the [Standard Workflow](../tutorials/workflows.md#1-standard-workflow-tree-ring-cell-anatomy-time-series).
- Process many images at once with the [Batch Processing Workflow](../tutorials/workflows.md#2-production-workflow-batch-processing-multi-sample-studies).
