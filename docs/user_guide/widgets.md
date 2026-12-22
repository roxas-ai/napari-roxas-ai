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

Use **Manual Editing** to work on one image at a time. Its workflow is **2/4 – Load image(s)**, **3A – Detect cells & rings**, **5 – Edit cells**, **6 – Edit rings**, and **9A – Measure cells & rings**; **8 – Save cells & rings editing** stays at the bottom of the group.

Use **Batch Operations** to prepare and process multiple images with **1 – Prepare project images**, **3B – Batch detect cells & rings**, and **9B – Batch measure & update**.

=== "Manual Editing Group (Ctrl+Shift+M)"
    ![Screenshot: Manual Editing Workflow Group](../assets/user_guide/00_manual_editing_group_sidebar.png)

=== "Batch Operations Group (Ctrl+Shift+B)"
    ![Screenshot: Batch Operations Workflow Group](../assets/user_guide/00_batch_operations_group_sidebar.png)

*Figure 1: Workflow widget groups docked in the napari right sidebar: (A) Manual Editing Group and (B) Batch Operations Group.*

---

## Key Concepts

- **Project directory**: the folder holding your images and results. All widgets work in it and its subfolders. Set it with [0 – Define Project Directory](project_directory.md).
- **Image**: one anatomical image with all its result files. Some dialogs and file names call it a *sample*. It is prepared by [1 – Prepare project images](batch_operations.md#1-prepare-project-images-for-analysis) as `<sample>.rxs.<ext>`. All its files sit next to it and share its name: `<sample>.metadata.json` (sample information), `<sample>.cells.png` and `<sample>.rings.svg` (detected cells and ring boundaries), `<sample>.cells_data.csv`, `<sample>.rings_data.csv` and `<sample>.cwt.json` (measurements), and the overview images `<sample>.annotated.jpg` and `<sample>.xdated_series.jpg`. See [File Formats](../reference/technical_reference.md#file-formats).
- **Nothing is written until you save**: in the Manual Editing group, detection, edits, dating and measurements change the open image only. **Save** writes them. The batch widgets save each image when they are done with it.
- **File lights**: the Save footer shows one light per file of the open image: green (up to date), yellow (to be saved), red (out of date: repeat detection or measurement), gray (no file). See [8 – Save](manual_editing.md#8-save-cells-rings-editing).

---

## Widget Map

| Workflow or tool | Purpose | Guide |
| :--- | :--- | :--- |
| **0 – Define project directory** | Choose the active project folder; convert projects from older versions. | [Project Directory](project_directory.md) |
| **Batch Operations** | Prepare, detect and measure multiple images. | [Batch Operations](batch_operations.md): [1 – Prepare](batch_operations.md#1-prepare-project-images-for-analysis), [3B – Batch detect](batch_operations.md#3b-batch-detect-cells-rings), [9B – Batch measure](batch_operations.md#9b-batch-measure-update) |
| **Manual Editing** | Load, detect, edit and measure one image at a time; save from the group footer. | [Manual Editing](manual_editing.md) |
| **7 – Visual Crossdating** | Import reference series, compare an image's ring widths with them and adjust its dating. | [Visual Crossdating](crossdating.md) |
| **ZZ – Settings** | Review and change application settings. | [ZZ – Settings](#zz-settings) |

For keyboard and mouse controls, see the [Shortcuts Reference](../reference/shortcuts.md).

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
