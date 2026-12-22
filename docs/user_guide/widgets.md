# User Guide: Widgets & Tools

**ROXAS AI** provides tools for preparing, editing and measuring wood cross-section images in napari. Most work is organized into the **Manual Editing** and **Batch Operations** groups.

Widgets are available from the napari **Plugins > ROXAS AI** menu and are numbered in their typical workflow order. The numbered menu entries for group-member widgets are the groups' individual parts; for the intended workflows, use the groups.

---

## Launch ROXAS AI

To launch napari with the Manual Editing group ready:

1. Open the terminal in which you installed ROXAS AI: on Windows, the **Miniforge Prompt** (or **Anaconda Prompt** if you use Miniconda); on macOS and Linux, the Terminal.
2. Activate the `roxas-ai` environment:
    ```bash
    conda activate roxas-ai
    ```
3. Start ROXAS AI:
    ```bash
    napari-roxas
    ```

If `napari-roxas` is not found, the environment is not active; see [Installation](../getting_started/installation.md#step-2-create-activate-the-environment).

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
- **Image**: one anatomical image with all its result files. Some dialogs and file names call it a *sample*. It is prepared by [1 – Prepare project images](batch_operations.md#1-prepare-project-images-for-analysis) as `<sample>.rxs.<ext>`. All its files sit next to it and share its name: `<sample>.metadata.json` (sample information), `<sample>.cells.png` and `<sample>.rings.svg` (detected cells and ring boundaries), `<sample>.cells_data.csv`, `<sample>.rings_data.csv` and `<sample>.cwt.json` (measurements), and the overview images `<sample>.annotated.jpg` and `<sample>.xdated_series.jpg`. See [Files & Folders](../reference/files_and_folders.md).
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
| **ZZ – Settings** | Review and change application settings. | [Settings](settings.md) |

For keyboard and mouse controls, see the [Shortcuts Reference](../reference/shortcuts.md).
