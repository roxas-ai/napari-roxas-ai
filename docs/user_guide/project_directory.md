# 0 - Define Project Directory

The project directory is the folder that holds your anatomical images, their metadata and the analysis results. All ROXAS AI widgets work in this folder and its subfolders. Set it before you prepare, load, detect or measure images.

![Screenshot: Project Directory Selector](../assets/user_guide/00_define_project_directory.png)

*Figure 1: Project directory selection dialog.*

## What to Do

1. Open **Plugins > ROXAS AI > 0 - Define project directory**, or click the **Project Directory** button in [1 - Prepare project images](batch_operations.md#1-prepare-project-images-for-analysis), [2/4 - Load image(s)](manual_editing.md#24-load-images), [3B - Batch detect cells & rings](batch_operations.md#3b-batch-detect-cells-rings) or [9B - Batch measure & update](batch_operations.md#9b-batch-measure-update). All of them open the same folder browser.
2. Select the project folder and confirm.

## What You Get

- A notification shows the chosen folder.
- All widgets switch to the new folder at once, and their file lists are updated.
- The folder is remembered for the next session.

If the remembered folder can no longer be opened at startup (for example, it was moved or deleted, or a network drive is not connected), ROXAS AI shows a warning and the project directory is shown as *Not set*. Choose the folder again.

## Converting Projects from Older Versions

Older versions of ROXAS AI stored an image's files differently: the rings as an image (`.rings.tif`) with their boundaries in the rings table, older names for some sample information, and file names that could be changed in the settings. When the selected project directory holds such images, a dialog opens before the project can be used:

- **Old file names**: the endings that older versions added to each image's name, prefilled with their defaults (`.scan`, `.metadata.json`, `.cells.png`, `.cells_table.csv`, `.rings.tif`, `.rings_table.csv`, `.cwt.json`, `_annotated.jpg`, `_ReferenceSeries.jpg`). If you changed them in an older version, enter your names here; the number of images to convert updates as you type.
- **Convert**: converts every old image of the project, with a progress bar. Each image's ring boundaries are stored in `<sample>.rings.svg`, its rings table keeps the measurements only (no rings table is kept if the rings were never measured), and its information gets today's names. The converted files are shown as saved. The annotated image and the crossdating plot are redrawn the next time you save the image.
- **Choose another directory**: leaves the project as it is and opens the folder browser again. The old project is offered for conversion again when you select it as project directory. After a restart with the old project still selected, choose another directory first, then select the old project again.

!!! warning "Back up first"
    The conversion makes no backup. Back up important work before converting.

An image that fails to convert is left exactly as it was and is listed with the reason in the summary at the end; the other images are converted.

In Depth: [Widgets & Groups → Project directory](../developer/widgets_and_groups.md#project-directory-0) and [Legacy Project Conversion](../developer/legacy_conversion.md).
