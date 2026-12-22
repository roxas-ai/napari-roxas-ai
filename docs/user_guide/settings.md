# ZZ - Settings

Use **ZZ – Settings** to review and change ROXAS AI's preferences without editing files by hand. For most work the defaults give good results and nothing needs to be changed.

![Screenshot: Settings Manager Widget](../assets/user_guide/zz_settings_widget.png)

*Figure 1: The settings window with collapsible categories.*

## Using the Settings Window

**What to do**

1. Open **Plugins > ROXAS AI > ZZ – Settings**. The settings open in a separate window. From **9A** and **9B**, **Check Settings** opens it at the measurement settings.
2. Find a setting by typing part of its name in **Filter settings** (e.g. `gpu` or `cwt`), or browse the categories.
3. Hover over or click the ⓘ icon next to a setting to see what it does.
4. Change the value and click **Apply**.

**Controls**

- **Filter settings**: shows only the settings whose name contains all the words you type, with the number of matches.
- **Expand all / Collapse all**: opens or closes all categories.
- **Apply**: saves the settings and uses them right away; no restart is needed.
- **Reload from file**: discards changes you have not applied yet.
- **Open settings.json**: shows the settings file in your system's text editor. Editing it by hand is not recommended; after saving changes there, click **Reload from file**.
- **Reset to defaults**: after a confirmation, restores all default settings, including the project directory.

**What you get**

Applied settings are kept for future sessions. Display settings take effect the next time the layer or image is drawn; measurement settings at the next measurement.

The window also lists settings that are not described on this page. They are for internal use: leave them unchanged. They are documented in [In Depth → Settings Schema](../developer/settings_schema.md).

## General

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `project_directory` | not set | Shows the active project folder. Set it with [0 – Define Project Directory](project_directory.md) rather than typing it here. |
| `processing` → `try_to_use_gpu` | `false` | Runs cell and ring detection on a compatible graphics card (NVIDIA CUDA, Apple Silicon or Intel) when one is available, which is much faster. Without one, detection runs on the processor. See [Installation](../getting_started/installation.md). |
| `processing` → `try_to_use_autocast` | `false` | Currently has no effect. Faster mixed-precision computation is used automatically when detection runs on a graphics card. |

## Display

These settings change only how results are shown in the viewer, not the results themselves.

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `vectorization` → `cells_edge_width`, `cells_edge_color`, `cells_face_color` | `5`, `blue`, `cyan` | Outline width and colours of the cells while editing in **5 – Edit cells** (the fill colour is also used in Raster mode). |
| `vectorization` → `rings_edge_width`, `rings_edge_color` | `7`, `black` | Line width and colour of the ring boundaries while editing in **6 – Edit rings**. |
| `rasterization` → `cells_color` | `lime` | Colour of the cells layer. |
| `rasterization` → `rings_color_sequence` | blue, green, yellow, … | Colours given to successive rings, one entry per line; repeated when there are more rings than colours. |
| `rasterization` → `uncomplete_ring_color` | `red` | Colour of the incomplete outermost ring and of disabled rings. |
| `cwt_visualization` → `enabled` | `true` | Shows the CWT quality-control circles after measuring cells (see [9A – Measure](manual_editing.md#9a-measure-cells-rings-individual-image)). |
| `cwt_visualization` → `included_color`, `excluded_color`, `edge_width` | `lime`, `red`, `3.0` | Colours of the circles for wall measurements that were kept or excluded, and their line width. |
| `cwt_visualization` → `sample_interval` | `25` | Every how many cells quality-control circles are created. It takes effect at the next cell measurement, not on display. |

## Outputs

`annotated_image` controls the overview image `<sample>.annotated.jpg`:

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `cell_opacity` | `50` | Opacity of the cell overlay, 0–100 %. |
| `cell_fill_color` | `yellow` | Fill colour of the cell lumina. |
| `year_label_size` | `20` | Height of the year labels as a percentage of the mean ring width (at least 12 pixels). |
| `scale_factor` | `1.0` | Size of the image relative to the original (e.g. `0.5` for half size). |
| `quality` | `75` | JPEG quality, 1–100. Higher values give larger files. |

Changing these settings does not redraw existing annotated images. The new values are used the next time an image's annotated image is drawn, for example after editing or measuring it.

## Image Defaults

`samples_metadata` → `fields` holds the defaults offered when images are prepared with [1 – Prepare project images](batch_operations.md#1-prepare-project-images-for-analysis). Only change the `default` value of these two fields:

| Field | Default | What it does |
| :--- | :--- | :--- |
| `spatial_resolution` → `default` | `2.267574` | Default spatial resolution in px/µm, pre-filled in the metadata dialog. |
| `rings_outmost_complete_year` → `default` | `9999` ("Not set") | Default calendar year of the outermost complete ring, pre-filled in the metadata dialog and used by detection when an image has no year yet. |

## Advanced

!!! warning "These settings change your results"
    The settings in this section change the saved geometry or the measurements. Keep the defaults unless you have a reason to change them, and use the same values for all images you want to compare.

### Outline Simplification

| Setting | Default | What it does |
| :--- | :--- | :--- |
| `vectorization` → `cells_tolerance` | `1` | Simplifies cell outlines by up to this many pixels when **5 – Edit cells** starts Vector mode. |
| `vectorization` → `rings_tolerance` | `5` | Simplifies ring boundaries by up to this many pixels when **6 – Edit rings** starts. |

Simplified outlines make editing faster and smoother. When you apply your edits, all cells or ring boundaries are saved in their simplified form, including the ones you did not touch. This can slightly change measurements such as lumen area, wall thickness or ring width. `0` turns simplification off.

### Measurement Method

`measurements` holds the parameters of the cell wall and cell measurements. They are used by **9A** and **9B** each time you measure.

| Setting | Default | Explained in |
| :--- | :--- | :--- |
| `cluster_dbl_cwt_threshold` | `3.0` µm | [Vessel grouping metrics](../reference/technical_reference.md#vessel-grouping-metrics-rvgi-rvsf-rgsgv) |
| `cells_smoothing_kernel_size` | `1` (off) | [Cell wall identification](../reference/technical_reference.md#cell-wall-identification-algorithm) |
| `relwidth_cwt_integration` | `0.75` | [Wall definitions & measurement integration](../reference/technical_reference.md#1-wall-definitions-measurement-integration) |
| `cells_tangential_angle` | `0.0`° | Angle of the image in degrees, clockwise; used for the radial and tangential cell diameters. |
| `lower_limit_cwt_iqr_multiplier` | `1.5` | [Global IQR distribution filter](../reference/technical_reference.md#2-global-iqr-distribution-filter) |
| `upper_limit_cwt_iqr_multiplier` | `3.0` | [Global IQR distribution filter](../reference/technical_reference.md#2-global-iqr-distribution-filter) |
| `opposite_cwt_ratio_limit` | `1.5` | [Opposite wall ratio filter](../reference/technical_reference.md#3-opposite-wall-ratio-filter) |
| `opposite_cwt_percentile_exception` | `0.60` | [Opposite wall ratio filter](../reference/technical_reference.md#3-opposite-wall-ratio-filter) |
| `adjacent_cwt_ratio_limit` | `3.0` | [Adjacent wall ratio filter](../reference/technical_reference.md#4-adjacent-wall-ratio-filter) |

- **Comparability:** results measured with different values cannot be compared directly. Report the values you used.
- **Recorded with your results:** when cells are measured, the values used are saved in the image's `<sample>.metadata.json` (see [The Metadata File](../reference/technical_reference.md#the-metadata-file-metadatajson)). `cells_smoothing_kernel_size` and `cells_tangential_angle` are not saved there.
- **Existing results:** measurements already made are not marked out of date when you change these values. Measure the images again to apply new values.

## Downloading & Updating Model Assets

ROXAS AI downloads missing detection models and sample data automatically the first time they are needed. To check, download or update them at any time, for example before working offline, select **File > IO Utilities > Download / Update ROXAS AI Assets** in napari.

## Troubleshooting: Settings After an App Upgrade

When you update `napari-roxas-ai`, your settings are kept and new settings are added with their default values.

- **Reset from the window**: to use all of the newest defaults, click **Reset to defaults**.
- **Clean reinstall**: see the [Installation Guide](../getting_started/installation.md#troubleshooting-clean-reinstall).
