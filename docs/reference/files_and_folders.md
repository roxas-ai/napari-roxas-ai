# Files & Folders

The files ROXAS AI creates for each image, what they contain and what you see of them in napari. Technical details (file encodings, all metadata keys, how files are tracked): [In Depth → File Formats](../developer/file_formats.md).

## File Names

All files of an image sit next to each other and share its name: the image name followed by a fixed ending. The endings can't be changed. In this documentation `<sample>` stands for the image name, including its folder within the project. For an image named `sample_01`, these files are typically created:

### Image Files
- **`<sample>.rxs.jpg` / `<sample>.rxs.tif`** etc.: the original high-resolution scan, renamed by [1 – Prepare project images](../user_guide/batch_operations.md). Supported image formats: **JPG** (`.jpg`, `.jpeg`, `.jpe`, `.jfif`), **PNG**, **TIFF** (`.tif`, `.tiff`), **BMP** (`.bmp`, `.dib`), **JP2**.
- **`<sample>.cells.png`**: the detected or edited cell lumina, white on black ([Segmentation Models](segmentation_models.md)).
- **`<sample>.rings.svg`**: the tree-ring boundaries, detected or edited. The ring years are not stored here: they are counted back from the outermost complete year in the metadata.
- **`<sample>.annotated.jpg`**: the scan with ring boundaries and year labels overlaid, for quick review. It is redrawn when an image whose cells, rings or outermost year changed is saved (8), and by batch detection and measurement (3B/9B).
- **`<sample>.xdated_series.jpg`**: the crossdating plot: the image's ring widths, as dated, against its reference series (needs ring boundaries and a crossdating file). It is redrawn on Save (8) and by 9B when the rings, the outermost year, the reference series or the crossdating files changed.

### Data Files
- **`<sample>.metadata.json`**: information about the image and its analysis (see below).
- **`<sample>.cells_data.csv`**: measurements for every cell ([Output Variables](output_variables.md#cell-level-output-cells_datacsv)).
- **`<sample>.rings_data.csv`**: measurements for every tree ring ([Output Variables](output_variables.md#ring-level-output-rings_datacsv)).
- **`<sample>.cwt.json`**: the cell wall thickness quality-assurance circles of the measured cells ([CWT Quality Assurance Circles](measurement_methods.md#5-cwt-quality-assurance-layer-file-lifecycle)).

Both tables use `;` between columns and `.` as decimal separator; see [CSV Table Formatting](output_variables.md#csv-table-formatting-regional-settings) for opening them in Excel, LibreOffice, R or Python.

### Crossdating Files
- **`rings_series.xdating.txt`** (or another name ending in `.xdating.txt`): the reference ring-width series imported by [1 – Prepare project images](../user_guide/batch_operations.md). It belongs to a folder, not to one image: every image in that folder or below it uses the closest one ([Visual Crossdating](../user_guide/crossdating.md)).

A project after batch processing (one image shown):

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

## Layers in napari

When you open an image or run detection, ROXAS AI shows these layers:

| Layer Name | Napari Layer Type | Description | File |
| :--- | :--- | :--- | :--- |
| **`<sample>.rxs`** | `Image` | The scan, displayed with its spatial scale. | `<sample>.rxs.<ext>` |
| **`<sample>.cells`** | `Labels` | The cell lumina. | `<sample>.cells.png` |
| **`<sample>.rings`** | `Labels` | The annual rings, drawn from the ring boundaries. While you edit rings (6), the boundaries are shown as lines in a separate `Rings Modification` layer. | `<sample>.rings.svg` |
| **`Rings Years`** | `Points` | The calendar year of each ring, next to its boundary. Updated when you move boundaries or change the year. | `<sample>.metadata.json` (the outermost year) |
| **`<sample>.cwt_circles`** | `Shapes` | Cell wall thickness circles (green = included, red = excluded), with tooltips. | `<sample>.cwt.json` |

Good to know:

- **One image at a time**: open images with [2/4 - Load Image(s)](../user_guide/manual_editing.md#24-load-images) or **File > Open Sample**. Loading another image replaces the open one and asks you to save it first if it has unsaved changes. napari's **File > Open** and drag-and-drop don't open ROXAS AI images.
- **Layer names are for display only**: renaming a layer changes nothing.
- **View-only layers**: you can select the layers (e.g. to change their opacity) but not paint or draw on them; cells and rings are edited in 5 and 6.
- **Removing a layer** hides it without changing the image; its file is still saved by **Save**. The image closes when its last layer is removed, and only then asks about unsaved changes.
- **Saving**: use [8 - Save Cells & Rings Editing](../user_guide/manual_editing.md#8-save-cells-rings-editing). napari's **File > Save** saves a single layer in napari's own formats; it does not save the image's files.

## The Metadata File (`.metadata.json`)

The metadata file keeps the information needed to trace and reproduce the analysis of an image. The entries you are most likely to read:

| Group | Entries |
| :--- | :--- |
| Image information | `sample_name`; `sample_type` (`conifer` or `angiosperm`; the `angiosperm` analysis is not implemented yet); `meas_geometry` (`linear` or `circular`; the `circular` analysis is not implemented yet); `rings_outmost_complete_year`; `reference_series` (or `NA` if none) |
| Imaging | `spatial_resolution` (px/µm, needed for all physical measurements); `scan_size` (height, width in pixels); `scan_info` (e.g. the detected DPI); `scan_exif` (e.g. scanning software, capture date) |
| Processing | `sw_version` (ROXAS AI version used); `meas_by` (who measured); `cells_segmentation_model`, `rings_segmentation_model` and `cells_decay_model` (the models used for detection); `meas_created_at` (when the measurement was made) |
| Measurement parameters | the cell wall thickness and vessel grouping parameters used when the cells were measured ([Measurement Methods](measurement_methods.md)) |

ROXAS AI also stores entries that track whether each file is still up to date (they decide the file lights in [8 - Save](../user_guide/manual_editing.md#8-save-cells-rings-editing)). Don't edit them by hand; they are described in [In Depth → File Formats](../developer/file_formats.md#metadata-keys-metadatajson).
