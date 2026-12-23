# Files & Folders

The files ROXAS AI creates for each image, what they contain, and what you see in the image viewer. For exact file encodings, the full list of fields in the image information file, and file-tracking rules, see [In Depth → File Formats](../developer/file_formats.md).

## File Names

An image's files sit next to each other and share its name, followed by an ending that cannot be changed. Here, `<sample>` means the image name and its folder within the project. For an image named `sample_01`, ROXAS AI typically creates these files:

### Image Files
- **`<sample>.rxs.jpg` / `<sample>.rxs.tif`** etc.: the original high-resolution scan, renamed during [1 – Prepare Project Images](../user_guide/batch_operations.md). Supported formats: **JPG** (`.jpg`, `.jpeg`, `.jpe`, `.jfif`), **PNG**, **TIFF** (`.tif`, `.tiff`), **BMP** (`.bmp`, `.dib`), **JP2**.
- **`<sample>.cells.png`**: detected or edited cell interiors, shown as white on black ([Segmentation Models](segmentation_models.md)).
- **`<sample>.rings.svg`**: detected or edited tree-ring boundaries. Ring years are stored separately and counted back from the outermost complete year in the image information file.
- **`<sample>.annotated.jpg`**: the scan with ring boundaries and year labels drawn on it for quick review. ROXAS AI redraws it when the scan, cells, rings, or outermost year change, and during batch detection or measurement (3B/9B).
- **`<sample>.xdated_series.jpg`**: a crossdating plot showing the image's measured ring widths against a reference series. It needs measured ring widths, spatial resolution, and a crossdating file, and is redrawn when its source results change (see [Visual Crossdating](../user_guide/crossdating.md)).

### Data Files
- **`<sample>.metadata.json`**: image information and details about its analysis (see below).
- **`<sample>.cells_data.csv`**: measurements for every cell ([Output Variables](output_variables.md#cell-level-output-cells_datacsv)).
- **`<sample>.rings_data.csv`**: measurements for every tree ring ([Output Variables](output_variables.md#ring-level-output-rings_datacsv)).
- **`<sample>.cwt.json`**: cell-wall-thickness (CWT) quality-check circles for measured cells ([CWT Quality Assurance Circles](measurement_methods.md#5-cwt-quality-assurance-layer-file-lifecycle)).

Both tables use `;` between columns and `.` as decimal separator; see [CSV Table Formatting](output_variables.md#csv-table-formatting-regional-settings) for opening them in Excel, LibreOffice, R or Python.

### Crossdating Files
- **`rings_series.xdating.txt`** (or another name ending in `.xdating.txt`): the reference ring-width records imported by [1 – Prepare Project Images](../user_guide/batch_operations.md). It belongs to a folder, not one image; images use the closest matching file ([Visual Crossdating](../user_guide/crossdating.md)).

Example project folder after batch processing (one image shown):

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
    ├── XYZ_1_1.cwt.json             cell-wall-thickness circles (9B)
    ├── XYZ_1_1.annotated.jpg        annotated image
    └── XYZ_1_1.xdated_series.jpg    crossdating plot
```

## Layers in ROXAS AI

When you open an image or run detection, ROXAS AI shows these layers in the image viewer:

| Layer name | What it shows | Saved in |
| :--- | :--- | :--- |
| **`<sample>.rxs`** | The scan, displayed at its real-world scale. | `<sample>.rxs.<ext>` |
| **`<sample>.cells`** | Detected cell interiors. | `<sample>.cells.png` |
| **`<sample>.rings`** | The annual rings drawn from their boundaries. While editing rings (6), the boundaries appear as lines in a separate `Rings Modification` layer. | `<sample>.rings.svg` |
| **`Rings Years`** | The calendar year of each ring, shown next to its boundary. It updates when you move boundaries or change the year. | `<sample>.metadata.json` (the outermost year) |
| **`<sample>.cwt_circles`** | Cell-wall-thickness circles (green/lime = included, red = excluded). Hover to see the cell ID, side of the cell (pith, bark, left, right), thickness, whether it is included, and the reason if it is excluded. | `<sample>.cwt.json` |

Good to know:

- **One image at a time**: open images with [2/4 - Load Image(s)](../user_guide/manual_editing.md#24-load-images) or **File > Open Sample**. Loading another image replaces the open one and asks you to save it first if it has unsaved changes. The image viewer's **File > Open** and drag-and-drop do not load an image into ROXAS AI.
- **Layer names are for display only**: renaming a layer changes nothing.
- **View-only layers**: you can select the layers (e.g. to change their opacity) but not paint or draw on them; cells and rings are edited in 5 and 6.
- **Removing a layer** hides it without changing the image; its file is still saved by **Save**. The image closes when its last layer is removed, and only then asks about unsaved changes.
- **Saving**: use [8 - Save Cells & Rings Editing](../user_guide/manual_editing.md#8-save-cells-rings-editing). The image viewer's **File > Save** saves one layer in the viewer's own format; it does not save the image's ROXAS AI files.

## The Metadata File (`.metadata.json`)

The image information file stores details needed to describe the image and its analysis. Common details include:

| Information | What it describes |
| :--- | :--- |
| Image and measurement | Image name, wood type (`conifer` or `angiosperm`; only `conifer` analysis is implemented), measurement layout (`linear` or `circular`; only `linear` analysis is implemented), outermost complete ring year, and selected reference series. |
| Scan details | Spatial resolution (pixels per micrometre, needed for physical measurements), image size, and information recorded by the scanner. |
| Analysis | ROXAS AI version, who measured the image, detection models used, measurement date, and settings such as cell-wall thickness and vessel grouping ([Measurement Methods](measurement_methods.md)). |

ROXAS AI also stores details that help the lights in [8 - Save](../user_guide/manual_editing.md#8-save-cells-rings-editing) show whether files match the current results. Do not edit these details by hand. The full list of fields and their technical meaning is in [In Depth → File Formats](../developer/file_formats.md#metadata-keys-metadatajson).
