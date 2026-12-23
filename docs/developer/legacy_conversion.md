# Legacy Project Conversion

This page records how ROXAS AI detects and converts projects written by older versions. It is the complete version: it repeats the dialog described in the user guide and adds the detection rule and the conversion steps. It describes the current behaviour of the code (`src/napari_roxas_ai/_legacy_projects/`). The user procedure is documented in the [User Guide](../user_guide/project_directory.md#converting-projects-from-older-versions).

## What Changed Since Older Versions

Older versions kept a sample's files differently:

- the rings as an image (`.rings.tif`) with their boundaries in the rings table;
- older metadata key names (`sample_scale`, `sample_geometry`, plus `sample_stem_path`);
- no records of what each file was made from (`built_from`, `written`; see [Saving & Traceability](saving_and_traceability.md#metadata-records));
- file names that could be changed in the settings (today they are fixed);
- the project crossdating file named `*.crossdating.txt` (today `*.xdating.txt`).

## Detection

- `_register_project_conversion()` (package `__init__.py`, run at import) registers `_convert_if_old` as a listener on the `project_directory` setting. It is a module-level function because settings listeners are held weakly.
- `_dialog.convert_if_old(directory)` returns if the directory is empty or not a folder, or if `samples_to_convert(directory, LegacyNames())` is empty. Otherwise it opens the modal `ConversionDialog`.
- Samples are found by `sample_bases` (`rglob("*<metadata name>")`, default `.metadata.json`).
- A sample is **current** when its `files_version` parses as a version ≥ `FIRST_CURRENT_VERSION = (0, 2, 3)`; every other sample is converted. Detection uses this stamp only, not the presence of `.rings.tif`.
- Detection uses the default old names. A project whose old metadata name was customized is found only after the name is entered in the dialog.
- The dialog appears when the project directory **changes** to an old project. Settings loaded at startup do not notify listeners, so after a restart with an old project still set, the dialog appears only once the directory is changed to it again (choose another directory first).

## Dialog

`ConversionDialog`, title *Convert a project from an older version*:

| Element | Behaviour |
| :--- | :--- |
| Intro text | Explains the conversion and the *Old file names* section. |
| **Old file names** (collapsible) | One field per `LegacyNames` entry, prefilled with the defaults below. |
| Sample count | `_recount()` on every edit: *N sample(s) of <dir> to convert.*; *Enter every file name.* if a field is empty. |
| Backup note | *Make sure to back up important work!* |
| **Convert** | Non-cancellable job button; disabled when a field is empty or no sample is found. Runs `Job("Converting project", convert_project, …)` on the shared job runner with a progress bar; the names and *Choose another directory* are disabled while it runs. |
| **Choose another directory** | Before conversion: closes the dialog (`reject`) and opens the project-directory dialog. The window's close button and `Esc` do the same. The project directory setting keeps the old path until another folder is chosen. Ignored while converting. |
| **Close** | Shown after the conversion. |
| Summary | `summary_text`: *N sample(s) converted[, M failed (left as they were)].* plus *K crossdating file(s) renamed.*; `errors_text` lists `sample: reason` in a read-only box. |

Default old names (`LegacyNames`):

| File | Default |
| :--- | :--- |
| Scan (before the image extension) | `.scan` |
| Metadata | `.metadata.json` |
| Cells image | `.cells.png` |
| Cells table | `.cells_table.csv` |
| Rings image | `.rings.tif` |
| Rings table | `.rings_table.csv` |
| CWT | `.cwt.json` |
| Annotated image | `_annotated.jpg` |
| Crossdating plot (dialog label still *Reference plot*) | `_ReferenceSeries.jpg` |

After the conversion, `notify_project_files_changed` makes open widgets (e.g. 3B, 9B) refresh their sample lists.

## Conversion Steps

`convert_project`:

1. Renames the project's `*.crossdating.txt` files to `*.xdating.txt` (`_rename_crossdating_files`).
2. Converts the samples in parallel (`ThreadPoolExecutor`, at most `min(4, CPU count)` workers).

`convert_sample`, per sample, in this order:

1. **`_rename_files`**: files with old names get today's suffixes; the scan gets `.rxs` (`SCAN_SUFFIX`). Fails if both the old and the new file exist.
2. **`_convert_metadata`**: `sample_scale` → `spatial_resolution`, `sample_geometry` → `meas_geometry` (the old key is dropped if the new one exists); `sample_stem_path` is dropped. Written only if something changed.
3. **`_convert_rings`**:
    - Reads the rings table (`;`-separated, else tab-separated); falls back to `<stem>.rings_table.txt` if the table has no boundary column. Renames `boundary_coordinates` → `RBXY`, `ring_year` → `YEAR`, `ring_angle_width` → `MRW`.
    - Builds the boundaries with `rings_features` and writes `<sample>.rings.svg`, using `rings_outmost_complete_year` (or `UNDATED_OUTMOST_YEAR`) and the image size from the scan header (else from the rings image).
    - Drops the geometry columns `RBXY`, `cells_above`, `enabled`. If measurement columns beyond `ID` and `YEAR` remain, the rings table keeps the measurements only; otherwise it is removed (*rings table removed (no measurements)*).
    - Deletes `.rings.tif`.
    - A sample without ring boundaries in a rings table fails (*has no ring boundaries in a rings table*).
4. **`_old_reference_plot`**: a crossdating plot named after the old sample name is renamed to the stem name, or removed if one already exists there.
5. **Records**: if the metadata has neither `built_from` nor `written`, `record_files(paths, RECORDED)` records both for cells, rings, cells table, CWT, rings table, annotated image and crossdating plot. The files therefore show as saved.
6. **Version stamp**: if `files_version` is still not current, the metadata is rewritten, which stamps the running version.

The annotated image and the crossdating plot are not redrawn by the conversion; the next Save redraws them when needed.

## Failure Handling and Backup

- **No backup on disk.** The dialog asks the user to back up important work first.
- Each sample runs inside an in-memory `Backup` (`_operations.py`), which keeps the original bytes and renames. On any exception, `_convert_or_restore` restores the sample and deletes files created by the conversion, so **a failed sample is left as it was**. Restoration is best effort; a failure inside the restore itself is not handled.
- A failed sample is listed with its reason in `ConversionResult.failed`, the summary and the error box; the other samples are converted.
