# Cross-Dating Internals

This page records how ROXAS AI imports, finds and uses cross-dating files, and how the **7 – Visual crossdating** widget and the exported reference plot work. It is the complete version: it repeats the formats, controls and files listed in the user guide and adds the mechanisms behind them. It describes the current behaviour of the code. The user procedure is documented in the [User Guide](../user_guide/widgets.md#7-visual-cross-dating).

## Modules

| Concern | Module | Main symbols |
| :--- | :--- | :--- |
| Reading cross-dating files | `_reader/_crossdating_reader.py` | `read_crossdating_file`, `read_tabular_file`, `read_doctored_tucson_file`, `read_raw_tucson_file` |
| Import and merge (widget 1) | `_preparation/_crossdating_handler.py` | `CrossdatingSelectionDialog`, `process_crossdating_files`, `merge_crossdating_files`, `is_crossdating_file`, `is_crossdating_output_file`, `_try_read_dataframe` |
| File name | `_workspace/file_names.py` | `CROSSDATING = ".xdating.txt"` |
| Discovery and reference series | `_crossdating/_reference/_loader.py` | `find_crossdating_files`, `ReferenceFile`, `read_reference_file`, `simplify_string`, `name_distance` |
| Widget 7 | `_crossdating/_cross_dating_plotter.py` | `CrossDatingPlotterWidget` |
| Widget components | `_crossdating/_components/` | `ReferencePicker`, `OverlapPicker`, `CrossdatingTimeline`, `SeriesArrowKeys`, `LatestOnly` |
| Analysis | `_crossdating/_analysis/` | `ring_width_series`, `find_best_overlaps`, `calculate_glk`, `crossdating_stats`, `series_labels` |
| Applying a dating | `_crossdating/_layer_dating.py` | `shift_rings_years` |
| Year limits | `_crossdating/_year_limits.py` | `MIN_LAST_RING_YEAR = -100_000`, `MAX_LAST_RING_YEAR = 9_999` |
| Reference plot | `_workspace/files/reference_plot.py`, `_crossdating/_reference/_plot_export.py` | `ReferencePlotFile`, `render_reference_plot`, `save_crossdating_plot` |

## Importing Cross-Dating Files (Widget 1)

**Start Processing Crossdating Files** in `1 - Prepare project images for analysis` opens `CrossdatingSelectionDialog`. It compiles one or more external tree-ring width (TRW) files or master chronologies into one project cross-dating file.

### File Selection

- The dialog lists files with the extensions `.rwl`, `.tuc` and `.txt` (`DEFAULT_CROSSDATING_TEXT_EXTENSIONS`), in lower or upper case, found recursively in the project directory.
- Files whose name contains `cells_table` or `rings_table` are excluded.
- The reader also accepts `.csv` and `.tsv` (tabular), but the dialog intentionally does not list them, so that the measurement tables (`<sample>.cells_data.csv`, `<sample>.rings_data.csv`) never appear in the import list. Any other extension raises `ValueError`.
- The name exclusion still uses the old table names (`cells_table`, `rings_table`); today's tables are kept out by the extension filter.

### Format Detection

The format is decided **by extension only** (`read_crossdating_file`); the content is not inspected:

| Extension | Reader |
| :--- | :--- |
| `.csv`, `.tsv`, `.txt` (including `*.xdating.txt`) | `read_tabular_file` |
| `.rwl`, `.tuc` | `read_doctored_tucson_file`; on `ValueError`, falls back to `read_raw_tucson_file` |

A Tucson file saved with a `.txt` extension is therefore read as a table and not processed correctly. The user guide warns about this.

### Tabular Files

- **Delimiters**: tab, comma and semicolon are tried in this order; the first giving more than 0 data columns wins.
- **Header**: the file is read with the first column as index. If the index name parses as a number, the file has no header and is re-read with `header=None`; otherwise the first row holds the series names.
- **Structure**: the first column is the calendar year (`YEAR`), the other columns are ring-width series. Years are converted to integers during the merge.

*Example tabular input (values in 1/100 mm):*

| YEAR | Series01 | Series02 |
| :--- | :--- | :--- |
| 2018 | 142 | 165 |
| 2019 | 118 | 130 |
| 2020 | 155 | 148 |

### Tucson / Decadal Files

**Tab-delimited ("doctored") Tucson** (`read_doctored_tucson_file`):

- Read tab-separated without a header; fewer than 2 columns raise `ValueError` (fallback to the raw reader).
- The end-of-series sentinel is searched in the order `-9999`, `-999`, `9999`, `999` within the first 10 columns; the first value found is replaced with `NaN`.
- Columns are named `series_id`, `start_year`, `0`–`9`; rows are pivoted by series, and each value's year is the decade start plus its column digit. Duplicate years keep the first non-empty value.

**Raw Tucson** (`read_raw_tucson_file`):

- The sentinel is detected by a substring search over the whole file text, in the same order. A value such as `999` inside an ordinary number can therefore be mistaken for a sentinel (not tested).
- **8-character series names**: if the first token of a line is longer than 8 characters, its first 8 characters are the series ID and the rest is the start year (e.g. `SERIES011980`). Otherwise token 0 is the ID and token 1 the start year; the ID is not truncated.
- A trailing sentinel token is dropped; values are read as integers, and successive lines of a series are combined.
- A parse error raises `ValueError` and shows *Error reading file…*. The reader does no unit conversion.

*Example Tucson input (`site_chronology.rwl`, values in 1/100 mm):*

```text
Series01 2010   110  125  130  142  118  155   98  125  140  150
Series01 2020   160  135  120 -9999
```

### Unit Scaling

One multiplier, chosen in the dialog, converts all selected raw files to micrometres (µm). `_read_and_scale` multiplies only numeric columns whose name does not contain `year` or `index`.

| Option | Multiplier |
| :--- | :--- |
| `1 / 1 mm` | × 1000.0 |
| `1 / 10 mm` | × 100.0 |
| `1 / 100 mm` *(default)* | × 10.0 |
| `1 / 1000 mm` | × 1.0 |
| `divide values by 10` | × 0.1 |

Files recognized as existing outputs (`is_crossdating_output_file`: name ends in `.xdating.txt`, case-insensitive) are always read with multiplier 1.0, since they are already in µm.

### Merging

`merge_crossdating_files`:

1. Reads the existing `.xdating.txt` files first, then the raw files (sorted).
2. Writes each non-empty value into the merged table by `(year, series)`; a later value overwrites an earlier one. **Raw files therefore take priority over existing output files**, and a later raw file over an earlier one. Empty values (`NaN`) never overwrite data.
3. Skips files that are missing, empty or unreadable, with a console message (no dialog).

### Output File

- Name: `<prefix>.xdating.txt` in the project directory; prefix default `rings_series`. An empty prefix falls back to `rings_series`; a prefix ending in `.xdating.txt`, `.txt`, `.rwl` or `.tuc` has that ending removed.
- Format: tab-separated, index column `YEAR` with sorted integer years, one column per series; missing values are empty fields. Written with pandas defaults (UTF-8), and only if the merged table is not empty.

## Finding Cross-Dating Files for a Sample

`find_crossdating_files(start_dir)`, called with the folder that contains the sample:

1. Lists `*.xdating.txt` in the current folder (`glob`).
2. If at least one file is found, returns them **sorted by path**; the search stops here.
3. Otherwise moves to the parent folder and repeats, until the file system root (empty result).

Consequences:

- The search goes **upward only**; subfolders are never searched.
- Any prefix is allowed (`siteA_chronology.xdating.txt`); any suffix after `.xdating.txt` (e.g. `.bak`) or another extension is not matched.
- The closest folder wins: a file in the sample's folder hides files in parent folders. A project-wide file at the project root serves all samples without a closer file.
- Several files in the winning folder are all offered in the **File** dropdown in sorted order; the first is selected by default.
- Files are not validated during discovery. `ReferencePicker` creates `ReferenceFile(path)` directly, and `render_reference_plot` reads the files without a guard, so an unreadable file raises.
- `read_reference_file` is cached (`lru_cache(maxsize=8)`, keyed on path, modification time and size); the picker itself creates a fresh `ReferenceFile`.
- The cross-dating file path is not stored with the sample, so projects stay portable. `CrossdatingFiles.fingerprint` (names and contents of the files found) is an input of the reference plot; see [Saving & Traceability](saving_and_traceability.md).

## Visual Cross-Dating Widget (7)

`CrossDatingPlotterWidget` (a magicgui `Container`) coordinates `ReferencePicker` (file and series), `CrossdatingTimeline` (detail view, timeline, width strip), `OverlapPicker` (best matches and year box) and `SeriesArrowKeys`. It needs rings with measurable widths and at least one cross-dating file.

### Sample Ring Widths

`ring_width_series(rings_features, outmost_year, image_width, spatial_resolution)`:

- The width of year *Y* is `cells_above(Y) − cells_above(Y−1)`; the first ring keeps its raw `cells_above`. `cells_above` is the area between the boundary and the image top, from `rings.features(outmost_year)`.
- Rings with `enabled == False` become `NaN`.
- The result is divided by `image_width × spatial_resolution`, giving µm, and indexed so that the last year equals the outermost year.
- `build_crossdating_plot_df` joins sample, reference and average (row mean of all series, skipping `NaN`) on the union of years.

### Reference Series Choice

- `simplify_string` keeps letters and digits, lower-cased.
- `ReferenceFile.matching_series(sample_name)`: series whose simplified name is contained in the simplified sample name, longest first (e.g. `TORN105` for `TORN.PISY_105_4_1`).
- `series_names_for` lists these first, then the others sorted by `name_distance` (Levenshtein edit operations from `rapidfuzz`; an edit at position *p* costs `1 − p / (len(sample) + 1)`, so edits near the start weigh more).
- `default_series`: the series stored in the sample's metadata if the file has it, otherwise the first of `series_names_for`.

### Best Statistical Matches

`find_best_overlaps` (in `_analysis/_overlaps.py`):

- Slides the sample along the reference (the selected series, or the mean when **Compare With** is *Mean of all series*).
- Ranks positions by **Pearson r of the raw ring widths** over the overlapping years; GLK is computed for each listed position but not used for ranking. Positions with zero variance are skipped.
- Minimum overlap: `max(5, ⌈2/3 · N_sample⌉)` years; samples with fewer than 5 rings, or references shorter than this, give no matches. The sample may extend beyond either end of the reference.
- The number of matches listed equals the number of option buttons in `OverlapPicker` (three in the current UI).
- The offset applied when a match is clicked is `end_year − outmost_year`.

**GLK** (`calculate_glk`): each year-to-year step is coded +0.5, −0.5 or 0; GLK = `Σ|i_ref + i_sample| / (k − 1) · 100` over `k` common years. It is 100 when all directions agree and about 50 for unrelated series. `crossdating_stats` computes r (pandas Pearson) and GLK against the reference and the average for the legend.

### Interaction

- Year range: `MIN_LAST_RING_YEAR` to `MAX_LAST_RING_YEAR` (−100,000 to 9,999), used by the year box and to clamp the timeline offset. The rings editor keeps its own copy of these limits. An undated sample uses `UNDATED_OUTMOST_YEAR = 9999` (`_utils/_rings_geometry.py`).
- Mouse moves on the timeline are coalesced by `LatestOnly` (a zero-interval single-shot `QTimer`): only the latest call runs. There are no worker threads in the widget.
- Detail view opens on the sample with ±10 years; scroll zooms around the pointer. Timeline window: drag edges to resize, drag inside to move, click beside to center, double-click to center on the sample. Width strip: drag to set, double-click to fit. Left/right arrow keys shift the sample by one year anywhere in the window.

### Controls

| Control | Behaviour |
| :--- | :--- |
| File dropdown | Cross-dating files found for the sample (file name; full path as tooltip). |
| Series dropdown | Series of the file, name matches first; preselects the stored series, else the best name match. |
| Compare With | Reference series or mean of all series for the best matches. |
| Best Statistical Matches | Positions with the highest r; click to shift the sample there; the current one is highlighted. |
| Last Complete Ring Year | Year of the outermost ring at the current position; Enter or focus loss moves the sample there; arrows shift by one year. |
| Apply Year | Applies the offset (below). |
| Apply & Close | Applies, then closes the dock (`destroyOnClose`). |

### Applying a Dating

`_apply_offset_to_layer` (no effect without a sample or rings):

- `shift_rings_years(sample, offset)` sets `rings_outmost_complete_year` to the old value (or `UNDATED_OUTMOST_YEAR`) plus the offset. Ring years, the `Rings Years` overlay and the `.rings` layer labels follow from the new outermost year.
- `reference_series` is set to the selected series (or `NA`). Selecting a series alone does not store it; applying confirms the dating.
- The timeline offset is reset to 0 while keeping the visible window; an `_applying` flag stops the sample-changed handler from resetting the view.
- **Nothing is written.** Save writes the outermost year and reference series to `<sample>.metadata.json`, renumbers the measurement tables and redraws the annotated image and reference plot.

## Exported Reference Plot

`<sample>.xdated_series.jpg` (`Suffix.REFERENCE_PLOT`) is drawn by `ReferencePlotFile.draw` → `render_reference_plot` → `save_crossdating_plot`, during Save (8) and the batch widgets (3B, 9B), when its inputs changed or it has no record (see [Saving & Traceability](saving_and_traceability.md)). Applying a dating writes no files.

- **Inputs required**: a rings table with `YEAR` and `cells_above` (the rings must be measured), `spatial_resolution` and at least one cross-dating file. Otherwise the plot is skipped.
- **Dating**: the sample's stored outermost year (or `UNDATED_OUTMOST_YEAR`), without offset.
- **Size**: 800 px high at 100 dpi; width `min(50 + (20 + last_year − first_year) · 70, 65000)` px, i.e. 70 px per year with ±10 years of margin around the whole (shifted) sample, capped below the JPEG limit. Fixed margins: left 140, right 15, top 15, bottom 50 px; black background.
- **Legend** (`series_labels`): sample `RXS: <sample> (<start>-<end>)` (full span, including years beyond the reference) in red; reference `<series>: r=…, glk=…` in yellow; `Average: r=…, glk=…` in white. Scores are omitted when not computable.
- **Reference series**:
    1. The stored `reference_series` if any found file contains it.
    2. Otherwise the first file, in order, with a **name match** (`matching_series`, longest first). This is a substring match only; no Levenshtein ranking and no statistics.
    3. If no series matches, the plot is skipped and `reference_series` is set to `NA` unless it already is.
- `ReferencePlotFile.draw` returns the series it used when it differs from the stored one, and Save writes it to the metadata.

!!! note "Known code inconsistencies"
    - `_plot_export.py::reference_plot_path` returns `<sample>_ReferenceSeries.jpg`, which differs from the real suffix `.xdated_series.jpg`.
    - The docstring of `render_reference_plot` says the series is matched as the visual cross-dating finds it; the code uses the name match only.
