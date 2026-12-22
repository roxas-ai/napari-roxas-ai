# Settings Schema (`settings.json`)

This page documents every key of `settings.json`, how the file is read, upgraded and written, and how the **ZZ – Settings** widget edits it. It describes the **current behaviour**. Which settings users are meant to change is decided in a separate settings branch; see [Planned Changes](#planned-changes).

For the settings users are expected to change, and what they mean for their results, see the user page [Settings](../user_guide/settings.md). The scientific meaning of the measurement parameters is documented once, in [Measurement Methods](../reference/measurement_methods.md).

## Sources in the Code

| What | Where |
| :--- | :--- |
| Keys and default values (single source of truth) | `DEFAULT_SETTINGS` in `_settings/_settings_manager.py` |
| Float step and decimals per key | `FLOAT_SETTING_SPECS` in `_settings/_settings_manager.py` |
| Hint text per key (tooltip and info icon) | `SETTING_HINTS` in `_settings/_settings_widget.py` |
| Float ranges and integer ranges per key | `FLOAT_SETTING_RANGES`, `INT_SETTING_SPECS` in `_settings/_settings_widget.py` |
| Reading, upgrading, saving, listeners | `SettingsManager` (singleton) in `_settings/_settings_manager.py` |
| Settings widget | `SettingsWidget`, `SettingsForm` in `_settings/_settings_widget.py` |

## The File

- **Location:** `settings.json` in the installed package's `_settings` folder (`SettingsManager.settings_file`). It survives `pip uninstall`, so a file written by any older version can be found under a new install.
- **Encoding:** read as `utf-8-sig` (a byte order mark added by Windows editors is accepted); written as UTF-8 without a BOM. `json.dump` escapes non-ASCII characters, so the file is pure ASCII.
- **Format:** JSON, indented by 4 spaces. Floats are rounded before saving (`sanitize_settings_floats`): to the decimals in `FLOAT_SETTING_SPECS`, to a metadata field's own `decimals` for its `default`, otherwise to 4 decimals.

## Keys

The **User** column marks the keys documented on the user [Settings](../user_guide/settings.md) page. All other keys are internal: they are documented here only and should not be changed by users.

### `project_directory`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `project_directory` | `null` | All widgets that work in the project; the legacy-project check | Shown |

- Set by **0 – Define project directory** (`open_project_directory_dialog`) and by the **Project Directory** buttons in 1, 3B and 9B, all through `SettingsManager.set`.
- Widgets keep in sync through `add_listener("project_directory", …)`; the Settings widget listens too, so its text field shows a directory chosen elsewhere (otherwise the next **Apply** would write the old one back).
- At startup, `_load_settings` checks the path with `_is_accessible_directory` (existing directory, read and execute permission; write permission is not checked). An inaccessible path is reported (console, `RuntimeWarning`, napari warning) and reset to `null`. No listener is called at that point.
- In the Settings widget it is an ordinary text field; an empty field is stored as `null`. A typed path is not validated on **Apply** (see [Planned Changes](#planned-changes)).
- Changing it triggers the [legacy project check](legacy_conversion.md).

### `samples_metadata.fields`

The definition of the metadata dialog of **1 – Prepare project images** (`MetadataDialog`). Each entry is one field; its `id` becomes the key in every `<sample>.metadata.json`.

| `id` | `label` | `widget_type` | Other properties |
| :--- | :--- | :--- | :--- |
| `sample_name` | Name | `QLineEdit` | `read_only: true`, `required: true` |
| `sample_type` | Type | `QComboBox` | `items: ["conifer", "angiosperm"]`, `editable: true`, `required: true` |
| `meas_geometry` | Geometry | `QComboBox` | `items: ["linear", "circular"]`, `editable: true`, `required: true` |
| `spatial_resolution` | Spatial Resolution (px/µm) | `QDoubleSpinBox` | `default: 2.267574`, `min: 0.001`, `max: 1000.0`, `step: 0.1`, `decimals: 6`, `required: true` |
| `rings_outmost_complete_year` | Outmost Complete Ring Year | `QSpinBox` | `default: 9999`, `min: -1000000`, `max: 9999`, `special_value_text: "Not set"`, `required: true` |

- **User-facing parts:** only the two `default` values (default spatial resolution, default outmost complete ring year). The dialog pre-fills them. Detection (3A and 3B) also uses the `rings_outmost_complete_year` default when an image has no year yet.
- **Internal parts:** everything else.
    - The field ids are file-format keys. Changing them breaks the link between the settings and the metadata files.
    - The `sample_type` and `meas_geometry` item lists drive the measurements. For example, the vessel-grouping metrics depend on the sample type. A value the code does not know gives wrong or empty results. Both combo boxes are currently `editable: true`, so users can type a value that is not in the list.
- **Settings widget:** the list is shown as one collapsible section per field. Field properties can be edited, but fields cannot be added, removed or renamed; `id` is read-only (`_build_item_list`). Renaming would not work anyway: the upgrade restores the default field under its original id and keeps the renamed one as an extra field.
- **User-defined fields:** fields whose id is not a metadata `Key` are kept at the end of the list on upgrade and are stored with each sample (`custom_field_ids`, `SampleMetadata.custom`).
- A commented-out `sample_stem_path` field in `DEFAULT_SETTINGS` is reserved for a future version; it is not active.

### `assets`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `download_url` | `https://huggingface.co/roxas-ai/napari-roxas-ai/resolve/{archive}/{version}/{archive}.zip` | `_assets_files/_download.py` (`DOWNLOAD_URL_SETTING`) | – |

- `{version}` is replaced with the plugin version and `{archive}` with the archive name, for example `cells_models`, `rings_models`, `decay_models` or `sample_data`.
- **Why internal:** this is infrastructure; users never need to change it.

### `processing`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `try_to_use_gpu` | `false` | 3A and 3B: passed to `load_cells_model`, `load_decay_model`, `load_rings_model` (`select_torch_device`) | Shown |
| `try_to_use_autocast` | `false` | **Not read** by the current code | Shown |

- With `try_to_use_gpu`, the models run on a CUDA, Apple Silicon (MPS) or Intel (XPU) device when one is available, otherwise on the CPU.
- Mixed precision (autocast) is chosen without `try_to_use_autocast`:
    - **cells and decay models:** by the model bundle itself when its device is set;
    - **rings model:** when autocast is available for the device, `try_to_use_gpu` is on and the device is not the CPU (`load_rings_model`).
- So `try_to_use_autocast` currently has no effect. The user page lists it with this note.

### `vectorization`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `cells_tolerance` | `1` | 5 – Edit cells, Vector mode (`vectorize_cells`) | Advanced |
| `cells_edge_width` | `5` | Cells Modification layer (Vector mode) | Shown |
| `cells_edge_color` | `"blue"` | Cells Modification layer (Vector mode) | Shown |
| `cells_face_color` | `"cyan"` | Cells Modification layer (Vector mode); also the working layer in Raster mode | Shown |
| `rings_tolerance` | `5` | 6 – Edit rings (`cv2.approxPolyDP`, only when > 0) | Advanced |
| `rings_edge_width` | `7` | Rings Modification layer | Shown |
| `rings_edge_color` | `"black"` | Rings Modification layer | Shown |
| `rerun_interactive_edge_color` | `"lime"` | **Not used** | – |

- **Tolerances:** maximum deviation in pixels when outlines are simplified as vector editing starts. `0` means no simplification.
    - **Cells:** every cell polygon is simplified. On **Apply**, all polygons, including unedited ones, are rasterized into a new cells mask (`_apply_cells_geometries`).
    - **Rings:** every boundary is simplified before it is shown in the Rings Modification layer, and is stored in that form on **Apply**.
    - So a vector editing session can slightly change the saved geometry, and with it the measurements.
- **Not affected:** the separate cells vectorization tool (`_conversion/_cells_vectorization_widget.py`) has its own tolerance controls and does not read these settings.

### `rasterization`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `uncomplete_ring_value` | `-1` | `rasterize_rings` (`_utils/_rings_geometry.py`), `make_rings_colormap` (`_utils/_colormap_utils.py`) | – |
| `uncomplete_ring_color` | `"red"` | `make_rings_colormap` | Shown |
| `rings_color_sequence` | `["blue", "green", "yellow", "purple", "orange", "cyan", "brown", "pink", "gray", "lime"]` | `make_rings_colormap`: assigned cyclically to the ring years | Shown |
| `cells_color` | `"lime"` | `make_binary_labels_colormap`: colour of the cells layer | Shown |

- `uncomplete_ring_value` is the raster value of the incomplete ring and of disabled rings. All other rings are filled with their year.
- **Why internal:** years can go down to -1,000,000, so a value chosen by a user could clash with a real ring year.

### `measurements`

Read by **9A** (`SingleSampleMeasurementsWidget._run_analysis`) and **9B** (`BatchSampleMeasurementsWidget._run_analysis`) each time a measurement starts, and passed to `SampleAnalyzer` (`_measurements/_sample_measurer.py`). The **Check Settings** button of 9A and 9B opens the Settings widget at this section (`SettingsWidget.open_floating(..., section_name="measurements")`).

| Key | Default | Meaning (see Reference) | Recorded in metadata | User |
| :--- | :--- | :--- | :--- | :--- |
| `cluster_dbl_cwt_threshold` | `3.0` | [Vessel grouping](../reference/measurement_methods.md#vessel-grouping-metrics-rvgi-rvsf-rgsgv) | yes | Advanced |
| `cells_smoothing_kernel_size` | `1` | [Cell wall identification](../reference/measurement_methods.md#cell-wall-identification-algorithm); `1` disables smoothing | no | Advanced |
| `relwidth_cwt_integration` | `0.75` | [Wall definitions & integration](../reference/measurement_methods.md#1-wall-definitions-measurement-integration) | yes | Advanced |
| `cells_tangential_angle` | `0.0` | Image angle in degrees, clockwise; the radial direction is this angle minus 90° | no | Advanced |
| `lower_limit_cwt_iqr_multiplier` | `1.5` | [Global IQR filter](../reference/measurement_methods.md#2-global-iqr-distribution-filter) | yes | Advanced |
| `upper_limit_cwt_iqr_multiplier` | `3.0` | [Global IQR filter](../reference/measurement_methods.md#2-global-iqr-distribution-filter) | yes | Advanced |
| `opposite_cwt_ratio_limit` | `1.5` | [Opposite wall ratio filter](../reference/measurement_methods.md#3-opposite-wall-ratio-filter) | yes | Advanced |
| `opposite_cwt_percentile_exception` | `0.6` | [Opposite wall ratio filter](../reference/measurement_methods.md#3-opposite-wall-ratio-filter); range 0–1 in the widget, a value > 1 is read as a percentage | yes | Advanced |
| `adjacent_cwt_ratio_limit` | `3.0` | [Adjacent wall ratio filter](../reference/measurement_methods.md#4-adjacent-wall-ratio-filter) | yes | Advanced |

- **Recorded in metadata:** the seven keys in `MEASUREMENT_PARAMETERS` (`_workspace/keys.py`). They are written to the sample's metadata when the cells are measured (`measure` in `_measurements/_operations.py`), so a run can be reproduced. `cells_smoothing_kernel_size`, `cells_tangential_angle` and the CWT `sample_interval` are not recorded.
- **Not traced as inputs:** these parameters are not part of the `built_from` record (see [Saving & Traceability](saving_and_traceability.md)). Changing them therefore does not mark existing tables as out of date.

### `cwt_visualization`

| Key | Default | Used by | User |
| :--- | :--- | :--- | :--- |
| `enabled` | `true` | `CwtFile.layer_from`: whether the CWT circles layer is shown | Shown |
| `sample_interval` | `25` | Measurement (9A, 9B): every N-th cell gets CWT circles in `<sample>.cwt.json`; range 1–10000 | Shown |
| `included_color` | `"lime"` | CWT circles layer | Shown |
| `excluded_color` | `"red"` | CWT circles layer | Shown |
| `edge_width` | `3.0` | CWT circles layer; range 0.5–10 | Shown |

`sample_interval` is applied when measuring, not when displaying: a changed value takes effect at the next cells measurement. The other keys apply when the layer is drawn.

### `annotated_image`

Read by `_workspace/files/annotated.py` when `<sample>.annotated.jpg` is drawn (on Save, 3B and 9B).

| Key | Default | Meaning | User |
| :--- | :--- | :--- | :--- |
| `cell_opacity` | `50` | Opacity of the cells overlay, 0–100 % | Shown |
| `cell_fill_color` | `"yellow"` | Fill colour of the cell lumina | Shown |
| `year_label_size` | `20` | Height of the year labels as a percentage of the mean ring width (at least 12 px) | Shown |
| `scale_factor` | `1.0` | Scale factor of the image (1.0 = original size) | Shown |
| `quality` | `75` | JPEG quality, 1–100 | Shown |

These values are not inputs of the annotated image's `built_from` record. Changing them does not redraw existing annotated images; they apply the next time an image is drawn for another reason.

## Loading, Upgrading and Saving

- **First start:** if `settings.json` does not exist, `reset()` writes the defaults.
- **Unreadable file:** if the file cannot be read or is not a JSON object, the defaults are used for the session only. The file is left untouched and the problem is reported (`_fall_back_to_defaults`), so a typo in a hand-edited file can be fixed without losing values.
- **Upgrade** (`upgrade_settings`, on every load, reload and **Apply**):
    1. `_migrate_legacy_settings`:
        - removes `file_extensions` (file names are fixed in `_workspace/file_names.py`);
        - renames `measurements.cells_cluster_separation_threshold` to `cluster_dbl_cwt_threshold` and `measurements.cells_integration_interval` to `relwidth_cwt_integration`, keeping the user's value;
        - renames the metadata field ids `sample_geometry` to `meas_geometry` and `sample_scale` to `spatial_resolution`. Only the user's `default` is carried over; the rest of the field definition is replaced by the current one.
    2. `_merge_defaults` fills in every key missing from the defaults. Values the user already has are never overwritten. Lists are treated as single values (a user may shorten `rings_color_sequence`).
    3. A `samples_metadata` or `cwt_visualization` that is not an object is replaced by its default.
    4. `_merge_metadata_fields` merges the field list by `id`: new default fields are inserted at their default position, existing fields keep the user's properties, and user-added fields are appended.
- The file is written back only if the upgrade changed something.

### Obsolete Keys

Keys that are not in `DEFAULT_SETTINGS` and are not removed by the migration are **kept** on upgrade. `_merge_defaults` keeps every key of the stored file.

| Key | Status |
| :--- | :--- |
| `file_extensions` | Removed on upgrade. |
| `tables` (`index_column`, `separator`) | Obsolete, no longer read. It is currently carried over on upgrade; removal is planned in the settings branch. |

The agreed approach is to remove each known obsolete key explicitly in the migration, as is done for `file_extensions`. Unknown keys are not deleted in general, because that would remove newer keys after a downgrade.

## Change Notification

- `add_listener(key, callback)` registers a callback for a top-level key. Callbacks are held weakly (`WeakMethod` or `weakref.ref`), so a widget is not kept alive by the settings.
- `set`, `update`, `replace`, `reload` and `reset` save the file and then call the listeners of every listened key whose value changed. Each listener receives a deep copy of the new value. A failing listener is reported and skipped.
- **Apply** and **Reset to defaults** in the Settings widget also call `refresh_from_settings()` on every open dock widget that defines it, for values a widget copied when it was built.
- Everything else reads its setting when it needs it, so it follows changes without a restart.

## The Settings Widget (ZZ)

- **Window:** opens as a floating window (`make_own_dock_popup`, `column_geometry`) and cannot be docked into the napari sidebar. `SettingsWidget.open_floating` reuses an open instance and can focus a section; 9A and 9B use this for **Check Settings**.
- **Form** (`SettingsForm`):
    - one collapsible section per object and per metadata field, with the keys in file order;
    - top-level sections open, nested ones collapsed.
- **Editors** (`_make_editor`):
    - checkbox for booleans;
    - spin box for integers (32-bit range unless specified);
    - double spin box for floats (4–8 decimals, so values round-trip without loss);
    - line edit for strings;
    - empty line edit for `null`;
    - multi-line editor for lists of strings, one entry per line;
    - a read-only label for any other shape.
    
    Each editor returns the original Python type, so **Apply** leaves untouched values unchanged.
- **Hints:** keys listed in `SETTING_HINTS` get an info icon. Its text is shown on hover and on click.
- **Filter:** case-insensitive; every word must appear in a key's dotted path. A section whose own name matches shows all its keys. The number of matches is shown, and "No setting matches the filter." when there are none.
- **Buttons:**

| Button | Effect |
| :--- | :--- |
| **Expand all / Collapse all** | Opens or closes every section, nested ones included. |
| **Apply** | `SettingsManager.replace` with the whole form (upgrade, save, notify), then refreshes open widgets. |
| **Reload from file** | Re-reads the file, discarding unapplied edits. A missing or unreadable file is refused and the settings in use are kept. |
| **Open settings.json** | Opens the file in the system's editor (writes it first if missing). Changes saved there are picked up with **Reload from file**. |
| **Reset to defaults** | After confirmation, replaces all settings, including the project directory, with the defaults. |

## Planned Changes

These changes are planned in a **separate settings branch**. Until it is merged, this page and the user page describe the current behaviour.

- **Hide the internal settings from the Settings widget:**
    - the `samples_metadata.fields` structure, except the two defaults;
    - the `sample_type` / `meas_geometry` item lists;
    - `uncomplete_ring_value`;
    - `assets.download_url`.
- **Delete** `rerun_interactive_edge_color`.
- **Delete** `processing.try_to_use_autocast`: remove it from `DEFAULT_SETTINGS` and from existing files in the migration. Mixed precision stays automatic when detection runs on a graphics card.
- **Remove** the obsolete `tables` block in the migration.
- **New "Advanced" group:** the tolerances and the measurement parameters move there.
- **Validate the project directory on Apply:** a path that is not an existing, accessible folder is rejected with a clear message.
