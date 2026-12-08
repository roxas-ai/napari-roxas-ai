import json
import os
import warnings
import weakref
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# Encoding used to read settings.json. "utf-8-sig" is plain UTF-8 except that
# it also accepts a leading byte order mark, which Windows editors such as
# Notepad and PowerShell add when saving. Reading with plain "utf-8" would
# reject such a file, which is a needless way to lose someone's settings.
SETTINGS_READ_ENCODING = "utf-8-sig"

# Encoding used to write settings.json. Written without a BOM and, because
# json.dump escapes non-ASCII by default, as pure ASCII.
SETTINGS_WRITE_ENCODING = "utf-8"

# ---------------------------------------------------------------------------
# Default settings
# ---------------------------------------------------------------------------
# SINGLE SOURCE OF TRUTH for default settings. When adding a new setting, add
# it here and nowhere else: at runtime every key missing from a user's
# settings.json is filled in from this dictionary, while the values the user
# already has are left untouched (see SettingsManager._load_settings).
#
# Never mutate this dictionary; hand out deepcopy()s of it.
DEFAULT_SETTINGS: Dict[str, Any] = {
    "project_directory": None,  # Current project directory
    # Metadata settings with fields for UI
    "samples_metadata": {
        "fields": [
            {
                "id": "sample_name",
                "label": "Name",
                "widget_type": "QLineEdit",
                "read_only": True,
                "required": True,
            },
            # In anticipation of better inclusion of the stem path
            # {
            #     "id": "sample_stem_path",
            #     "label": "Stem Path",
            #     "widget_type": "QLineEdit",
            #     "read_only": True,
            #     "required": True,
            # },
            {
                "id": "sample_type",
                "label": "Type",
                "widget_type": "QComboBox",
                "items": ["conifer", "angiosperm"],
                "editable": True,
                "required": True,
            },
            {
                "id": "meas_geometry",
                "label": "Geometry",
                "widget_type": "QComboBox",
                "items": ["linear", "circular"],
                "editable": True,
                "required": True,
            },
            {
                "id": "spatial_resolution",
                "label": "Spatial Resolution (px/µm)",
                "widget_type": "QDoubleSpinBox",
                "default": 2.267574,
                "min": 0.001,
                "max": 1000.0,
                "step": 0.1,
                "decimals": 6,
                "required": True,
            },
            {
                "id": "rings_outmost_complete_year",
                "label": "Outmost Complete Ring Year",
                "widget_type": "QSpinBox",
                "default": 9999,
                "min": -1000000,
                "max": 9999,
                "special_value_text": "Not set",
                "required": True,
            },
        ]
    },
    # File extension settings
    "file_extensions": {
        "scan_file_extension": [
            ".scan",
            ".jpg",
        ],  # Parts of scan file extension
        "metadata_file_extension": [
            ".metadata",
            ".json",
        ],  # Parts of metadata file extension
        "cells_file_extension": [
            ".cells",
            ".png",
        ],  # Parts of cells file extension
        "cells_table_file_extension": [
            ".cells_table",
            ".csv",
        ],  # And those of the cells table
        "rings_file_extension": [
            ".rings",
            ".tif",
        ],  # Parts of rings file extension
        "rings_table_file_extension": [
            ".rings_table",
            ".csv",
        ],  # And those of the rings table
        "crossdating_file_extension": [
            ".crossdating",
            ".txt",
        ],  # Parts of tucson file extension
        "roxas_file_extensions": [
            ".scan",
            ".cells",
            ".rings",
            ".metadata",
        ],  # roxas file extensions
        "image_file_extensions": [
            ".jpg",
            ".jpeg",
            ".png",
            ".tif",
            ".tiff",
            ".bmp",
            ".jp2",
        ],  # Supported image file extensions
        "text_file_extensions": [
            ".rwl",  # for tucson files
            ".tuc",  # for tucson files
            ".txt",
            ".csv",
            ".tsv",
        ],  # Supported text file extensions
    },
    "assets": {
        # Where the models and sample data are downloaded from; {version} is
        # the plugin version, {archive} the archive name (e.g. cells_models)
        "download_url": "https://huggingface.co/roxas-ai/napari-roxas-ai/resolve/{archive}/{version}/{archive}.zip",
    },
    "processing": {
        "try_to_use_gpu": False,  # Try to use GPU if available
        "try_to_use_autocast": False,  # Try to use autocast if available
    },
    "vectorization": {
        "cells_tolerance": 1,  # Default tolerance in pixels for cells vectorization
        "cells_edge_width": 5,  # Default line thickness in pixels for vector shapes visualization
        "cells_edge_color": "blue",  # Default color for vector shapes visualization
        "cells_face_color": "cyan",  # Default color for vector shapes visualization (also used for cells edition in raster mode)
        "rings_tolerance": 5,  # Default tolerance in pixels for rings vectorization
        "rings_edge_width": 7,  # Default line thickness in pixels for vector shapes visualization
        "rings_edge_color": "black",  # Default color for vector shapes visualization
        "rerun_interactive_edge_color": "lime",  # Default color for vector shapes visualization
    },
    "rasterization": {
        "uncomplete_ring_value": -1,
        "uncomplete_ring_color": "red",
        "rings_color_sequence": [
            "blue",
            "green",
            "yellow",
            "purple",
            "orange",
            "cyan",
            "brown",
            "pink",
            "gray",
            "lime",
        ],
        "cells_color": "lime",
    },
    "measurements": {
        "cluster_dbl_cwt_threshold": 3.0,  # Default cluster DBL/CWT threshold in µm
        "cells_smoothing_kernel_size": 1,  # Default smoothing kernel size (1 to disable)
        "relwidth_cwt_integration": 0.75,  # Default wall fraction for thickness measurement
        "cells_tangential_angle": 0.0,  # Default sample angle in degrees (clockwise)
        "lower_limit_cwt_iqr_multiplier": 1.5,  # IQR multiplier for the lower CWT outlier fence
        "upper_limit_cwt_iqr_multiplier": 3.0,  # IQR multiplier for the upper CWT outlier fence
        "opposite_cwt_ratio_limit": 1.5,  # Max CWT ratio between opposite cell sides
        "opposite_cwt_percentile_exception": 0.6,  # Percentile threshold to exempt thin walls from opposite ratio filtering
        "adjacent_cwt_ratio_limit": 3.0,  # Max CWT ratio between a side and its adjacent sides
    },
    "cwt_visualization": {
        "enabled": True,  # Enable CWT circle visualization
        "sample_interval": 25,  # Sample interval (every N-th cell)
        "included_color": "lime",  # Color for included CWT measurements
        "excluded_color": "red",  # Color for excluded CWT measurements
        "edge_width": 3.0,  # Circle edge width in pixels
    },
    "annotated_image": {
        "cell_opacity": 50,  # Opacity percentage of the cells overlay (0-100)
        "cell_fill_color": "yellow",  # Fill color for cell lumina
        "year_label_size": 20,  # Label size for calendar years as percentage of mean ring width (min 12 px)
        "scale_factor": 1.0,  # Scale factor for resizing the annotated image (1.0 = original dimensions)
        "quality": 75,  # JPEG quality (1-100) of the annotated image
    },
}


# Specific (single_step, decimals) for float settings by dotted path.
# Float settings not listed here fall back to (1.0, DEFAULT_SETTINGS_FLOAT_DECIMALS).
FLOAT_SETTING_SPECS: Dict[str, Tuple[float, int]] = {
    "measurements.cluster_dbl_cwt_threshold": (0.1, 2),
    "measurements.relwidth_cwt_integration": (0.05, 2),
    "measurements.cells_tangential_angle": (1.0, 2),
    "measurements.lower_limit_cwt_iqr_multiplier": (0.1, 2),
    "measurements.upper_limit_cwt_iqr_multiplier": (0.1, 2),
    "measurements.opposite_cwt_ratio_limit": (0.1, 2),
    "measurements.opposite_cwt_percentile_exception": (0.05, 2),
    "measurements.adjacent_cwt_ratio_limit": (0.1, 2),
    "cwt_visualization.edge_width": (0.5, 1),
    "annotated_image.scale_factor": (0.01, 2),
}

DEFAULT_SETTINGS_FLOAT_DECIMALS = 4


def sanitize_settings_floats(
    obj: Any,
    prefix: str = "",
    default_decimals: int = DEFAULT_SETTINGS_FLOAT_DECIMALS,
) -> Any:
    """
    Recursively round float values in settings to prevent IEEE 754 precision artifacts.

    Parameters
    ----------
    obj : Any
        The settings object (dict, list, float, etc.) to sanitize.
    prefix : str
        The dotted key prefix representing the position in the settings tree.
    default_decimals : int, default 4
        Fallback decimal places for floats without a specific spec.

    Returns
    -------
    Any
        A sanitized copy of the settings object.
    """
    if isinstance(obj, float):
        spec = FLOAT_SETTING_SPECS.get(prefix)
        if spec is not None:
            decimals = spec[1]
        else:
            leaf = prefix.split(".")[-1] if prefix else ""
            leaf_spec = FLOAT_SETTING_SPECS.get(leaf)
            decimals = (
                leaf_spec[1] if leaf_spec is not None else default_decimals
            )
        return round(obj, decimals)

    if isinstance(obj, dict):
        if "decimals" in obj and isinstance(obj.get("default"), float):
            field_decimals = int(obj["decimals"])
            res = {}
            for k, v in obj.items():
                p = f"{prefix}.{k}" if prefix else str(k)
                if k == "default" and isinstance(v, float):
                    res[k] = round(v, field_decimals)
                else:
                    res[k] = sanitize_settings_floats(
                        v, prefix=p, default_decimals=default_decimals
                    )
            return res

        return {
            k: sanitize_settings_floats(
                v,
                prefix=f"{prefix}.{k}" if prefix else str(k),
                default_decimals=default_decimals,
            )
            for k, v in obj.items()
        }

    if isinstance(obj, (list, tuple)):
        res = [
            sanitize_settings_floats(
                item, prefix=prefix, default_decimals=default_decimals
            )
            for item in obj
        ]
        return tuple(res) if isinstance(obj, tuple) else res

    return obj


# ---------------------------------------------------------------------------
# Legacy settings migration
# ---------------------------------------------------------------------------
# The settings file lives next to the installed package and survives a
# `pip uninstall`, so a settings.json written by any past version can show up
# under a current install. Settings variable names are not renamed any more,
# but the renames that already happened still have to be applied, otherwise the
# stale names silently keep their old (now unused) meaning.
#
# Entries in "measurements" that were renamed. The user's value is carried over
# to the new name.
LEGACY_MEASUREMENTS_KEY_RENAMES = {
    "cells_cluster_separation_threshold": "cluster_dbl_cwt_threshold",
    "cells_integration_interval": "relwidth_cwt_integration",
}

# Sample metadata field ids that were renamed. These ids end up verbatim as the
# keys of a sample's .metadata.json, so a stale id here is what makes freshly
# prepared samples unreadable by the current code.
LEGACY_METADATA_FIELD_ID_RENAMES = {
    "sample_geometry": "meas_geometry",
    "sample_scale": "spatial_resolution",
}


def _merge_defaults(defaults: Dict[str, Any], stored: Dict[str, Any]) -> Dict[str, Any]:
    """
    Complete `stored` with everything missing from `defaults`.

    Values already present in `stored` always win, so a user never loses a
    setting they changed (e.g. "try_to_use_gpu": true). Keys that only exist in
    `stored` are kept as well. Lists are treated as single values and are never
    merged element-wise, because a user is expected to be able to shorten e.g.
    "rings_color_sequence"; the one list that does get merged is the sample
    metadata field list, handled separately by _merge_metadata_fields().
    """
    merged = deepcopy(stored)
    for key, default_value in defaults.items():
        if key not in merged:
            merged[key] = deepcopy(default_value)
        elif isinstance(default_value, dict) and isinstance(merged[key], dict):
            merged[key] = _merge_defaults(default_value, merged[key])
    return merged


def _merge_metadata_fields(
    default_fields: List[Dict[str, Any]], stored_fields: Any
) -> List[Dict[str, Any]]:
    """
    Merge the sample metadata field definitions by field id.

    New fields shipped with a newer version are inserted at their default
    position, existing fields keep the properties the user set, and fields the
    user added themselves are kept at the end of the list.
    """
    if not isinstance(stored_fields, list):
        return deepcopy(default_fields)

    stored_by_id = {
        field["id"]: field
        for field in stored_fields
        if isinstance(field, dict) and isinstance(field.get("id"), str)
    }

    merged = []
    for default_field in default_fields:
        stored_field = stored_by_id.pop(default_field["id"], None)
        if stored_field is None:
            merged.append(deepcopy(default_field))
        else:
            merged.append(_merge_defaults(default_field, stored_field))

    # Fields that are not part of the defaults are user additions, keep them
    merged.extend(deepcopy(field) for field in stored_by_id.values())
    return merged


def _migrate_legacy_field_ids(fields: List[Any]) -> List[Any]:
    """
    Rename sample metadata fields whose id changed in a past version.

    A rename means the field definition itself changed (label, widget), so the
    current definition is taken as a whole; only the user's chosen `default`
    value is carried over, as it keeps its meaning across the rename.
    """
    defaults_by_id = {
        field["id"]: field
        for field in DEFAULT_SETTINGS["samples_metadata"]["fields"]
    }
    present_ids = {
        field.get("id") for field in fields if isinstance(field, dict)
    }

    migrated = []
    for field in fields:
        if not isinstance(field, dict):
            continue

        new_id = LEGACY_METADATA_FIELD_ID_RENAMES.get(field.get("id"))
        if new_id is None:
            migrated.append(field)
            continue

        if new_id in present_ids:
            # The current field is already there, drop the stale duplicate
            continue

        new_field = deepcopy(
            defaults_by_id.get(new_id, {**field, "id": new_id})
        )
        if "default" in field and "default" in new_field:
            new_field["default"] = field["default"]
        migrated.append(new_field)

    return migrated


def _migrate_legacy_settings(stored: Dict[str, Any]) -> Dict[str, Any]:
    """
    Apply every rename that happened in a past version to a loaded settings
    dictionary, carrying the user's values over to the current names.
    """
    migrated = deepcopy(stored)

    measurements = migrated.get("measurements")
    if isinstance(measurements, dict):
        for old_key, new_key in LEGACY_MEASUREMENTS_KEY_RENAMES.items():
            if old_key in measurements:
                value = measurements.pop(old_key)
                measurements.setdefault(new_key, value)

    samples_metadata = migrated.get("samples_metadata")
    if isinstance(samples_metadata, dict) and isinstance(
        samples_metadata.get("fields"), list
    ):
        samples_metadata["fields"] = _migrate_legacy_field_ids(
            samples_metadata["fields"]
        )

    return migrated


def upgrade_settings(stored: Dict[str, Any]) -> Dict[str, Any]:
    """
    Bring a settings dictionary loaded from disk up to date.

    Renames legacy keys, then fills in everything that is missing from the
    defaults. Values the user already has are never overwritten.

    Parameters
    ----------
    stored : dict
        Settings as loaded from a settings.json file.

    Returns
    -------
    dict
        A new, complete settings dictionary.
    """
    migrated = _migrate_legacy_settings(stored)
    merged = _merge_defaults(DEFAULT_SETTINGS, migrated)

    # _merge_defaults leaves a value alone when it is not a dict, so a
    # hand-edited "samples_metadata": null (or a list) survives the merge and
    # the field merge below would raise on it, which means a failed import
    # rather than a settings file the user can still fix. Such a value carries
    # no field definitions, so the defaults replace it -- the same fallback
    # _merge_metadata_fields() already applies to a "fields" that is not a list.
    if not isinstance(merged.get("samples_metadata"), dict):
        merged["samples_metadata"] = deepcopy(
            DEFAULT_SETTINGS["samples_metadata"]
        )

    if not isinstance(merged.get("cwt_visualization"), dict):
        merged["cwt_visualization"] = deepcopy(
            DEFAULT_SETTINGS["cwt_visualization"]
        )

    # The field list is a list of dicts and needs to be merged by field id
    merged["samples_metadata"]["fields"] = _merge_metadata_fields(
        DEFAULT_SETTINGS["samples_metadata"]["fields"],
        merged["samples_metadata"].get("fields"),
    )

    return merged


def _is_accessible_directory(path: Any) -> bool:
    """
    Check whether `path` is an existing, accessible directory.

    Safely handles PermissionError and OSError when inspecting directories
    across user profiles on multi-user systems.
    """
    if not path:
        return False
    try:
        p = Path(path).resolve()
        return p.is_dir() and os.access(p, os.R_OK | os.X_OK)
    except (PermissionError, OSError):
        return False


class SettingsManager:
    """
    Manages plugin settings, including loading, saving, and accessing settings.

    This class implements the Singleton pattern to ensure only one instance
    exists throughout the application. This guarantees that settings are
    consistent across all components of the plugin.

    The settings are stored in a JSON file located in the _settings module
    directory. The file is automatically created with default values if it
    doesn't exist, and an existing file is upgraded in place on load: legacy
    key names are renamed and settings added by a newer version are filled in
    from the defaults, while values the user changed are kept.

    Usage:
        # Get the settings manager instance
        settings = SettingsManager()

        # Get a setting value (supports dot notation for nested settings)
        value = settings.get('samples_metadata.fields', default_value)

        # Set a setting value (supports dot notation for nested settings)
        settings.set('processing.try_to_use_gpu', True)

        # Be told when a top-level setting changes, wherever it was changed
        settings.add_listener('project_directory', self._on_directory_changed)
    """

    # Class variables for Singleton implementation
    _instance = None  # Stores the single instance
    _settings = None  # Stores the loaded settings
    _settings_file = None  # Stores the path to settings file

    def __new__(cls):
        """
        Singleton implementation: ensures only one instance of SettingsManager exists.
        Returns the existing instance if already created, or creates a new one.
        """
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._initialize()
        return cls._instance

    def _initialize(self):
        """
        Initialize the settings manager by loading settings from file.
        Called only once when the singleton instance is first created.
        """
        self._settings = {}
        # Top-level key -> weak references to the callbacks listening to it
        self._listeners: Dict[str, List[Any]] = {}
        self._load_settings()

    @property
    def settings_file(self) -> Path:
        """
        Get the path to the settings file.

        Returns:
            Path: The full path to the settings.json file
        """
        if self._settings_file is None:
            # Use the _settings module directory to store the settings file
            settings_dir = Path(__file__).parent.absolute()
            self._settings_file = settings_dir / "settings.json"
        return self._settings_file

    def _load_settings(self):
        """
        Load settings from the JSON file.

        If the file exists, its content is upgraded to the current schema
        (legacy keys renamed, missing keys filled in from the defaults) and
        written back if anything changed, so that a settings.json left behind
        by an older install keeps working without losing user values.

        If the file doesn't exist, it is created from the defaults. If it
        exists but cannot be read, the defaults are used for this session only
        and the file is left untouched (see _fall_back_to_defaults).
        """
        if not self.settings_file.exists():
            # Create default settings if file doesn't exist
            self.reset()
            return

        try:
            with open(self.settings_file, encoding=SETTINGS_READ_ENCODING) as f:
                stored = json.load(f)
        except (OSError, UnicodeDecodeError, json.JSONDecodeError) as e:
            self._fall_back_to_defaults(f"could not be read ({e})")
            return

        if not isinstance(stored, dict):
            self._fall_back_to_defaults(
                "does not contain a JSON object at the top level"
            )
            return

        self._settings = upgrade_settings(stored)
        self._settings = sanitize_settings_floats(self._settings)

        # Validate project directory accessibility (e.g. multi-user PC profile changes or deleted paths)
        project_dir = self._settings.get("project_directory")
        if project_dir is not None and not _is_accessible_directory(project_dir):
            message = (
                f"Configured project directory '{project_dir}' is inaccessible or "
                "does not exist. Resetting project directory to None."
            )
            print(f"[settings] {message}")
            warnings.warn(message, RuntimeWarning, stacklevel=2)
            try:
                from napari.utils.notifications import show_warning

                show_warning(message)
            except Exception:
                pass
            self._settings["project_directory"] = None

        # Only touch the file when the upgrade actually changed something
        if self._settings != stored:
            self.save_settings()

    def _fall_back_to_defaults(self, problem: str) -> None:
        """
        Use the defaults for this session without writing them to the file.

        An unreadable file is nearly always a typo in a hand-edited one. Saving
        the defaults over it would silently destroy every value the user had
        set, so the file is left exactly as it is and the reason is reported
        instead, giving them the chance to fix the typo. Settings are only ever
        overwritten on an explicit reset().
        """
        message = (
            f"The ROXAS AI settings file {self.settings_file} {problem}. "
            "The default settings are used for this session. The file has not "
            "been modified, so you can correct it and restart."
        )
        print(f"[settings] {message}")
        warnings.warn(message, RuntimeWarning, stacklevel=3)

        self._settings = deepcopy(DEFAULT_SETTINGS)

    def add_listener(self, key: str, callback: Callable[[Any], None]) -> None:
        """
        Call `callback(new_value)` whenever the top-level setting `key` changes.

        Every way of changing the settings notifies the listeners (set, update,
        replace, reload and reset), so a value shown by several widgets stays
        the same in all of them, whichever widget or menu changed it.

        The callback is held weakly: a widget that registers one of its methods
        is not kept alive by the settings, and a callback whose owner is gone
        is dropped silently.

        Args:
            key: The top-level setting to watch, e.g. "project_directory"
            callback: Called with the new value after the change was saved
        """
        if hasattr(callback, "__self__"):
            reference = weakref.WeakMethod(callback)
        else:
            reference = weakref.ref(callback)
        self._listeners.setdefault(key, []).append(reference)

    def _listened_values(self) -> Dict[str, Any]:
        """Copy of the current values of every setting someone listens to."""
        return {
            key: deepcopy(self._settings.get(key)) for key in self._listeners
        }

    def _notify_listeners(self, previous: Dict[str, Any]) -> None:
        """
        Call the listeners of every setting that differs from `previous`.

        A failing listener is reported and skipped, it must not make the
        change itself fail nor keep the other listeners from being called.
        """
        for key, references in self._listeners.items():
            value = self._settings.get(key)
            if previous.get(key) == value:
                continue

            alive = []
            for reference in references:
                callback = reference()
                if callback is None:
                    continue
                alive.append(reference)
                try:
                    callback(deepcopy(value))
                except Exception as e:
                    print(f"[settings] Listener for '{key}' failed: {e}")
            references[:] = alive

    def save_settings(self):
        """
        Save current settings to the JSON file.

        Writes the settings dictionary to the settings file with pretty formatting.
        """
        self._settings = sanitize_settings_floats(self._settings)
        with open(
            self.settings_file, "w", encoding=SETTINGS_WRITE_ENCODING
        ) as f:
            json.dump(self._settings, f, indent=4)

    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a setting value by key.
        Supports nested settings using dot notation (e.g., 'processing.try_to_use_gpu')

        Args:
            key: The setting key to retrieve
            default: Value to return if key doesn't exist

        Returns:
            The setting value or the default if key doesn't exist
        """
        if "." not in key:
            return self._settings.get(key, default)

        # Handle nested keys
        keys = key.split(".")
        current = self._settings

        for k in keys[:-1]:
            if k not in current:
                return default
            current = current[k]

        if not isinstance(current, dict) or keys[-1] not in current:
            return default

        return current.get(keys[-1], default)

    def set(self, key: str, value: Any):
        """
        Set a setting value and save to file.
        Supports nested settings using dot notation (e.g., 'processing.try_to_use_gpu')

        Args:
            key: The setting key to set
            value: The value to assign to the setting
        """
        previous = self._listened_values()

        if "." not in key:
            self._settings[key] = sanitize_settings_floats(value, prefix=key)
            self.save_settings()
            self._notify_listeners(previous)
            return

        # Handle nested keys
        keys = key.split(".")
        current = self._settings

        # Navigate to the correct nested dictionary
        for k in keys[:-1]:
            if k not in current:
                current[k] = {}
            current = current[k]

        # Set the value
        current[keys[-1]] = sanitize_settings_floats(value, prefix=key)
        self.save_settings()
        self._notify_listeners(previous)

    def update(self, settings_dict: Dict[str, Any]):
        """
        Update multiple settings at once and save to file.

        IMPORTANT for developers:
        New default settings belong in DEFAULT_SETTINGS at the top of this
        module, which is the single source of truth. At runtime, any keys
        missing from the user's settings.json are populated from there by
        _load_settings().

        Args:
            settings_dict: Dictionary of settings to update
        """
        previous = self._listened_values()
        self._settings.update(settings_dict)
        self._settings = sanitize_settings_floats(self._settings)
        self.save_settings()
        self._notify_listeners(previous)

    def as_dict(self) -> Dict[str, Any]:
        """
        Return a copy of all settings.

        A copy rather than the live dictionary, because get() hands out the
        nested objects themselves: a caller editing the result -- the settings
        widget does exactly that -- would otherwise change the running settings
        by accident, and without saving them.

        Returns:
            A deep copy of the complete settings dictionary
        """
        return deepcopy(self._settings)

    def replace(self, new_settings: Dict[str, Any]) -> None:
        """
        Replace all settings at once and save them in a single file write.

        Used by the settings widget, which always holds the complete tree.
        `set()` would write the file once per field, and `update()` is a shallow
        dict.update. Going through upgrade_settings() keeps the invariant that
        the settings in memory are complete and use the current key names.

        Args:
            new_settings: The complete settings dictionary to store
        """
        previous = self._listened_values()
        self._settings = sanitize_settings_floats(upgrade_settings(new_settings))
        self.save_settings()
        self._notify_listeners(previous)

    def reload(self) -> bool:
        """
        Re-read the settings file, picking up a change made outside the plugin.

        Refuses to reload a file that is gone or unreadable, rather than falling
        back to the defaults: the settings held in memory are the better copy in
        that case, and _load_settings() would write the defaults over a merely
        missing file.

        Returns:
            True if the file was read, False if it was left alone
        """
        if not self.settings_file.exists():
            return False

        try:
            with open(
                self.settings_file, encoding=SETTINGS_READ_ENCODING
            ) as f:
                if not isinstance(json.load(f), dict):
                    return False
        except (OSError, UnicodeDecodeError, json.JSONDecodeError):
            return False

        previous = self._listened_values()
        self._load_settings()
        self._notify_listeners(previous)
        return True

    def reset(self):
        """
        Reset all settings to default values and save to file.

        This is the only place that discards user values: everything a user
        changed, added or shortened is replaced by the defaults. It is meant to
        be reachable only through a deliberate action, such as a "reset to
        defaults" button, never as a fallback when something goes wrong.
        """
        previous = self._listened_values()
        self._settings = deepcopy(DEFAULT_SETTINGS)
        self.save_settings()
        self._notify_listeners(previous)
