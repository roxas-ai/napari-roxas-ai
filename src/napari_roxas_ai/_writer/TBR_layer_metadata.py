"""
The metadata the layer writers used to write: until the sample's metadata is
saved as a whole, saving a layer writes its keys to the metadata file.
"""

import json
from pathlib import Path
from typing import Union

from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._utils._metadata_keys import (
    RUN_METADATA_PREFIXES,
    SAMPLE_METADATA_PREFIXES,
    migrate_legacy_metadata_keys,
    sanitize_metadata_floats,
)
from napari_roxas_ai._workspace.file_names import Suffix
from napari_roxas_ai._workspace.operations import TBR_LAYER_STEM
from napari_roxas_ai._workspace.paths import SamplePaths

settings = SettingsManager()


def TBR_update_metadata_file(
    path: str, metadata: dict, keys_prefix: Union[str, tuple[str, ...]]
) -> str:
    """
    Add the keys of ``metadata`` starting with ``keys_prefix`` to a metadata
    file (created with the sample keys of ``metadata`` if it doesn't exist).
    Returns the path of the file.
    """
    path_p = Path(path)

    if path_p.exists():
        with path_p.open("r", encoding="utf-8") as f:
            existing_metadata = json.load(f)
        existing_metadata = migrate_legacy_metadata_keys(existing_metadata)
    else:
        existing_metadata = {
            k: v
            for k, v in (metadata or {}).items()
            if isinstance(k, str)
            and k.startswith(SAMPLE_METADATA_PREFIXES)
            and k != TBR_LAYER_STEM
        }

    src_meta = metadata or {}
    existing_metadata.update(
        {
            k: v
            for k, v in src_meta.items()
            if isinstance(k, str) and k.startswith(keys_prefix)
        }
    )

    sample_name = src_meta.get("sample_name")
    if not isinstance(sample_name, str) or not sample_name.strip():
        filename = path_p.name
        if filename.endswith(Suffix.METADATA.value):
            sample_name = filename[: -len(Suffix.METADATA.value)]
        else:
            sample_name = path_p.stem
    existing_metadata["sample_name"] = sample_name
    existing_metadata = sanitize_metadata_floats(existing_metadata)

    with path_p.open("w", encoding="utf-8") as f:
        json.dump(existing_metadata, f, indent=4)

    return str(path_p)


def TBR_write_layer_metadata(
    paths: SamplePaths, layer_name: str, metadata: dict
) -> Path | None:
    """
    Write the keys of a scan, cells or rings layer's metadata to its
    sample's metadata file; None for other layers.
    """
    prefixes = {
        "scan_file_extension": ("scan_",),
        "cells_file_extension": ("cells_", *RUN_METADATA_PREFIXES),
        # The reference series of the dating, set by crossdating
        "rings_file_extension": (
            "rings_",
            "reference_series",
            *RUN_METADATA_PREFIXES,
        ),
    }
    for setting, keys_prefix in prefixes.items():
        if layer_name.endswith(settings.get(f"file_extensions.{setting}")[0]):
            TBR_update_metadata_file(
                str(paths.metadata), metadata, keys_prefix
            )
            return paths.metadata
    return None
