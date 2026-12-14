"""
Reader plugin for ROXAS AI-specific file formats.
"""

import ast
import json
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from PIL import Image

# Import SettingsManager to get file extensions
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._utils import make_binary_labels_colormap
from napari_roxas_ai._utils._rings_geometry import (
    UNDATED_OUTMOST_YEAR,
    update_rings_geometries,
)
from napari_roxas_ai._utils._rings_svg import read_rings_svg
from napari_roxas_ai._utils._metadata_keys import (
    SAMPLE_METADATA_PREFIXES,
    migrate_legacy_metadata_keys,
)

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None

# Get file extensions from settings
settings = SettingsManager()


def _map_sample_stem_path(
    meta: dict,
    *,
    opened_path: str,
    path_is_stem: bool,
) -> dict:
    """
    Ensure meta['sample_stem_path'] is a relative path (relative to project_directory)
    and valid on the current machine.

    Rules:
    - If metadata contains a relative path: keep it
    - If metadata contains an absolute path: convert to relative to project_directory
    - If metadata is missing or invalid: compute relative path from opened_path
    - Absolute paths must never be written back into metadata
    """

    project_dir = settings.get("project_directory")
    if not project_dir:
        return meta

    project_dir = Path(project_dir).resolve()
    stored = meta.get("sample_stem_path")

    opened = Path(opened_path)

    # Compute absolute expected stem from opened_path
    if path_is_stem:
        expected_abs = opened.resolve()
    else:
        base = Path(opened.name).stem
        base = Path(base).stem
        expected_abs = (opened.parent / base).resolve()

    def to_relative(abs_path: Path) -> str:
        try:
            return abs_path.relative_to(project_dir).as_posix()
        except ValueError:
            return abs_path.name

    # missing or invalid metadata -> recompute
    if not isinstance(stored, str) or not stored.strip():
        meta["sample_stem_path"] = to_relative(expected_abs)
        return meta

    p = Path(stored)

    # already relative -> keep as-is
    if not p.is_absolute():
        meta["sample_stem_path"] = p.as_posix()
        return meta

    # absolute path -> map to relative (whether it exists or not)
    meta["sample_stem_path"] = to_relative(p if p.exists() else expected_abs)
    return meta



def get_metadata_from_file(
    path: str, path_is_stem: bool = False
) -> Optional[dict]:
    """
    Get metadata from a JSON file.

    Parameters
    ----------
    path : str
        Path to the image file associated with the JSON metadata file

    Returns
    -------
    dict or None
        Metadata from JSON file, or None if no JSON metadata file exists
    """

    # Use the new nested structure for settings
    metadata_file_extension_parts = settings.get(
        "file_extensions.metadata_file_extension"
    )
    metadata_file_extension = "".join(metadata_file_extension_parts)

    # Check if metadata file exists
    if path_is_stem:
        metadata_path = Path(path + metadata_file_extension)
    else:
        metadata_path = Path(path).parent / (
            Path(Path(path).stem).stem + metadata_file_extension
        )

    if not metadata_path.exists():
        if path_is_stem:
            stem_name = Path(path).name
            project_dir = settings.get("project_directory")

            if project_dir:
                candidates = list(Path(project_dir).rglob(stem_name + metadata_file_extension))
                if len(candidates) > 0:
                    metadata_path = candidates[0]
                else:
                    print(
                        f"Error: Could not find metadata file: {metadata_path} for {path} "
                        f"(also not found under project_directory={project_dir})"
                    )
                    return None
            else:
                print(
                    f"Error: Could not find metadata file: {metadata_path} for {path} "
                    f"(project_directory not set)"
                )
                return None
        else:
            print(
                f"Error: Could not find metadata file: {metadata_path} for {path}"
            )
            return None

    # Load metadata from JSON file
    try:
        with open(metadata_path) as f:
            meta = json.load(f)

        # Samples prepared with an older version still carry the old key names
        meta = migrate_legacy_metadata_keys(meta)

        return _map_sample_stem_path(
            meta,
            opened_path=path,
            path_is_stem=path_is_stem,
        )
    except (json.JSONDecodeError, UnicodeDecodeError):
        print(f"Error: Could not parse JSON metadata file: {metadata_path}")
        return None


def read_cells_file(path: str) -> Tuple[np.ndarray, dict, str]:
    """
    Read a cells file and return it as a labels layer.

    Parameters
    ----------
    path : str
        Path to the cells file

    Returns
    -------
    tuple
        (data, add_kwargs, layer_type) for the cells image
    """
    # Open the image file
    with Image.open(path) as img:
        # Convert to numpy array
        data = np.array(img).astype(float)

    # Normalize the data to 0-1 range (except if there is a single value)
    if np.max(data) - np.min(data) > 0:
        data = (data - np.min(data)) / (np.max(data) - np.min(data))
    else:
        data = np.zeros_like(data)

    # Create add_kwargs
    filename = Path(path).name
    layer_name = Path(filename).stem
    add_kwargs = {"name": layer_name}

    # Try to get sample scale from metadata file
    metadata = get_metadata_from_file(path)
    if metadata and "spatial_resolution" in metadata:
        scale_value = 1 / float(metadata["spatial_resolution"])
        add_kwargs["scale"] = [scale_value, scale_value]

    # Try to get tablular data associated with the cells
    cells_table_file_extension = "".join(
        settings.get("file_extensions.cells_table_file_extension")
    )
    cells_table_path = Path(path).parent / (
        Path(layer_name).stem + cells_table_file_extension
    )
    if cells_table_path.exists():
        df = pd.read_csv(
            cells_table_path,
            sep=";",
            index_col=None,
            converters={"centroid": ast.literal_eval},  # legacy
        )
        add_kwargs["features"] = df

    # Try to get sample metadata and cells metadata from metadata file
    add_kwargs["metadata"] = {}
    if metadata:
        metadata_keys = [
            key
            for key in metadata
            if key.startswith((*SAMPLE_METADATA_PREFIXES, "cells_"))
        ]
        add_kwargs["metadata"].update(
            {key: metadata[key] for key in metadata_keys}
        )

    add_kwargs["metadata"]["path"] = path
    # Freshly loaded from disk: nothing to save until the layer is modified
    add_kwargs["metadata"]["_is_dirty"] = False

    # Create a colormap for the cells
    colormap = make_binary_labels_colormap(create_random_color=False)
    add_kwargs["colormap"] = colormap

    return data.astype(int), add_kwargs, "labels"


def read_rings_file(path: str) -> Tuple[np.ndarray, dict, str]:
    """
    Read a rings file (``<sample>.rings.svg``) and return it as a labels
    layer: its ring boundaries rasterized at the size of the SVG, labelled
    by year (counted back from the sample's outmost complete ring year).

    Parameters
    ----------
    path : str
        Path to the rings file

    Returns
    -------
    tuple
        (data, add_kwargs, layer_type) for the rings image
    """
    rings_path = Path(path)
    sample_name = rings_path.name[: -len(".rings.svg")]
    add_kwargs = {"name": f"{sample_name}.rings"}

    # Try to get sample scale from metadata file
    metadata = get_metadata_from_file(path) or {}
    if "spatial_resolution" in metadata:
        scale_value = 1 / float(metadata["spatial_resolution"])
        add_kwargs["scale"] = [scale_value, scale_value]

    boundaries, image_shape = read_rings_svg(rings_path)
    last_year = metadata.get("rings_outmost_complete_year")
    try:
        last_year = int(last_year)
    except (ValueError, TypeError):
        last_year = UNDATED_OUTMOST_YEAR
    features, data, colormap = update_rings_geometries(
        rings_table=pd.DataFrame({"RBXY": boundaries}),
        last_year=last_year,
        image_shape=image_shape,
    )
    add_kwargs["features"] = features
    add_kwargs["colormap"] = colormap

    # Try to get sample metadata and rings metadata from metadata file
    add_kwargs["metadata"] = {
        key: value
        for key, value in metadata.items()
        if key.startswith((*SAMPLE_METADATA_PREFIXES, "rings_"))
    }
    add_kwargs["metadata"]["path"] = path
    # Freshly loaded from disk: nothing to save until the layer is modified
    add_kwargs["metadata"]["_is_dirty"] = False

    return data, add_kwargs, "labels"


def read_scan_file(path: str) -> Tuple[np.ndarray, dict, str]:
    """
    Read an image file and return it as a napari layer.

    Parameters
    ----------
    path : str
        Path to the image file

    Returns
    -------
    napari.layers.Image
        Image layer for napari
    """

    # Skip non-image files
    image_file_extensions = settings.get(
        "file_extensions.image_file_extensions",
    )

    file_ext = Path(path).suffix.lower()
    if file_ext not in image_file_extensions:
        return None

    # Get metadata from associated JSON file
    metadata = get_metadata_from_file(path)

    with Image.open(path) as img:
        data = np.array(img)

    # Create add_kwargs
    filename = Path(path).name
    layer_name = Path(filename).stem
    add_kwargs = {"name": layer_name}

    # Try to get sample scale from metadata file
    if metadata and "spatial_resolution" in metadata:
        scale_value = 1 / float(metadata["spatial_resolution"])
        add_kwargs["scale"] = [scale_value, scale_value]

    # Try to get sample metadata and scan metadata from metadata file
    add_kwargs["metadata"] = {}
    if metadata:
        metadata_keys = [
            key
            for key in metadata
            if key.startswith((*SAMPLE_METADATA_PREFIXES, "scan_"))
        ]
        add_kwargs["metadata"].update(
            {key: metadata[key] for key in metadata_keys}
        )
    add_kwargs["metadata"]["path"] = path

    return data, add_kwargs, "image"
