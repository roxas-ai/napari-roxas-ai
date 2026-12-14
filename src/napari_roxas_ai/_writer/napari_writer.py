"""
napari's writers (File > Save): they write the files of a cells or rings
layer, nothing else (no tables, no metadata, no annotated image).
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import pandas as pd

from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._workspace.operations import TBR_LAYER_STEM
from napari_roxas_ai._workspace.paths import SamplePaths

from .files import write_cells, write_rings

if TYPE_CHECKING:
    DataType = Any | Sequence[Any]
    FullLayerData = tuple[DataType, dict, str]

settings = SettingsManager()


def layer_paths(path: str, metadata: dict) -> SamplePaths:
    """The sample of a layer: the stem in its metadata, else the one of
    ``path`` (a sample file, or the stem itself)."""
    stem = metadata.get(TBR_LAYER_STEM)
    if isinstance(stem, str) and stem.strip():
        return SamplePaths(stem)
    try:
        return SamplePaths.of_file(path)
    except ValueError:
        return SamplePaths(str(path))


def write_layer(
    paths: SamplePaths, name: str, data: Any, features: pd.DataFrame
) -> list[Path]:
    """Write the file of a cells or rings layer (nothing for others): its
    measurement table is written by measuring only."""
    cells_ext = settings.get("file_extensions.cells_file_extension")[0]
    rings_ext = settings.get("file_extensions.rings_file_extension")[0]
    if name.endswith(cells_ext):
        return write_cells(paths, data)
    if name.endswith(rings_ext):
        return write_rings(paths, features, np.shape(data)[:2])
    return []


def write_single_layer(path: str, data: Any, meta: dict) -> list[str]:
    """napari's writer of one layer: ``meta`` holds its attributes."""
    paths = layer_paths(path, meta.get("metadata") or {})
    features = meta.get("features")
    if features is None:
        features = pd.DataFrame()
    written = write_layer(paths, meta["name"], data, features)
    return [str(file) for file in written]


def write_multiple_layers(path: str, data: list[FullLayerData]) -> list[str]:
    """napari's writer of several layers: (data, meta, layer type) each."""
    written = []
    for layer_data, layer_meta, _ in data:
        written += write_single_layer(path, layer_data, layer_meta)
    return list(dict.fromkeys(written))
