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

from napari_roxas_ai._workspace.files import CELLS, RINGS, Rings
from napari_roxas_ai._workspace.keys import Kind, kind_in
from napari_roxas_ai._workspace.operations import TBR_LAYER_STEM
from napari_roxas_ai._workspace.paths import SamplePaths

if TYPE_CHECKING:
    DataType = Any | Sequence[Any]
    FullLayerData = tuple[DataType, dict, str]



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
    paths: SamplePaths,
    kind: Kind | None,
    data: Any,
    features: pd.DataFrame,
) -> list[Path]:
    """Write the file of a cells or rings layer (nothing for others): its
    measurement table is written by measuring only."""
    if kind is Kind.CELLS:
        written = CELLS.write(paths, data)
    elif kind is Kind.RINGS:
        written = RINGS.write(paths, Rings.of(features, np.shape(data)))
    else:
        written = None
    return [] if written is None else [written]


def write_single_layer(path: str, data: Any, meta: dict) -> list[str]:
    """napari's writer of one layer: ``meta`` holds its attributes."""
    metadata = meta.get("metadata") or {}
    paths = layer_paths(path, metadata)
    features = meta.get("features")
    if features is None:
        features = pd.DataFrame()
    written = write_layer(paths, kind_in(metadata), data, features)
    return [str(file) for file in written]


def write_multiple_layers(path: str, data: list[FullLayerData]) -> list[str]:
    """napari's writer of several layers: (data, meta, layer type) each."""
    written = []
    for layer_data, layer_meta, _ in data:
        written += write_single_layer(path, layer_data, layer_meta)
    return list(dict.fromkeys(written))
