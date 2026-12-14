from dataclasses import dataclass
from typing import Any

import pandas as pd

from napari_roxas_ai._jobs import Progress
from napari_roxas_ai._workspace.keys import kind_in
from napari_roxas_ai._workspace.paths import SamplePaths
from napari_roxas_ai._writer.napari_writer import layer_paths, write_layer
from napari_roxas_ai._writer.TBR_layer_metadata import TBR_write_layer_metadata


@dataclass(frozen=True)
class LayerSnapshot:
    """What saving needs from a layer, taken on the GUI thread."""

    name: str
    data: Any
    kwargs: dict

    @classmethod
    def of(cls, layer) -> "LayerSnapshot":
        data, kwargs, _ = layer.as_layer_data_tuple()
        return cls(name=layer.name, data=data, kwargs=kwargs)


def snapshot_paths(snapshot: LayerSnapshot) -> SamplePaths:
    """The sample files of a saved layer."""
    metadata = snapshot.kwargs.get("metadata") or {}
    return layer_paths(metadata.get("sample_name") or snapshot.name, metadata)


def save_layers(snapshots: list[LayerSnapshot]):
    """
    Write the layers' files and metadata next to their sample.
    """
    total = len(snapshots)
    for i, snapshot in enumerate(snapshots):
        yield Progress(i, total, snapshot.name)
        metadata = snapshot.kwargs.get("metadata") or {}
        features = snapshot.kwargs.get("features")
        if features is None:
            features = pd.DataFrame()
        paths = snapshot_paths(snapshot)
        kind = kind_in(metadata)
        paths.base.parent.mkdir(parents=True, exist_ok=True)
        TBR_write_layer_metadata(paths, kind, metadata)
        written = write_layer(paths, kind, snapshot.data, features)
        if paths.cells in written and features.empty:
            # Cells saved without measurements: the CWT file is stale
            paths.cwt.unlink(missing_ok=True)
    yield Progress(total, total)
    return total
