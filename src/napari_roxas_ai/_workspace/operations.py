"""Reading a sample's layers from its files."""

from napari_roxas_ai._jobs import Partial, Progress
from napari_roxas_ai._reader import (
    read_cells_file,
    read_rings_file,
    read_scan_file,
)

from .paths import SamplePaths

# The layer metadata entry the readers' layers get the sample's stem in
TBR_LAYER_STEM = "sample_stem_path"


def read_layers(paths: SamplePaths):
    """Read the scan, cells and rings of a sample (those it has); yields each
    layer's data tuple as a ``Partial``."""
    readers = (
        (paths.scan, read_scan_file),
        (paths.cells, read_cells_file),
        (paths.rings, read_rings_file),
    )
    for step, (file, reader) in enumerate(readers):
        if file is None or not file.exists():
            continue
        yield Progress(step, len(readers), f"Loading {file.name}")
        layer_data = reader(str(file))
        if layer_data is None:  # A scan extension the reader refuses
            continue
        yield _of_sample(layer_data, paths)
    yield Progress(len(readers), len(readers))


def _of_sample(layer_data: tuple, paths: SamplePaths) -> Partial:
    layer_data[1]["metadata"][TBR_LAYER_STEM] = paths.stem
    return Partial(layer_data)
