"""Reading a sample's layers from its files."""

from napari_roxas_ai._jobs import Partial, Progress

from .keys import Kind, LayerKey
from .paths import SamplePaths

# The layer metadata entry the readers' layers get the sample's stem in,
# for the layer save path (until the sample is saved as a whole)
TBR_LAYER_STEM = "sample_stem_path"


def read_layers(paths: SamplePaths):
    """Read the scan, cells and rings of a sample (those it has); yields each
    layer's data tuple, its kind in its metadata, as a ``Partial``."""
    # Imported here: the readers read through ``files`` (until the files
    # make their layers themselves)
    from napari_roxas_ai._reader import (
        read_cells_file,
        read_rings_file,
        read_scan_file,
    )

    readers = (
        (paths.scan, read_scan_file, Kind.SCAN),
        (paths.cells, read_cells_file, Kind.CELLS),
        (paths.rings, read_rings_file, Kind.RINGS),
    )
    for step, (file, reader, kind) in enumerate(readers):
        if file is None or not file.exists():
            continue
        yield Progress(step, len(readers), f"Loading {file.name}")
        layer_data = reader(str(file))
        if layer_data is None:  # A scan extension the reader refuses
            continue
        yield _of_sample(layer_data, kind, paths)
    yield Progress(len(readers), len(readers))


def _of_sample(layer_data: tuple, kind: Kind, paths: SamplePaths) -> Partial:
    metadata = layer_data[1]["metadata"]
    metadata[LayerKey.KIND.value] = kind.value
    metadata[TBR_LAYER_STEM] = paths.stem
    return Partial(layer_data)
