"""Reading a sample's layers from its files."""

from napari_roxas_ai._jobs import Partial, Progress

from .files import LAYER_FILES
from .metadata import SampleMetadata
from .paths import SamplePaths

# The layer metadata entry the sample's layers get its stem in, for napari's
# File > Save (until the layers carry no sample values)
TBR_LAYER_STEM = "sample_stem_path"


def read_layers(paths: SamplePaths, metadata: SampleMetadata):
    """Read the layers of a sample (of the files it has); yields each layer
    file with its layer data (``LayerFile``, ``LayerData``), as a
    ``Partial``."""
    total = len(LAYER_FILES)
    for step, file in enumerate(LAYER_FILES):
        path = file.path(paths)
        if path is None or not path.exists():
            continue
        yield Progress(step, total, f"Loading {path.name}")
        content = file.read(paths)
        if content is not None:
            yield Partial((file, file.layer_from(content, metadata)))
    yield Progress(total, total)
