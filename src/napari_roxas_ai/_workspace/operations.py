"""Reading a sample from its files (in the background)."""

from .files import LAYER_FILES, LayerData, LayerFile
from .paths import SamplePaths
from .sample import Sample


def read_sample(
    paths: SamplePaths,
) -> tuple[Sample, list[tuple[LayerFile, LayerData]]]:
    """The sample of ``paths`` and a layer of each of its scan, cells and
    rings it has."""
    sample = yield from Sample.read(paths)
    layers = [
        (file, file.layer_from(sample.content(file), sample.metadata))
        for file in LAYER_FILES
        if sample.content(file) is not None
    ]
    return sample, layers
