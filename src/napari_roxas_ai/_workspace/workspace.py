"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). It is opened by loading
(``open``), or found from a layer of it (``TBR_sample_of``), and closed once
none of its layers is left in the viewer.

State is kept per viewer: the plugin uses one, but napari allows several
and every test creates its own.
"""

from weakref import WeakKeyDictionary

from .paths import SamplePaths
from .sample import Sample

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()

# The layer metadata entry the readers put the sample's stem in
TBR_LAYER_STEM = "sample_stem_path"


def TBR_stem_of(layer) -> str | None:
    """The sample stem in a layer's metadata, if any."""
    stem = layer.metadata.get(TBR_LAYER_STEM)
    if not isinstance(stem, str) or not stem.strip():
        return None
    return SamplePaths(stem).stem


class Workspace:
    def __init__(self, viewer):
        self._viewer = viewer
        self.sample: Sample | None = None
        viewer.layers.events.removed.connect(self._on_removed)

    # Singleton!
    @classmethod
    def of(cls, viewer) -> "Workspace":
        workspace = _WORKSPACES.get(viewer)
        if workspace is None:
            workspace = _WORKSPACES[viewer] = cls(viewer)
        return workspace

    def open(self, paths: SamplePaths) -> Sample:
        """The sample of ``paths``, opened unless it already is.

        Raises RuntimeError while another sample is open: close it first
        (remove its layers).
        """
        if self.sample is not None:
            if self.sample.paths.stem == paths.stem:
                return self.sample
            raise RuntimeError(
                f"The sample {self.sample.paths.stem!r} is still open"
            )
        self.sample = Sample(paths)
        return self.sample

    def TBR_sample_of(self, layer) -> Sample | None:
        """The sample ``layer`` belongs to: the open one, or the one it is
        opened from when none is open (None: it belongs to no sample, or to
        another one than the open sample)."""
        stem = TBR_stem_of(layer)
        if stem is None:
            return None
        if self.sample is None:
            return self.open(SamplePaths(stem))
        return self.sample if self.sample.paths.stem == stem else None

    def _on_removed(self, _event=None) -> None:
        if self.sample is None:
            return
        if not any(
            TBR_stem_of(layer) == self.sample.paths.stem
            for layer in self._viewer.layers
        ):
            self.sample = None
