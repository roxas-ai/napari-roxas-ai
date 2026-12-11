"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). ``open`` opens it and reads its
layers into the viewer; it is closed once none of its layers is left.

State is kept per viewer: the plugin uses one, but napari allows several
and every test creates its own.
"""

from weakref import WeakKeyDictionary

import napari.layers

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag

from .operations import TBR_LAYER_STEM, read_layers
from .paths import SamplePaths
from .sample import Sample

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()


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
        self._loading: JobHandle | None = None
        viewer.layers.events.removed.connect(self._on_removed)

    # Singleton!
    @classmethod
    def of(cls, viewer) -> "Workspace":
        workspace = _WORKSPACES.get(viewer)
        if workspace is None:
            workspace = _WORKSPACES[viewer] = cls(viewer)
        return workspace

    def open(self, paths: SamplePaths) -> JobHandle:
        """Open the sample of ``paths`` and read its layers into the viewer
        (in the background). RuntimeError while a sample is open."""
        if self.sample is not None:
            raise RuntimeError(
                f"The sample {self.sample.paths.stem!r} is still open"
            )
        self.sample = Sample(paths)
        self._loading = get_runner().submit(
            Job("Loading", read_layers, args=(paths,), tags={JobTag.LOADING}),
            on_partial=self._add_read_layer,
            on_finished=self._on_loaded,
        )
        return self._loading

    def _add_read_layer(self, layer_data: tuple) -> None:
        data, add_kwargs, layer_type = layer_data
        layer = napari.layers.Layer.create(data, add_kwargs, layer_type)
        path = add_kwargs["metadata"].get("path")
        if path:
            layer.metadata["file_path"] = path
        self._viewer.add_layer(layer)

    def _on_loaded(self, _handle: JobHandle) -> None:
        self._close_without_layers()

    def _on_removed(self, _event=None) -> None:
        # While loading, the layers are still to come
        if self._loading is None or not self._loading.is_running:
            self._close_without_layers()

    def _close_without_layers(self) -> None:
        if self.sample is not None and not any(
            TBR_stem_of(layer) == self.sample.paths.stem
            for layer in self._viewer.layers
        ):
            self.sample = None
