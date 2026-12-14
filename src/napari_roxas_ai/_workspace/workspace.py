"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). ``open`` opens it and reads its
layers into the viewer; it is closed once none of its data layers (``DATA``)
is left, and its generated layers are removed with it.

The plugin's layers are added through ``add`` / ``add_labels`` / ...,
which give them their ``Kind``; ``find`` finds them by it. Layers of a
``VIEW_ONLY`` kind can be selected (opacity, visibility, ...) but not edited:
they stay non-editable and in pan & zoom. Every plugin layer is added here,
so the workspace exists before any of them, and it installs the guard against
removing layers with unsaved changes.

Until no code reads sample values from a layer's metadata, the values set on
the sample are copied into its layers' metadata (``TBR_mirror``), before
anything else hears of the change.

State is kept per viewer: the plugin uses one, but napari allows several
and every test creates its own.
"""

from weakref import WeakKeyDictionary

import napari.layers

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag

from .keys import DATA, GENERATED, VIEW_ONLY, Key, Kind, LayerKey, kind_in
from .operations import read_layers
from .paths import SamplePaths
from .sample import Sample

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()

# The mirror runs before the other listeners of ``Sample.changed``
_TBR_MIRROR_PRIORITY = 100


def kind_of(layer) -> Kind | None:
    """The kind of a plugin layer; None for other layers."""
    return kind_in(layer.metadata)


def _keep_view_only(layer) -> None:
    """Keep ``layer`` non-editable and in pan & zoom, whatever napari or the
    user sets (napari makes layers editable again, e.g. back in 2D)."""

    def enforce(_event=None):
        if layer.editable:
            layer.editable = False
        if layer.mode != "pan_zoom":
            layer.mode = "pan_zoom"

    layer.events.editable.connect(enforce)
    layer.events.mode.connect(enforce)
    enforce()


class Workspace:
    def __init__(self, viewer):
        self._viewer = viewer
        self._sample: Sample | None = None
        self._loading: JobHandle | None = None
        viewer.layers.events.removed.connect(self._on_removed)
        # Imported here: saving uses the workspace's keys
        from napari_roxas_ai._saving import install_unsaved_changes_guard

        install_unsaved_changes_guard(viewer)

    # Singleton!
    @classmethod
    def of(cls, viewer) -> "Workspace":
        workspace = _WORKSPACES.get(viewer)
        if workspace is None:
            workspace = _WORKSPACES[viewer] = cls(viewer)
        return workspace

    @property
    def sample(self) -> Sample | None:
        return self._sample

    @sample.setter
    def sample(self, sample: Sample | None) -> None:
        if self._sample is not None:
            self._sample.changed.disconnect(self.TBR_mirror)
        self._sample = sample
        if sample is not None:
            sample.changed.connect(
                self.TBR_mirror, priority=_TBR_MIRROR_PRIORITY
            )

    def TBR_mirror(self, keys: frozenset[Key]) -> None:
        """Copy the sample's values of ``keys`` into its data layers'
        metadata."""
        sample = self._sample
        values = {key.value: sample.metadata.get(key) for key in keys}
        for layer in self._viewer.layers:
            if kind_of(layer) in DATA:
                layer.metadata.update(values)

    # -- the plugin's layers --

    def add(self, kind: Kind, layer, *, index: int | None = None):
        """Add ``layer`` as a layer of ``kind`` (at ``index`` of the layer
        list, else on top); returns it."""
        layer.metadata[LayerKey.KIND.value] = kind.value
        if kind in VIEW_ONLY:
            _keep_view_only(layer)
        if index is None:
            self._viewer.add_layer(layer)
        else:
            self._viewer.layers.insert(index, layer)
        return layer

    def add_image(self, kind: Kind, data, **kwargs):
        return self.add(kind, napari.layers.Image(data, **kwargs))

    def add_labels(self, kind: Kind, data, **kwargs):
        return self.add(kind, napari.layers.Labels(data, **kwargs))

    def add_points(self, kind: Kind, data=None, **kwargs):
        return self.add(kind, napari.layers.Points(data, **kwargs))

    def add_shapes(self, kind: Kind, data=None, **kwargs):
        return self.add(kind, napari.layers.Shapes(data, **kwargs))

    def find(self, kind: Kind):
        """The (topmost) layer of ``kind``, if there is one."""
        for layer in reversed(self._viewer.layers):
            if kind_of(layer) is kind:
                return layer
        return None

    def find_all(self, kind: Kind) -> list:
        return [
            layer for layer in self._viewer.layers if kind_of(layer) is kind
        ]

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
        kind = Kind(add_kwargs["metadata"][LayerKey.KIND.value])
        layer = napari.layers.Layer.create(data, add_kwargs, layer_type)
        path = add_kwargs["metadata"].get("path")
        if path:
            layer.metadata["file_path"] = path
        self.add(kind, layer)

    def _on_loaded(self, _handle: JobHandle) -> None:
        self._close_without_layers()

    def _on_removed(self, _event=None) -> None:
        # While loading, the layers are still to come
        if self._loading is None or not self._loading.is_running:
            self._close_without_layers()

    def _close_without_layers(self) -> None:
        if self.sample is None or any(
            kind_of(layer) in DATA for layer in self._viewer.layers
        ):
            return
        self.sample = None
        for layer in list(self._viewer.layers):
            if kind_of(layer) in GENERATED:
                self._viewer.layers.remove(layer)
