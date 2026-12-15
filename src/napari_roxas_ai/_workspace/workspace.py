"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). ``open`` reads it and shows its
scan, cells and rings as layers; it is closed once none of its data layers
(``DATA``) is left, and its generated layers are removed with it.

The layers are views of the sample (see ``Sample``): a scan, cells or rings
layer added otherwise (e.g. by a segmentation) and every change of a cells or
rings layer set the sample's content. Removing a layer leaves the sample as
it is: only closing it loses unsaved changes. ``editing`` is the editors'
working layer while it has edits not applied yet.

A layer's metadata holds its kind only (``LayerKey``): the sample's values
are the sample's (``Sample.metadata``), never copied into its layers.

The plugin's layers are added through ``add`` / ``add_labels`` / ...,
which give them their ``Kind``; ``find`` finds them by it. Layers of a
``VIEW_ONLY`` kind can be selected (opacity, visibility, ...) but not edited:
they stay non-editable and in pan & zoom. Every plugin layer is added here,
so the workspace exists before any of them, and it installs the guard against
removing layers with unsaved changes.

State is kept per viewer: the plugin uses one, but napari allows several
and every test creates its own.
"""

from weakref import WeakKeyDictionary

import napari.layers
from psygnal import Signal

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag

from .files import LAYER_FILES, DataFile, LayerFile, layer_file
from .keys import (
    DATA,
    GENERATED,
    VIEW_ONLY,
    Key,
    Kind,
    LayerKey,
    kind_in,
)
from .operations import read_sample
from .paths import SamplePaths
from .sample import Sample, SampleSnapshot

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()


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
    # The open sample, its layers, or what of it is unsaved changed
    state_changed = Signal()

    def __init__(self, viewer):
        self._viewer = viewer
        self._sample: Sample | None = None
        self._loading: JobHandle | None = None
        # The editors' working layer, while it has edits not applied
        self._editing = None
        viewer.layers.events.inserted.connect(self._on_inserted)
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
            self._sample.state_changed.disconnect(self._on_state_changed)
        self._sample = sample
        if sample is not None:
            sample.state_changed.connect(self._on_state_changed)
            # Layers shown before: what the sample holds
            for file in LAYER_FILES:
                layer = self.find(file.kind)
                if layer is not None:
                    sample.set_content(file, file.content_of(layer))
        self.state_changed.emit()

    @property
    def editing(self):
        """The editors' working layer while it has edits not applied."""
        return self._editing

    @editing.setter
    def editing(self, layer) -> None:
        if layer is not self._editing:
            self._editing = layer
            self.state_changed.emit()

    @property
    def is_unsaved(self) -> bool:
        """Whether closing the sample would lose changes."""
        return self.editing is not None or (
            self._sample is not None and self._sample.is_unsaved
        )

    def snapshot(self) -> SampleSnapshot:
        """What saving the open sample needs (see ``Sample.snapshot``)."""
        return self._sample.snapshot()

    # -- the plugin's layers --

    def add(self, kind: Kind, layer, *, index: int | None = None):
        """Add ``layer`` as a layer of ``kind`` (at ``index`` of the layer
        list, else on top); returns it. A scan, cells or rings layer is the
        open sample's content."""
        return self._add(kind, layer, index=index, shown=False)

    def _add(self, kind: Kind, layer, *, index=None, shown: bool):
        """``shown``: the layer shows what the sample holds."""
        layer.metadata[LayerKey.KIND.value] = kind.value
        if kind in VIEW_ONLY:
            _keep_view_only(layer)
        if index is None:
            self._viewer.add_layer(layer)
        else:
            self._viewer.layers.insert(index, layer)
        file = layer_file(kind)
        if file is not None and self._sample is not None and not shown:
            self._sample.set_content(file, file.content_of(layer))
        if isinstance(file, DataFile):
            self._join(layer, file)
        return layer

    def _join(self, layer, file: LayerFile) -> None:
        """Pass the changes of ``layer`` (showing ``file``) on to the open
        sample."""

        def on_change(_event=None):
            if self._sample is not None and layer in self._viewer.layers:
                self._sample.set_content(file, file.content_of(layer))

        layer.events.data.connect(on_change)
        layer.events.features.connect(on_change)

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
        """Open the sample of ``paths``: read it and show its layers (in the
        background). RuntimeError while a sample is open or opening."""
        if self.sample is not None:
            raise RuntimeError(
                f"The sample {self.sample.paths.stem!r} is still open"
            )
        if self._loading is not None and self._loading.is_running:
            raise RuntimeError("A sample is being opened")
        self._loading = get_runner().submit(
            Job("Loading", read_sample, args=(paths,), tags={JobTag.LOADING}),
            on_result=self._show,
        )
        return self._loading

    def _show(self, read: tuple) -> None:
        """Open the sample read and show its layers (``LayerData`` by
        file): named after its files, at its scale. Without any, it is
        not opened."""
        sample, layers = read
        if not layers:
            return
        self.sample = sample
        resolution = sample.metadata.get(Key.SPATIAL_RESOLUTION)
        for file, (data, attributes, layer_type) in layers:
            attributes = {
                **attributes,
                "name": f"{sample.paths.name}.{file.name}",
            }
            if resolution:
                attributes["scale"] = [1 / resolution, 1 / resolution]
            layer = napari.layers.Layer.create(data, attributes, layer_type)
            self._add(file.kind, layer, shown=True)

    def _on_state_changed(self, _event=None) -> None:
        self.state_changed.emit()

    def _on_inserted(self, _event=None) -> None:
        self.state_changed.emit()

    def _on_removed(self, _event=None) -> None:
        if self.editing is not None and self.editing not in self._viewer.layers:
            self.editing = None
        self.state_changed.emit()
        self._close_without_layers()

    def _close_without_layers(self) -> None:
        if self.sample is None or any(
            kind_of(layer) in DATA for layer in self._viewer.layers
        ):
            return
        self.sample = None
        self.editing = None
        for layer in list(self._viewer.layers):
            if kind_of(layer) in GENERATED:
                self._viewer.layers.remove(layer)
