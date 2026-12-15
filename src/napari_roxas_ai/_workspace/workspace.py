"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). ``open`` opens it and reads its
layers into the viewer; it is closed once none of its data layers (``DATA``)
is left, and its generated layers are removed with it.

The cells and rings layers report their changes to the sample, and the
scan, cells and rings layers their fingerprints (see ``Sample``): layers
read by ``open`` are what their files hold (saved), layers added otherwise
(e.g. a segmentation) are not. ``editing`` is
the editors' working layer while it has edits not applied yet.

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
from psygnal import Signal

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag

from .files import HELD_FILES, Rings
from .keys import (
    DATA,
    GENERATED,
    Data,
    VIEW_ONLY,
    Key,
    Kind,
    LayerKey,
    Part,
    kind_in,
)
from .operations import read_layers
from .paths import SamplePaths
from .sample import Sample, SampleSnapshot

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()

# The mirror runs before the other listeners of ``Sample.changed``
_TBR_MIRROR_PRIORITY = 100

# The layers whose changes are the sample's
_PARTS = {Kind.CELLS: Part.CELLS, Kind.RINGS: Part.RINGS}
# The layers whose data is the sample's (see ``Sample.set_fingerprint``)
_DATA = {Kind.SCAN: Data.SCAN, Kind.CELLS: Data.CELLS, Kind.RINGS: Data.RINGS}


def _fingerprint(layer, data: Data) -> str | None:
    """The fingerprint of a layer's content: the rings are their boundaries
    (in the features), the others their data."""
    if data is Data.RINGS:
        content = Rings.of(layer.features, layer.data.shape)
    else:
        content = layer.data
    return HELD_FILES[data].fingerprint(content)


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
            self._sample.changed.disconnect(self.TBR_mirror)
            self._sample.state_changed.disconnect(self._on_state_changed)
        self._sample = sample
        if sample is not None:
            sample.changed.connect(
                self.TBR_mirror, priority=_TBR_MIRROR_PRIORITY
            )
            sample.state_changed.connect(self._on_state_changed)
            for kind, data in _DATA.items():
                layer = self.find(kind)
                if layer is not None:
                    sample.set_fingerprint(
                        data,
                        _fingerprint(layer, data),
                        saved=data is Data.SCAN,
                    )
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
        cells, rings, scan = (
            self.find(kind) for kind in (Kind.CELLS, Kind.RINGS, Kind.SCAN)
        )
        return self._sample.snapshot(
            cells=None if cells is None else cells.data,
            rings=None if rings is None else rings.features,
            image_shape=None if rings is None else rings.data.shape,
            scan=None if scan is None else scan.data,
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
        list, else on top); returns it. A cells or rings layer is unsaved."""
        return self._add(kind, layer, index=index, unsaved=True)

    def _add(self, kind: Kind, layer, *, index=None, unsaved: bool):
        layer.metadata[LayerKey.KIND.value] = kind.value
        if kind in VIEW_ONLY:
            _keep_view_only(layer)
        if index is None:
            self._viewer.add_layer(layer)
        else:
            self._viewer.layers.insert(index, layer)
        if kind in _DATA and self._sample is not None:
            data = _DATA[kind]
            # The scan is never written: what is read is what there is
            saved = not unsaved or data is Data.SCAN
            self._sample.set_fingerprint(
                data, _fingerprint(layer, data), saved=saved
            )
        if kind in _PARTS:
            self._join(layer, kind)
            if unsaved and self._sample is not None:
                self._sample.layer_changed(_PARTS[kind])
        return layer

    def _join(self, layer, kind: Kind) -> None:
        """Report the changes of ``layer`` to the open sample."""
        part, data = _PARTS[kind], _DATA[kind]

        def on_change(_event=None):
            if self._sample is not None and layer in self._viewer.layers:
                self._sample.set_fingerprint(data, _fingerprint(layer, data))
                self._sample.layer_changed(part)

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
        self._add(kind, layer, unsaved=False)

    def _on_loaded(self, _handle: JobHandle) -> None:
        self._close_without_layers()

    def _on_state_changed(self, _event=None) -> None:
        self.state_changed.emit()

    def _on_inserted(self, _event=None) -> None:
        self.state_changed.emit()

    def _on_removed(self, _event=None) -> None:
        if self.editing is not None and self.editing not in self._viewer.layers:
            self.editing = None
        if self._sample is not None:
            for kind, data in _DATA.items():
                if self.find(kind) is None:
                    self._sample.set_fingerprint(data, None)
        self.state_changed.emit()
        # While loading, the layers are still to come
        if self._loading is None or not self._loading.is_running:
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
