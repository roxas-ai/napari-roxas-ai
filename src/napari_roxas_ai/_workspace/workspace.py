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
from .operations import TBR_LAYER_STEM, read_layers
from .paths import SamplePaths
from .sample import Sample, SampleSnapshot

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()

# The mirror runs before the other listeners of ``Sample.changed``
_TBR_MIRROR_PRIORITY = 100

def _fingerprint(file: LayerFile, layer) -> str | None:
    """The fingerprint of what ``layer`` shows of ``file``."""
    return file.fingerprint(file.content_of(layer))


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
            for file in LAYER_FILES:
                layer = self.find(file.kind)
                if layer is not None:
                    sample.set_fingerprint(
                        file.data,
                        _fingerprint(file, layer),
                        saved=not isinstance(file, DataFile),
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
        file = layer_file(kind)
        if file is not None and self._sample is not None:
            # An input file is never written: what is read is what there is
            saved = not unsaved or not isinstance(file, DataFile)
            self._sample.set_fingerprint(
                file.data, _fingerprint(file, layer), saved=saved
            )
        if isinstance(file, DataFile):
            self._join(layer, file)
            if unsaved and self._sample is not None:
                self._sample.layer_changed(file.TBR_part)
        return layer

    def _join(self, layer, file: LayerFile) -> None:
        """Report the changes of ``layer`` (showing ``file``) to the open
        sample."""

        def on_change(_event=None):
            if self._sample is not None and layer in self._viewer.layers:
                self._sample.set_fingerprint(
                    file.data, _fingerprint(file, layer)
                )
                self._sample.layer_changed(file.TBR_part)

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
            Job(
                "Loading",
                read_layers,
                args=(paths, self.sample.metadata),
                tags={JobTag.LOADING},
            ),
            on_partial=self._add_read_layer,
            on_finished=self._on_loaded,
        )
        return self._loading

    def _add_read_layer(self, read: tuple) -> None:
        """Add a layer read from the sample's ``file``: named after it, at
        the sample's scale."""
        file, (data, attributes, layer_type) = read
        sample = self._sample
        if sample is None:  # Closed while loading
            return
        attributes = {
            **attributes,
            "name": f"{sample.paths.name}.{file.name}",
            "metadata": self.TBR_layer_metadata(file),
        }
        resolution = sample.metadata.get(Key.SPATIAL_RESOLUTION)
        if resolution:
            attributes["scale"] = [1 / resolution, 1 / resolution]
        layer = napari.layers.Layer.create(data, attributes, layer_type)
        self._add(file.kind, layer, unsaved=False)

    def TBR_layer_metadata(self, file: LayerFile) -> dict:
        """The sample values a read layer carries (until nothing reads them
        from layers), with its file and stem."""
        paths = self._sample.paths
        return {
            **{key.value: value for key, value in self._sample.metadata.items()},
            "path": str(file.path(paths)),
            TBR_LAYER_STEM: paths.stem,
        }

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
            for file in LAYER_FILES:
                if self.find(file.kind) is None:
                    self._sample.set_fingerprint(file.data, None)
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
