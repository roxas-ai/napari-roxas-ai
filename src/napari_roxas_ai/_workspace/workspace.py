"""
``Workspace.of(viewer)``: what the plugin works on in a viewer.

There is one sample at a time (``sample``). ``open`` reads it and ``show``s
it: its scan, cells, rings and CWT circles as layers (``LAYER_FILES``).
``close`` lets go of what it holds, so its layers go as any layer whose
content goes; removing its last data layer (``DATA``) closes it.

The sample is the source of truth; its layers are views of it, drawn by the
workspace only: a change of their content (``set_content``) redraws the
layer (adding it when it isn't shown, removing it when there is none), a
change of the outmost year redraws the rings. Nothing reads
the layers back: plugin code changes the sample, never these layers.
Removing a layer leaves the sample as it is: only closing it loses unsaved
changes. ``editing`` is the editors' working layer while it has edits not
applied yet.

A layer's metadata holds its kind only (``LayerKey``): the sample's values
are the sample's (``Sample.metadata``), never copied into its layers.

The plugin's other layers (the editors', the generated ones, overlays) are
added through ``add`` / ``add_labels`` / ..., which give them their ``Kind``;
``find`` finds them by it. Layers of a
``VIEW_ONLY`` kind can be selected (opacity, visibility, ...) but not edited:
they stay non-editable and in pan & zoom. Every plugin layer is added here,
so the workspace exists before any of them, and it installs the guard against
removing layers with unsaved changes and the CWT circles' tooltips.

State is kept per viewer: the plugin uses one, but napari allows several
and every test creates its own.
"""

from contextlib import contextmanager
from weakref import WeakKeyDictionary

import napari.layers
from psygnal import Signal

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag

from .files import (
    LAYER_FILES,
    METADATA,
    HeldFile,
    LayerFile,
    layer_file,
)
from .keys import (
    DATA,
    VIEW_ONLY,
    Key,
    Kind,
    LayerKey,
    kind_in,
)
from .paths import SamplePaths
from .sample import Sample, SampleSnapshot

_WORKSPACES: WeakKeyDictionary = WeakKeyDictionary()

# The attributes of a layer set again when its content is redrawn (after its
# data: they hold a value per label or shape)
_REDRAWN = ("features", "colormap", "edge_color", "edge_width", "face_color")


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


def _changed_outside(layer) -> None:
    """A scan, cells or rings layer changed by something else than the
    workspace: a bug (the sample is the source of truth), caught by the
    tests."""


class Workspace:
    # The open sample, its layers, or what of it is unsaved changed
    state_changed = Signal()

    def __init__(self, viewer):
        self._viewer = viewer
        self._sample: Sample | None = None
        self._loading: JobHandle | None = None
        # The editors' working layer, while it has edits not applied
        self._editing = None
        # Drawing the sample on its layers
        self._drawing = False
        # Closing the sample: its last layer going closes nothing more
        self._closing = False
        # Layers being removed: the sample closes once they all went
        self._removing = False
        viewer.layers.events.inserted.connect(self._on_inserted)
        viewer.layers.events.removed.connect(self._on_removed)
        # Imported here: saving uses the workspace's keys
        from napari_roxas_ai._saving import install_unsaved_changes_guard

        install_unsaved_changes_guard(viewer)
        from .cwt_tooltips import install_cwt_tooltips

        install_cwt_tooltips(viewer)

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
        list, else on top); returns it. The scan, cells and rings layers are
        drawn from the sample (``Sample.set_content``), not added."""
        if layer_file(kind) is not None:
            raise ValueError(
                f"A {kind.value} layer shows the sample: set its content"
            )
        return self._add(kind, layer, index=index)

    def _add(self, kind: Kind, layer, *, index=None):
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

    def show(self, sample: Sample) -> None:
        """Open ``sample`` (read already): follow its changes, and draw the
        layers of what it holds already (its changes only report what comes
        after). RuntimeError while a sample is open."""
        if self._sample is not None:
            raise RuntimeError(
                f"The sample {self._sample.paths.stem!r} is still open"
            )
        self._sample = sample
        sample.state_changed.connect(self._on_state_changed)
        sample.changed.connect(self._on_sample_changed)
        for file in LAYER_FILES:
            self._draw(file)
        self.state_changed.emit()

    def close(self) -> None:
        """Close the open sample, asking nothing. It lets go of what it
        holds, so its layers go as any layer whose content goes (and an
        editor ends its session)."""
        sample = self._sample
        if sample is None or self._closing:
            return
        self._closing = True  # its last layer going closes nothing more
        try:
            sample.close()
        finally:
            self._closing = False
        sample.state_changed.disconnect(self._on_state_changed)
        sample.changed.disconnect(self._on_sample_changed)
        self._sample = None
        self.editing = None
        self.state_changed.emit()

    def open(self, paths: SamplePaths) -> JobHandle:
        """Open the sample of ``paths``: read it (in the background), then
        ``show`` it. RuntimeError while a sample is open or opening."""
        if self.sample is not None:
            raise RuntimeError(
                f"The sample {self.sample.paths.stem!r} is still open"
            )
        if self._loading is not None and self._loading.is_running:
            raise RuntimeError("A sample is being opened")
        self._loading = get_runner().submit(
            Job("Loading", Sample.read, args=(paths,), tags={JobTag.LOADING}),
            on_result=self._opened,
        )
        return self._loading

    def _opened(self, sample: Sample) -> None:
        """Show the sample read; without a scan, cells or rings there is
        nothing to show: it is not opened."""
        if any(
            sample.content(file) is not None
            for file in LAYER_FILES
            if file.kind in DATA
        ):
            self.show(sample)

    # -- the sample's views --

    def _on_sample_changed(self, file: HeldFile, keys: frozenset) -> None:
        if isinstance(file, LayerFile):
            self._draw(file)
        elif file is METADATA:
            if Key.RINGS_OUTMOST_COMPLETE_YEAR in keys:
                rings = layer_file(Kind.RINGS)
                if self.find(rings.kind) is not None:
                    self._draw(rings)
            if Key.SPATIAL_RESOLUTION in keys:
                for file in LAYER_FILES:
                    layer = self.find(file.kind)
                    if layer is not None:
                        layer.scale = self.scale()

    def _draw(self, file: LayerFile) -> None:
        """Show what the sample holds of ``file``: redraw its layer, add it
        when it isn't shown, remove it when there is none."""
        content = self._sample.content(file)
        layer = self.find(file.kind)
        layer_data = (
            None
            if content is None
            else file.layer_from(content, self._sample.metadata)
        )
        if layer_data is None:
            if layer is not None:
                self._viewer.layers.remove(layer)
            return
        if layer is None:
            self._add_view(file, layer_data)
            return
        data, attributes, _ = layer_data
        # Not batched: the end of a batch makes napari run the queued GL
        # commands outside a paint (context.finish), which crashes some
        # Windows drivers. Unbatched, they run at the next paint, in order.
        with self._drawn():
            layer.data = data
            # What the content says of the layer (its look and name stay
            # as the user set them)
            for name in _REDRAWN:
                if name in attributes:
                    setattr(layer, name, attributes[name])

    def _add_view(self, file: LayerFile, layer_data) -> None:
        """Add the layer of ``file``: named after the sample and the layer's
        kind, at its scale."""
        data, attributes, layer_type = layer_data
        attributes = {
            **attributes,
            "name": f"{self._sample.paths.name}.{file.kind.value}",
        }
        scale = self.scale()
        if scale is not None:
            attributes["scale"] = scale
        layer = napari.layers.Layer.create(data, attributes, layer_type)
        self._add(file.kind, layer, index=self._view_index(file))

        def check(_event=None):
            if not self._drawing:
                _changed_outside(layer)

        layer.events.data.connect(check)
        if hasattr(layer.events, "features"):  # not an image's
            layer.events.features.connect(check)

    def _view_index(self, file: LayerFile) -> int | None:
        """Where the layer of ``file`` goes: the data layers stack in the
        order of ``LAYER_FILES`` (scan, cells, rings, from the bottom), so
        it goes right above the shown files before it, else right below
        those after it (None: on top)."""
        layers = self._viewer.layers
        position = LAYER_FILES.index(file)
        before = {f.kind for f in LAYER_FILES[:position]}
        after = {f.kind for f in LAYER_FILES[position + 1:]}
        for index in reversed(range(len(layers))):
            if kind_of(layers[index]) in before:
                return index + 1
        for index, layer in enumerate(layers):
            if kind_of(layer) in after:
                return index
        return None

    def scale(self) -> list[float] | None:
        """The layers' scale from the sample's spatial resolution, if set."""
        if self._sample is None:
            return None
        resolution = self._sample.metadata.get(Key.SPATIAL_RESOLUTION)
        return [1 / resolution, 1 / resolution] if resolution else None

    @contextmanager
    def removing_layers(self):
        """Hold the closing of the sample while layers are removed (e.g.
        napari's removal of the selected layers): closing removes its other
        layers, which napari would fail on. It closes afterwards if no data
        layer is left."""
        if self._removing:
            yield
            return
        self._removing = True
        try:
            yield
        finally:
            self._removing = False
        self._close_without_layers()

    @contextmanager
    def _drawn(self):
        self._drawing = True
        try:
            yield
        finally:
            self._drawing = False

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
        if self._removing or self.sample is None or any(
            kind_of(layer) in DATA for layer in self._viewer.layers
        ):
            return
        self.close()
