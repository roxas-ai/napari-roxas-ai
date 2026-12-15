"""
torch and torch.package.PackageImporter are imported lazily
"""

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._utils._rings_geometry import rings_features
from napari_roxas_ai._jobs import Message, Progress, run_to_end
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._workspace import (
    CELLS,
    RINGS,
    SCAN,
    Key,
    Rings,
    Sample,
    SamplePaths,
    built_from,
)

from .._utils._segmentation_postprocess import (
    remove_border_touching_components,
    remove_components_intersecting,
)
from .._utils._torch_device import select_torch_device

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


@dataclass(frozen=True)
class Segmentation:
    """What segmenting a scan found (what is None was not segmented)."""

    image_shape: tuple[int, int]
    # The cells, a 0/1 mask
    cells: np.ndarray | None = None
    # The ring boundaries found (``RBXY``, see ``boundaries_table``)
    rings: pd.DataFrame | None = None
    # The names of the models used
    cells_model: str | None = None
    decay_model: str | None = None
    rings_model: str | None = None


class Segmenter:
    """The models of a segmentation run (loaded once, for a batch)."""

    def __init__(
        self,
        cells_model_path: Optional[Path],
        rings_model_path: Optional[Path],
        try_gpu: bool,
        decay_model_path: Optional[Path] = None,
    ):
        _import_torch()
        self.cells_model = self.rings_model = self.decay_model = None
        self._names = {}
        if cells_model_path is not None:
            self.cells_model = load_cells_model(cells_model_path, try_gpu)
            self._names["cells_model"] = Path(cells_model_path).name
            if decay_model_path is not None:
                self.decay_model = load_decay_model(decay_model_path, try_gpu)
                self._names["decay_model"] = Path(decay_model_path).name
        if rings_model_path is not None:
            self.rings_model = load_rings_model(rings_model_path, try_gpu)
            self._names["rings_model"] = Path(rings_model_path).name

    def segment(self, image: np.ndarray):
        """Segment ``image``: yields its progress, returns a
        ``Segmentation``."""
        STEPS = 100  # of each part
        parts = int(self.cells_model is not None) + int(
            self.rings_model is not None
        )
        total, done = parts * STEPS, 0
        cells = rings = None
        message = ""

        if self.cells_model is not None:
            message = "Detecting cells…"
            yield Progress(done, total, message)
            detection = detect_cells(image, self.cells_model, self.decay_model)
            while True:
                try:
                    fraction, message = next(detection)
                except StopIteration as stop:
                    cells = stop.value
                    break
                yield Progress(done + int(STEPS * fraction), total, message)
            done += STEPS

        if self.rings_model is not None:
            # The rings model infers in one step (its code is part of the
            # model)
            message = "Detecting rings…"
            yield Progress(done, total, message)
            _, boundaries = self.rings_model.infer(image)
            rings = boundaries_table(boundaries, image.shape[1])
            done += STEPS

        # Lets a cancel during the detection take effect (the last step's
        # message stays: without one, the job's name and count are shown)
        yield Progress(total, total, message)
        return Segmentation(
            image_shape=tuple(image.shape[:2]),
            cells=cells,
            rings=rings,
            **self._names,
        )


def segment_sample(
    image: np.ndarray,
    cells_model_path: Optional[Path],
    rings_model_path: Optional[Path],
    try_gpu: bool,
    decay_model_path: Optional[Path] = None,
):
    """
    Segment the cells and/or the rings of one image (the open sample's
    scan); returns a ``Segmentation`` (``apply_segmentation`` gives it to
    the sample).

    With a decay model, the cells touching a decay area are left out.
    """
    yield Progress(0, 1, "Loading the models…")
    segmenter = Segmenter(
        cells_model_path, rings_model_path, try_gpu, decay_model_path
    )
    return (yield from segmenter.segment(image))


def apply_segmentation(
    sample: Sample, segmentation: Segmentation, default_rings_year: Any
) -> list[str]:
    """Give the sample what was segmented: its new cells and/or rings,
    recorded as made from its scan, and the run's values (the models, the
    dates, the outmost year: the sample's, else ``default_rings_year``).
    Returns what was done (for the log)."""
    values = {Key.SAMPLE_NAME: sample.name}
    records, tasks = {}, []
    # Segmented from the scan (see ``_workspace.files``)
    scan = sample.fingerprint(SCAN)
    made_from = {SCAN: scan} if scan is not None else None

    if segmentation.cells is not None:
        values[Key.CELLS_SEGMENTATION_MODEL] = segmentation.cells_model
        # None without the decay analysis
        values[Key.CELLS_DECAY_MODEL] = segmentation.decay_model
        values[Key.CELLS_SEGMENTATION_DATETIME] = datetime.now().isoformat()
        if made_from is not None:
            records.update(built_from(CELLS, made_from))
        tasks.append(f"Cells ({segmentation.cells_model})")

    last_year = None
    if segmentation.rings is not None:
        last_year = int(
            sample.metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
            or default_rings_year
        )
        values[Key.RINGS_OUTMOST_COMPLETE_YEAR] = last_year
        values[Key.RINGS_SEGMENTATION_MODEL] = segmentation.rings_model
        values[Key.RINGS_SEGMENTATION_DATETIME] = datetime.now().isoformat()
        if made_from is not None:
            records.update(built_from(RINGS, made_from))
        tasks.append(f"Rings ({segmentation.rings_model})")

    # The values first: the rings are drawn with their year
    sample.set(values)
    if segmentation.cells is not None:
        sample.set_content(CELLS, segmentation.cells)
    if segmentation.rings is not None:
        # Normalized, as the rings file keeps them
        features = rings_features(
            segmentation.rings, last_year, segmentation.image_shape
        )
        sample.set_content(
            RINGS, Rings.of(features, segmentation.image_shape)
        )
    sample.built(records)
    return tasks


def segment_samples(
    scan_file_paths: list[str],
    cells_model_path: Optional[Path],
    rings_model_path: Optional[Path],
    try_gpu: bool,
    default_rings_year: Any,
    decay_model_path: Optional[Path] = None,
):
    """
    Segment the samples of the scans one after the other: each is read as
    the viewer opens it (no layers), segmented, and saved as Save does.

    With a decay model, the cells touching a decay area are left out.

    A sample that fails is reported and skipped.
    """
    total = len(scan_file_paths)
    yield Progress(0, total, "Loading the models…")
    segmenter = Segmenter(
        cells_model_path, rings_model_path, try_gpu, decay_model_path
    )

    processed = 0
    for index, scan_file_path in enumerate(scan_file_paths, 1):
        name = Path(scan_file_path).name
        yield Progress(index - 1, total, f"Segmenting {name} ({index}/{total})")
        try:
            sample = run_to_end(
                Sample.read(SamplePaths.of_file(scan_file_path))
            )
            scan = sample.content(SCAN)
            if scan is None:
                raise ValueError("the scan can't be read")
            segmentation = run_to_end(segmenter.segment(scan))
            tasks = apply_segmentation(
                sample, segmentation, default_rings_year
            )
            run_to_end(save_sample(sample.snapshot()))
            print(
                f"[Batch Segmentation] [{index}/{total}] {name}: "
                f"{', '.join(tasks)}"
            )
            processed += 1
        except Exception as e:  # noqa: BLE001
            print(
                f"[Batch Segmentation] [{index}/{total}] Error processing "
                f"{name}: {e}"
            )

    if total > 0:
        summary = (
            f"[Batch Segmentation] Completed {processed} of {total} file(s) "
            "successfully."
        )
        print(summary)
        yield Message(summary)


def detect_cells(image: np.ndarray, cells_model, decay_model=None):
    """
    The cells of an image as a 0/1 mask, without the cells touching the
    border or, with a decay model, a decay area. The models are loaded.

    Yields (fraction done, message) for each inferred patch.
    """
    stages = 1 if decay_model is None else 2
    decay_mask = None
    if decay_model is not None:
        decay_mask = yield from _infer_steps(
            decay_model, image, "Detecting decay", 0, stages
        )
    cells_labels = yield from _infer_steps(
        cells_model, image, "Detecting cells", stages - 1, stages
    )

    # Normalize to 0/1 and remove border-touching components
    cells_binary = (cells_labels > 0).astype("uint8")
    cells_binary = remove_border_touching_components(cells_binary)
    if decay_mask is not None:
        cells_binary = remove_components_intersecting(
            cells_binary, decay_mask
        )
    return cells_binary


def _infer_steps(model, image, label: str, stage: int, stages: int):
    """Run model.infer_steps as one of `stages` equal stages."""
    steps = model.infer_steps(image)
    while True:
        try:
            done, patches = next(steps)
        except StopIteration as stop:
            return stop.value
        yield (stage + done / patches) / stages, f"{label} {done}/{patches}"


def _import_torch() -> None:
    import torch

    # Prevent OpenMP crash when running inside a QThread with PyQt6 on macOS
    torch.set_num_threads(1)


def load_cells_model(package_path: Path, try_gpu: bool):
    return _load_packaged_model(package_path, try_gpu, "Cells")


def load_decay_model(package_path: Path, try_gpu: bool):
    return _load_packaged_model(package_path, try_gpu, "Decay")


def _load_packaged_model(package_path: Path, try_gpu: bool, name: str):
    """
    The model of a torch.package bundle: its code (infer, infer_steps)
    is part of the bundle, pickled as <model package>/model.pkl.
    """
    from torch.package import PackageImporter

    importer = PackageImporter(package_path)
    packages = importer.file_structure(include="*/model.pkl").children
    if not packages:
        raise ValueError(f"No model.pkl in the model bundle {package_path}")
    model = importer.load_pickle(next(iter(packages)), "model.pkl")
    # Moves the model and chooses autocast (the bundle's setter)
    model.available_device = select_torch_device(try_gpu)
    print(f"{name} model running on: {model.available_device}")
    return model


def load_rings_model(package_path: Path, try_gpu: bool):
    import torch
    from torch.package import PackageImporter

    rings_model = PackageImporter(package_path).load_pickle(
        "LinearRingModel", "model.pkl"
    )
    rings_model.available_device = select_torch_device(try_gpu)
    rings_model.to(device=rings_model.available_device)
    print(f"Rings model running on: {rings_model.available_device}")
    # Synchronize internal device attribute for packaged models
    device = rings_model.available_device
    try:
        rings_model.device = device
    except Exception:  # noqa: BLE001
        try:
            setattr(rings_model, "device", device)  # noqa: B010
        except Exception:  # noqa: BLE001
            if hasattr(rings_model, "__dict__"):
                rings_model.__dict__["device"] = device
    # Use local device variable for autocast checks
    device_obj = torch.device(rings_model.available_device)
    rings_model.use_autocast = bool(
        torch.amp.autocast_mode.is_autocast_available(device_obj.type)
        and try_gpu
        and rings_model.available_device != "cpu"
    )
    return rings_model


def boundaries_table(boundaries, image_width: int) -> pd.DataFrame:
    """
    The ring boundaries found by the rings model as a table (column RBXY),
    after a dummy boundary at the top (row 0) that marks the incomplete ring.
    """
    import torch

    boundary_data = [{"RBXY": [[0, 0], [0, image_width - 1]]}]
    for boundary in boundaries:
        if isinstance(boundary, torch.Tensor):
            coords = boundary.cpu().numpy().tolist()
        else:
            coords = boundary
        boundary_data.append({"RBXY": coords})
    return pd.DataFrame(boundary_data)

