"""
torch and torch.package.PackageImporter are imported lazily
"""

from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._utils._rings_geometry import update_rings_geometries
from napari_roxas_ai._jobs import Message, Progress
from napari_roxas_ai._workspace import (
    ANNOTATED_IMAGE,
    CELLS,
    METADATA,
    RINGS,
    SCAN,
    Key,
    Rings,
    SamplePaths,
    SampleSnapshot,
    built_from,
    save_records,
)

from .._utils._segmentation_postprocess import (
    remove_border_touching_components,
    remove_components_intersecting,
)
from .._utils._torch_device import select_torch_device

# Disable DecompressionBomb warnings for large images
Image.MAX_IMAGE_PIXELS = None


def segment_sample(
    image: np.ndarray,
    cells_model_path: Optional[Path],
    rings_model_path: Optional[Path],
    try_gpu: bool,
    cells_name: str,
    rings_name: str,
    decay_model_path: Optional[Path] = None,
):
    """
    Segment the cells and the rings of one image.

    With a decay model, the cells touching a decay area are left out.

    Returns {"cells": {"data", "name"}, "rings": {"data", "name", "features"}}
    with the segmented parts.
    """
    PHASE_STEPS = 100
    phases = 2 * (
        int(cells_model_path is not None) + int(rings_model_path is not None)
    )
    total = phases * PHASE_STEPS
    start = 0  # of the current phase
    results = {}

    if cells_model_path is not None:
        yield Progress(start, total, "Loading the cells model…")
        _import_torch()
        cells_model = load_cells_model(cells_model_path, try_gpu)
        decay_model = None
        if decay_model_path is not None:
            decay_model = load_decay_model(decay_model_path, try_gpu)
        start += PHASE_STEPS

        yield Progress(start, total, "Detecting cells…")
        detection = detect_cells(image, cells_model, decay_model)
        while True:
            try:
                fraction, message = next(detection)
            except StopIteration as stop:
                cells_binary = stop.value
                break
            yield Progress(
                start + int(PHASE_STEPS * fraction), total, message
            )

        results["cells"] = {"data": cells_binary, "name": cells_name}
        start += PHASE_STEPS

    if rings_model_path is not None:
        yield Progress(start, total, "Loading the rings model…")
        _import_torch()
        rings_model = load_rings_model(rings_model_path, try_gpu)
        start += PHASE_STEPS

        # The rings model infers in one step (its code is part of the model)
        yield Progress(start, total, "Detecting rings…")
        rings_labels, rings_boundaries = rings_model.infer(image)
        results["rings"] = {
            "data": rings_labels.astype("int32"),
            "name": rings_name,
            "features": boundaries_table(rings_boundaries, image.shape[1]),
        }
        # Lets a cancel during the detection take effect
        yield Progress(total, total, "Detecting rings…")

    return results


def segment_samples(
    scan_file_paths: list[str],
    cells_model_path: Optional[Path],
    rings_model_path: Optional[Path],
    try_gpu: bool,
    default_rings_year: Any,
    decay_model_path: Optional[Path] = None,
):
    """
    Segment the scans one after the other and write the cells and/or rings
    files and the annotated image of each.

    With a decay model, the cells touching a decay area are left out.

    A scan that fails is reported and skipped.
    """
    total = len(scan_file_paths)
    yield Progress(0, total, "Loading the models…")
    _import_torch()
    cells_model = rings_model = decay_model = None
    if cells_model_path is not None:
        cells_model = load_cells_model(cells_model_path, try_gpu)
        if decay_model_path is not None:
            decay_model = load_decay_model(decay_model_path, try_gpu)
    if rings_model_path is not None:
        rings_model = load_rings_model(rings_model_path, try_gpu)

    processed = 0
    for file_idx, scan_file_path in enumerate(scan_file_paths, 1):
        file_name = Path(scan_file_path).name
        yield Progress(
            file_idx - 1, total, f"Segmenting {file_name} ({file_idx}/{total})"
        )
        try:
            paths = SamplePaths.of_file(scan_file_path)
            scan_data = SCAN.read(paths)
            metadata = METADATA.read(paths)
            values = {
                Key.SAMPLE_NAME: metadata.get(Key.SAMPLE_NAME) or paths.name
            }

            # What the annotated image is drawn from
            contents = {SCAN: scan_data}
            # The fingerprint of each file written (see ``_workspace.files``)
            written = {}

            if cells_model is not None:
                cells_binary = _run_to_end(
                    detect_cells(scan_data, cells_model, decay_model)
                )
                cells_data = (cells_binary * 255).astype("uint8")
                CELLS.write(paths, cells_data)
                contents[CELLS] = cells_data
                written[CELLS] = CELLS.fingerprint(cells_data)
                values[Key.CELLS_SEGMENTATION_MODEL] = Path(
                    cells_model_path
                ).name
                # None without the decay analysis
                values[Key.CELLS_DECAY_MODEL] = (
                    Path(decay_model_path).name
                    if decay_model is not None
                    else None
                )
                values[Key.CELLS_SEGMENTATION_DATETIME] = (
                    datetime.now().isoformat()
                )

            if rings_model is not None:
                rings_labels, rings_boundaries = rings_model.infer(scan_data)
                boundaries_df = boundaries_table(
                    rings_boundaries, scan_data.shape[1]
                )
                last_year = int(
                    metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
                    or default_rings_year
                )
                rings_features, _, _ = update_rings_geometries(
                    rings_table=boundaries_df,
                    last_year=last_year,
                    image_shape=rings_labels.shape,
                )
                rings = Rings.of(rings_features, rings_labels.shape)
                RINGS.write(paths, rings)
                contents[RINGS] = rings
                written[RINGS] = RINGS.fingerprint(rings)
                values[Key.RINGS_OUTMOST_COMPLETE_YEAR] = last_year
                values[Key.RINGS_SEGMENTATION_MODEL] = Path(
                    rings_model_path
                ).name
                values[Key.RINGS_SEGMENTATION_DATETIME] = (
                    datetime.now().isoformat()
                )

            # Segmented from the scan (see ``_workspace.files``)
            scan = {SCAN: SCAN.fingerprint(scan_data)}
            records = {}
            if cells_model is not None:
                records.update(built_from(CELLS, scan))
            if rings_model is not None:
                records.update(built_from(RINGS, scan))
            values[Key.BUILT_FROM] = {
                **(metadata.get(Key.BUILT_FROM) or {}),
                **records,
            }
            values.update(save_records(metadata, written))
            metadata = metadata.with_values(values)
            METADATA.write(paths, metadata)

            # Annotated image: cells and rings (if any) drawn onto the scan.
            # Without new cells, the cells file on disk (if any) is used.
            contents[METADATA] = metadata
            ANNOTATED_IMAGE.draw(SampleSnapshot(paths, contents))

            tasks = []
            if cells_model is not None:
                tasks.append(f"Cells ({Path(cells_model_path).name})")
            if rings_model is not None:
                tasks.append(f"Rings ({Path(rings_model_path).name})")
            print(
                f"[Batch Segmentation] [{file_idx}/{total}] {file_name}: "
                f"{', '.join(tasks)}"
            )
            processed += 1

        except Exception as e:  # noqa: BLE001
            print(
                f"[Batch Segmentation] [{file_idx}/{total}] Error processing "
                f"{file_name}: {e}"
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


def _run_to_end(generator):
    """The return value of a generator, its yields are ignored."""
    while True:
        try:
            next(generator)
        except StopIteration as stop:
            return stop.value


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

