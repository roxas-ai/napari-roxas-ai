"""
The annotated image of a sample: its cells and rings drawn onto its scan.
"""

from collections.abc import Sequence
from pathlib import Path
from typing import Any, Optional

import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageColor

from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._workspace.paths import SamplePaths

settings = SettingsManager()


def _parse_color_rgb(color: Any) -> tuple[int, int, int]:
    """Parse color into (R, G, B) tuple in 0-255 range."""
    if isinstance(color, str):
        try:
            return ImageColor.getrgb(color)[:3]
        except Exception:
            return (0, 255, 255)
    elif isinstance(color, (list, tuple)) and len(color) >= 3:
        c = color[:3]
        if all(isinstance(x, float) and x <= 1.0 for x in c):
            return tuple(int(round(x * 255)) for x in c)
        return tuple(int(x) for x in c)
    return (0, 255, 255)


def interpolate_row_at_col(coords_rc: Any, col_query: float) -> float:
    """Compute the row (y) coordinate where a polyline crosses col_query."""
    if not isinstance(coords_rc, (list, tuple, np.ndarray)):
        return float("nan")
    pts = np.asarray(coords_rc, dtype=float)
    if pts.ndim != 2 or len(pts) == 0:
        return float("nan")
    if len(pts) == 1:
        return float(pts[0, 0])

    for i in range(len(pts) - 1):
        r0, c0 = pts[i]
        r1, c1 = pts[i + 1]
        if (c0 <= col_query <= c1) or (c1 <= col_query <= c0):
            if c1 == c0:
                return float(r0)
            t = (col_query - c0) / (c1 - c0)
            return float(r0 + t * (r1 - r0))

    idx = int(np.argmin(np.abs(pts[:, 1] - col_query)))
    return float(pts[idx, 0])


def _draw_rings_and_years(img: np.ndarray, rings_features: pd.DataFrame) -> bool:
    """Draw the ring polylines and their YEAR labels onto img (BGR, in place).

    Returns True if at least one ring was labelled.
    """
    df = rings_features.copy()
    h, w = img.shape[:2]

    # Prefer YEAR ordering; otherwise fall back to cells_above if present
    if "YEAR" in df.columns:
        df = df.sort_values("YEAR").reset_index(drop=True)
    elif "cells_above" in df.columns:
        df = df.sort_values("cells_above").reset_index(drop=True)

    if df.empty:
        return False

    # Estimate mean ring width in pixels using consecutive cells_above differences
    mean_ring_width_px = 40.0  # fallback
    ring_width_px = None
    if "cells_above" in df.columns and len(df) >= 2:
        band_area = df["cells_above"].shift(-1) - df["cells_above"]
        rw = (band_area / float(w)).abs()
        # For the last ring, reuse median of previous widths
        if len(rw) > 1:
            rw.iloc[-1] = float(rw.iloc[:-1].median())
        ring_width_px = rw
        rw_valid = rw.dropna()
        if not rw_valid.empty:
            mean_ring_width_px = float(rw_valid.mean())

    # Target font height is determined by configured year_label_size percentage of mean ring width (min 12 px)
    raw_label_size = settings.get("annotated_image.year_label_size", 20)
    try:
        year_label_fraction = max(0.0, float(raw_label_size) / 100.0)
    except (ValueError, TypeError):
        year_label_fraction = 0.20

    target_h = max(12.0, year_label_fraction * mean_ring_width_px)

    # Convert desired pixel height to OpenCV font scale
    sample_label = "9999"
    (_tw, th), _baseline = cv2.getTextSize(
        sample_label, cv2.FONT_HERSHEY_SIMPLEX, 1.0, 1
    )
    font_scale = target_h / max(th, 1)

    # Make text thicker
    thickness_text = max(3, int(round(font_scale * 3.0)))

    # Thicker black ring separator lines
    ring_line_thickness = 6  # was 3 (double thickness)

    did_draw = False
    # Horizontally center the calendar years across the image width
    center_c = w / 2.0

    # Precompute row (y) positions at the center column for each ring boundary
    rows_at_center = []
    for i, row in df.iterrows():
        coords = row["RBXY"]
        r = interpolate_row_at_col(coords, center_c)
        rows_at_center.append(r)

    # Draw each ring and label
    for i, row in df.iterrows():
        coords = row["RBXY"]
        if not isinstance(coords, (list, tuple, np.ndarray)) or len(coords) < 2:
            continue

        # RBXY is [row, col]; OpenCV expects (x=col, y=row)
        pts = (
            np.array([[p[1], p[0]] for p in coords], dtype=np.float32)
            .round()
            .astype(np.int32)
            .reshape((-1, 1, 2))
        )

        cv2.polylines(
            img,
            [pts],
            isClosed=False,
            color=(0, 0, 0),
            thickness=ring_line_thickness,
        )

        year = None
        if "YEAR" in row.index:
            year = row["YEAR"]
        elif "ring_year" in row.index:
            year = row["ring_year"]
        if year is None:
            continue

        this_r = rows_at_center[i]
        if np.isnan(this_r):
            continue

        prev_r = (
            rows_at_center[i - 1]
            if i > 0 and not np.isnan(rows_at_center[i - 1])
            else 0.0
        )
        center_r = 0.5 * (prev_r + this_r)

        label = str(int(year))

        # Center the text around (center_c, center_r)
        (tw, th), baseline = cv2.getTextSize(
            label, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness_text
        )
        x = int(round(center_c - tw / 2.0))
        y = int(round(center_r + th / 2.0))

        # Keep text inside the image bounds
        x = max(0, min(x, w - tw - 1))
        y = max(th + 1, min(y, h - 1))

        cv2.putText(
            img,
            label,
            (x, y),
            cv2.FONT_HERSHEY_SIMPLEX,
            font_scale,
            (0, 0, 0),
            thickness_text,
            cv2.LINE_AA,
        )

        did_draw = True

    return did_draw


def save_annotated_scan_image(
    scan_path: Optional[str] = None,
    annotated_path: str = "",
    rings_features: Optional[pd.DataFrame] = None,
    cells_data: Optional[np.ndarray] = None,
    scan_data: Optional[np.ndarray] = None,
) -> None:
    """Draw cells layer + ring polylines + YEAR labels onto scan image and save.

    - Overlays cell lumina with configured opacity and fill color.
    - Without rings (empty or missing rings_features), only the cell lumina
      are drawn onto the scan.
    - Uses a single, constant font size for all rings.
    - Font height is set based on configured year_label_size percentage of mean ring width (min 12 px).
    - YEAR label is placed vertically centered between this ring and the next one.
    - Ring separator lines are drawn black and thicker.
    - Draws black text (no outline).
    - Downscales the image according to configured scale_factor.
    """

    has_rings = (
        rings_features is not None
        and not rings_features.empty
        and "RBXY" in rings_features.columns
    )
    has_cells = (
        cells_data is not None
        and isinstance(cells_data, np.ndarray)
        and cells_data.size > 0
    )
    if not has_rings and not has_cells:
        return

    # Load or use in-memory scan image
    if scan_data is not None and isinstance(scan_data, np.ndarray) and scan_data.size > 0:
        img = scan_data.copy()
    elif scan_path is not None and Path(scan_path).exists():
        img = np.array(Image.open(scan_path))
    else:
        return

    if img.ndim == 2:
        img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    elif img.shape[2] == 4:
        img = cv2.cvtColor(img, cv2.COLOR_RGBA2BGR)
    else:
        img = cv2.cvtColor(img, cv2.COLOR_RGB2BGR)

    h, w = img.shape[:2]

    # Blend cells layer if available
    if has_cells:
        if cells_data.ndim == 3:
            cells_mask = np.any(cells_data != 0, axis=-1)
        else:
            cells_mask = cells_data != 0

        if cells_mask.shape[:2] != (h, w):
            cells_mask = cv2.resize(
                cells_mask.astype(np.uint8),
                (w, h),
                interpolation=cv2.INTER_NEAREST,
            ).astype(bool)

        if np.any(cells_mask):
            raw_opacity = settings.get("annotated_image.cell_opacity", 50)
            try:
                cell_opacity = float(raw_opacity) / 100.0
            except (ValueError, TypeError):
                cell_opacity = 0.50
            cell_opacity = max(0.0, min(1.0, cell_opacity))

            fill_color = settings.get("annotated_image.cell_fill_color", "yellow")
            r, g, b = _parse_color_rgb(fill_color)
            color_bgr = np.array([b, g, r], dtype=np.uint8)

            lut_3ch = np.zeros((1, 256, 3), dtype=np.uint8)
            for c in range(3):
                lut_3ch[0, :, c] = np.clip(
                    np.round(
                        np.arange(256) * (1.0 - cell_opacity) + color_bgr[c] * cell_opacity
                    ),
                    0,
                    255,
                ).astype(np.uint8)

            blended = cv2.LUT(img, lut_3ch)
            mask_u8 = cells_mask.astype(np.uint8) if cells_mask.dtype != np.uint8 else cells_mask
            cv2.copyTo(blended, mask_u8, img)

    if has_rings and not _draw_rings_and_years(img, rings_features):
        return

    # Resize image if scale factor is configured and different from 1.0
    raw_scale = settings.get("annotated_image.scale_factor", 1.0)
    try:
        scale_factor = float(raw_scale)
    except (ValueError, TypeError):
        scale_factor = 1.0

    if scale_factor > 0 and scale_factor != 1.0:
        new_w = max(1, int(round(w * scale_factor)))
        new_h = max(1, int(round(h * scale_factor)))
        img = cv2.resize(
            img,
            (new_w, new_h),
            interpolation=cv2.INTER_AREA if scale_factor < 1.0 else cv2.INTER_LINEAR,
        )

    raw_quality = settings.get("annotated_image.quality", 75)
    try:
        quality = int(raw_quality)
    except (ValueError, TypeError):
        quality = 75
    quality = max(1, min(100, quality))

    success = cv2.imwrite(
        str(annotated_path),
        img,
        [cv2.IMWRITE_JPEG_QUALITY, quality],
    )
    if not success:
        is_success, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, quality])
        if is_success:
            with open(annotated_path, "wb") as f:
                f.write(buf)



def save_sample_annotated_image(
    paths: SamplePaths,
    rings_features: pd.DataFrame,
    cells_data: Optional[np.ndarray] = None,
    scan_data: Optional[np.ndarray] = None,
) -> Optional[Path]:
    """
    Draw the cells and rings onto the scan of a sample and save it as the
    sample's annotated image.

    ``cells_data`` and ``scan_data`` are taken from the sample's files when
    they are not given. Returns the annotated image, None if it was not
    written.
    """
    if cells_data is None and paths.cells.exists():
        try:
            with Image.open(paths.cells) as c_img:
                cells_data = np.array(c_img)
        except Exception as e:  # noqa: BLE001
            print(f"Could not load cells image from {paths.cells}: {e}")

    scan = paths.scan
    has_scan_data = (
        isinstance(scan_data, np.ndarray) and scan_data.size > 0
    )
    if not has_scan_data and scan is None:
        print(
            f"Annotated image export skipped for {paths.name}: "
            "no scan image available"
        )
        return None
    try:
        save_annotated_scan_image(
            scan_path=None if scan is None else str(scan),
            annotated_path=str(paths.annotated_image),
            rings_features=rings_features,
            cells_data=cells_data,
            scan_data=scan_data,
        )
        return paths.annotated_image
    except Exception as e:  # noqa: BLE001
        print(f"Annotated image export failed for {paths.name}: {e}")
        return None


def TBR_save_layers_annotated_image(
    layers: Sequence[Any], sample_stem_path: Optional[str]
) -> Optional[Path]:
    """
    Draw the annotated image of a sample from its layers in the viewer (the
    cells fall back to the sample's cells file).

    ``sample_stem_path`` is the stem the layers of the sample carry in their
    metadata.
    """
    if not isinstance(sample_stem_path, str) or not sample_stem_path.strip():
        print("Annotated image export skipped: the sample stem is unknown")
        return None

    scan_ext = settings.get("file_extensions.scan_file_extension")[0]
    cells_ext = settings.get("file_extensions.cells_file_extension")[0]
    rings_ext = settings.get("file_extensions.rings_file_extension")[0]

    scan_data = None
    cells_data = None
    rings_features = pd.DataFrame()
    for layer in layers:
        layer_meta = getattr(layer, "metadata", None) or {}
        if layer_meta.get("sample_stem_path") != sample_stem_path:
            continue
        if layer.name.endswith(scan_ext):
            scan_data = layer.data
        elif layer.name.endswith(cells_ext):
            cells_data = layer.data
        elif layer.name.endswith(rings_ext):
            features = getattr(layer, "features", None)
            if features is not None:
                rings_features = features

    return save_sample_annotated_image(
        SamplePaths(sample_stem_path),
        rings_features,
        cells_data=cells_data,
        scan_data=scan_data,
    )
