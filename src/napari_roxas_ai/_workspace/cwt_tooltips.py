"""
The tooltips of the CWT circles: hovering a circle shows the cell, the wall,
its thickness and whether it was kept (installed on each viewer by its
workspace).
"""

from typing import TYPE_CHECKING, Any, Dict, Optional

import numpy as np
from qtpy.QtCore import QPoint
from qtpy.QtGui import QTextDocument
from qtpy.QtWidgets import QToolTip

from .files import CWT
from .keys import Kind
from .workspace import Workspace

if TYPE_CHECKING:
    import napari


def install_cwt_tooltips(viewer: "napari.viewer.Viewer") -> None:
    if on_cwt_mouse_move not in viewer.mouse_move_callbacks:
        viewer.mouse_move_callbacks.append(on_cwt_mouse_move)


def format_cwt_tooltip(circle: Dict[str, Any]) -> str:
    cell_id = circle.get("cell_id", "")
    wall = str(circle.get("wall", "")).capitalize()
    radius_um = circle.get("radius_um")
    if radius_um is not None:
        cwt_str = f"{float(radius_um):.2f} µm"
    else:
        cwt_str = "N/A"
    status = circle.get("status", "included")
    reason = circle.get("reason", "")

    status_color = "#28a745" if status == "included" else "#d9534f"
    status_label = status.capitalize()

    lines = [
        f"<b>Cell {cell_id}</b> ({wall} wall)",
        f"<b>CWT:</b> {cwt_str}",
        f"<b>Status:</b> <span style='color: {status_color};'><b>{status_label}</b></span>",
    ]
    if status != "included" and reason:
        lines.append(f"<b>Reason:</b> {reason}")

    return "<br>".join(lines)


def calculate_cwt_tooltip_pos(
    circle_center: QPoint,
    radius_screen: float,
    wall: str,
    tooltip_html: str,
    margin: int = 12,
) -> QPoint:
    """Calculate target screen coordinate for QToolTip.showText so that the entire
    tooltip box appears outside the cell wall circle with a constant visual margin
    (above for pith, below for bark, left for left, right for right).
    """
    doc = QTextDocument()
    doc.setDefaultFont(QToolTip.font())
    doc.setHtml(tooltip_html)
    size = doc.size()
    box_w = int(size.width()) + 16
    box_h = int(size.height()) + 12

    wall_lower = str(wall).lower()
    r = int(round(radius_screen))
    cx, cy = circle_center.x(), circle_center.y()

    if wall_lower == "pith":
        # Entire box ABOVE the circle: bottom edge placed margin pixels above top of circle
        return QPoint(
            cx - box_w // 2,
            cy - r - box_h - margin,
        )
    elif wall_lower == "bark":
        # Entire box BELOW the circle: top edge placed margin pixels below bottom of circle
        return QPoint(
            cx - box_w // 2,
            cy + r + margin,
        )
    elif wall_lower == "left":
        # Entire box LEFT of the circle: right edge placed margin pixels left of circle
        return QPoint(
            cx - r - box_w - margin,
            cy - box_h // 2,
        )
    elif wall_lower == "right":
        # Entire box RIGHT of the circle: left edge placed margin pixels right of circle
        return QPoint(
            cx + r + margin,
            cy - box_h // 2,
        )
    else:
        return QPoint(cx + r + margin, cy - box_h // 2)


_last_hovered_cwt_key: Optional[Any] = None


def on_cwt_mouse_move(viewer: "napari.viewer.Viewer", event: Any):
    global _last_hovered_cwt_key
    if not hasattr(viewer, "layers"):
        return

    cwt_layers = [
        layer
        for layer in Workspace.of(viewer).find_all(Kind.CWT_CIRCLES)
        if layer.visible
    ]

    if not cwt_layers:
        if _last_hovered_cwt_key is not None:
            _last_hovered_cwt_key = None
            try:
                QToolTip.hideText()
            except Exception:
                pass
        return

    pos = getattr(event, "position", None)
    if pos is None:
        if _last_hovered_cwt_key is not None:
            _last_hovered_cwt_key = None
            try:
                QToolTip.hideText()
            except Exception:
                pass
        return

    hovered_circle = None
    hovered_layer = None
    hovered_layer_name = ""
    min_dist = float("inf")

    sample = Workspace.of(viewer).sample
    cwt = sample.content(CWT) if sample is not None else None
    circles = (cwt or {}).get("circles", [])
    for layer in cwt_layers if circles else []:
        try:
            data_pos = layer.world_to_data(pos)
            y, x = float(data_pos[-2]), float(data_pos[-1])

            for circle in circles:
                center = circle.get("center_yx")
                if not center or len(center) < 2:
                    continue
                cy, cx = float(center[0]), float(center[1])
                r = float(circle.get("radius_px", 0.0))
                dist = ((y - cy) ** 2 + (x - cx) ** 2) ** 0.5
                if dist <= (r + 2.0):
                    if dist < min_dist:
                        min_dist = dist
                        hovered_circle = circle
                        hovered_layer = layer
                        hovered_layer_name = getattr(layer, "name", "")
        except Exception:
            continue

    if hovered_circle is not None and hovered_layer is not None:
        circle_key = (
            hovered_layer_name,
            hovered_circle.get("cell_id"),
            str(hovered_circle.get("wall", "")).lower(),
        )
        if circle_key != _last_hovered_cwt_key:
            _last_hovered_cwt_key = circle_key
            tooltip_html = format_cwt_tooltip(hovered_circle)
            try:
                center = hovered_circle.get("center_yx", [0.0, 0.0])
                cy_data, cx_data = float(center[0]), float(center[1])
                r_data = float(hovered_circle.get("radius_px", 0.0))

                qv = getattr(viewer.window, "_qt_viewer", None)
                if qv is not None and hasattr(qv, "canvas"):
                    canvas = qv.canvas
                    transform = (
                        canvas.view.transform * canvas.view.scene.transform
                    )

                    # Transform circle center: layer data coords -> world -> canvas -> screen
                    world_center = hovered_layer.data_to_world([cy_data, cx_data])
                    canvas_center = transform.map(
                        [world_center[-1], world_center[-2]]
                    )[:2]
                    circle_center_screen = canvas.native.mapToGlobal(
                        QPoint(
                            int(round(canvas_center[0])),
                            int(round(canvas_center[1])),
                        )
                    )

                    # Transform individual circle perimeter point to determine screen radius
                    world_edge = hovered_layer.data_to_world(
                        [cy_data, cx_data + r_data]
                    )
                    canvas_edge = transform.map(
                        [world_edge[-1], world_edge[-2]]
                    )[:2]
                    radius_screen = max(
                        1.0,
                        float(np.linalg.norm(canvas_edge - canvas_center)),
                    )

                    target_pos = calculate_cwt_tooltip_pos(
                        circle_center_screen,
                        radius_screen,
                        hovered_circle.get("wall", ""),
                        tooltip_html,
                    )
                    QToolTip.showText(target_pos, tooltip_html)
            except Exception:
                pass
    else:
        if _last_hovered_cwt_key is not None:
            _last_hovered_cwt_key = None
            try:
                QToolTip.hideText()
            except Exception:
                pass
