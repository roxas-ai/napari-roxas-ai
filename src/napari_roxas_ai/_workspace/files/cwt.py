"""
The CWT data of a sample: the circles the cell wall thickness of a sample of
its cells was measured with, shown as a layer of circles (the
``cwt_visualization`` settings: shown at all, colours, edge width).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from napari_roxas_ai._settings import SettingsManager

from ..keys import Kind
from .base import LayerData, LayerFile
from .tables import JsonFile


class CwtFile(JsonFile, LayerFile):
    """JSON data of the measured circles (``circles``: per cell wall, its
    centre and radius in pixels, its thickness and whether it was kept)."""

    kind = Kind.CWT_CIRCLES

    def layer_from(self, content: dict[str, Any], metadata) -> LayerData | None:
        settings = SettingsManager()
        enabled = settings.get("cwt_visualization.enabled")
        if enabled is False:
            return None
        included = str(
            settings.get("cwt_visualization.included_color") or "lime"
        ).strip()
        excluded = str(
            settings.get("cwt_visualization.excluded_color") or "red"
        ).strip()
        edge_width = float(settings.get("cwt_visualization.edge_width") or 3.0)

        boxes, colors, features = [], [], []
        for circle in content.get("circles") or []:
            center = circle.get("center_yx")
            if not center or len(center) < 2:
                continue
            cy, cx = float(center[0]), float(center[1])
            r = float(circle.get("radius_px", 0.0))
            # An ellipse is given by its bounding box
            boxes.append(
                np.array(
                    [
                        [cy - r, cx - r],
                        [cy - r, cx + r],
                        [cy + r, cx + r],
                        [cy + r, cx - r],
                    ]
                )
            )
            status = circle.get("status", "included")
            colors.append(included if status == "included" else excluded)
            features.append(
                {
                    "cell_id": circle.get("cell_id", ""),
                    "wall": str(circle.get("wall", "")).capitalize(),
                    "cwt_um": circle.get("radius_um"),
                    "status": status,
                    "reason": circle.get("reason", ""),
                }
            )
        if not boxes:
            return None
        # With their shape type: a redraw sets the data of the layer
        data = [(box, "ellipse") for box in boxes]
        attributes = {
            "edge_color": colors,
            "edge_width": edge_width,
            "face_color": [0, 0, 0, 0],
            "features": pd.DataFrame(features),
            "opacity": 1.0,
        }
        return data, attributes, "shapes"
