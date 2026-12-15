"""
The rings file of a sample (``<sample>.rings.svg``): its ring boundaries as
SVG polylines, in an SVG of the size of the scan.

A boundary is a list of [row, col] points (the ``RBXY`` of a rings layer's
features); the SVG has (x, y) = (col, row), with 3 decimals. The scan is
shown behind them, referenced by its file name (so only while both files are
in the same directory).
"""

from __future__ import annotations

import io
import xml.etree.ElementTree as ET
from collections.abc import Sequence
from dataclasses import dataclass

import pandas as pd

from napari_roxas_ai._utils._rings_geometry import (
    UNDATED_OUTMOST_YEAR,
    rasterized,
    rings_features,
)

from ..keys import Key, Kind
from .base import DataFile, LayerData, LayerFile, sha1

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NAMESPACE)


@dataclass(frozen=True, eq=False)
class Rings:
    """What the rings file keeps: the ring boundaries, from the top of the
    image down, and the size of the image (height, width) they are on (to
    write them; their fingerprint doesn't depend on it)."""

    boundaries: Sequence
    image_shape: tuple[int, int] | None = None

    @classmethod
    def of(
        cls, features: pd.DataFrame | None, image_shape=None
    ) -> Rings:
        """The rings of a rings layer's ``features`` (their ``RBXY``)."""
        if features is None or "RBXY" not in features.columns:
            boundaries = []
        else:
            boundaries = features["RBXY"].tolist()
        shape = None if image_shape is None else tuple(image_shape[:2])
        return cls(boundaries, shape)

    def features(self, outmost_year: int | None) -> pd.DataFrame:
        """The rings' table (see ``rings_features``), dated back from the
        ``outmost_year`` (undated: ``UNDATED_OUTMOST_YEAR``)."""
        return rings_features(
            pd.DataFrame({"RBXY": list(self.boundaries)}),
            UNDATED_OUTMOST_YEAR if outmost_year is None else outmost_year,
            self.image_shape,
        )


@dataclass(frozen=True)
class RingsFile(DataFile, LayerFile):
    """The rings SVG: the boundary points as it keeps them (3 decimals), not
    their years. Nothing to keep without boundaries.

    Its layer is a labels layer of the rings, labelled by year, counted back
    from the sample's outmost complete year; its features hold the
    boundaries (``RBXY``) and what is computed from them."""

    kind = Kind.RINGS

    def content_of(self, layer) -> Rings:
        return Rings.of(layer.features, layer.data.shape)

    def layer_from(self, content: Rings, metadata) -> LayerData:
        features = content.features(
            metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
        )
        data, colormap = rasterized(features, content.image_shape)
        return data, {"features": features, "colormap": colormap}, "labels"

    def fingerprint(self, content: Rings) -> str | None:
        if not len(content.boundaries):
            return None
        return sha1(";".join(_points(b) for b in content.boundaries))

    def encode(self, content: Rings, paths) -> bytes | None:
        if not len(content.boundaries):
            return None
        if content.image_shape is None:
            raise ValueError("The rings file needs the size of the image")
        height, width = (int(n) for n in content.image_shape)
        svg = ET.Element(
            f"{{{SVG_NAMESPACE}}}svg",
            {
                "width": str(width),
                "height": str(height),
                "viewBox": f"0 0 {width} {height}",
            },
        )
        scan = paths.scan
        if scan is not None:
            ET.SubElement(
                svg,
                f"{{{SVG_NAMESPACE}}}image",
                {"href": scan.name, "width": str(width), "height": str(height)},
            )
        for boundary in content.boundaries:
            ET.SubElement(
                svg,
                f"{{{SVG_NAMESPACE}}}polyline",
                {
                    "points": _points(boundary, xy=True),
                    "fill": "none",
                    "stroke": "black",
                    "stroke-width": "0.1%",
                },
            )
        ET.indent(svg)
        buffer = io.BytesIO()
        ET.ElementTree(svg).write(
            buffer, encoding="utf-8", xml_declaration=True
        )
        return buffer.getvalue()

    def decode(self, data: bytes) -> Rings:
        svg = ET.fromstring(data)
        image_shape = (
            int(float(svg.get("height"))),
            int(float(svg.get("width"))),
        )
        boundaries = []
        for polyline in svg.iter(f"{{{SVG_NAMESPACE}}}polyline"):
            boundary = []
            for point in polyline.get("points", "").split():
                col, row = point.split(",")
                boundary.append([float(row), float(col)])
            boundaries.append(boundary)
        return Rings(boundaries, image_shape)


def _points(boundary, xy: bool = False) -> str:
    """The points of a boundary as the SVG keeps them: "row,col" (or "x,y"
    = "col,row" with ``xy``), with 3 decimals."""
    return " ".join(
        f"{_number(col)},{_number(row)}" if xy else f"{_number(row)},{_number(col)}"
        for row, col in boundary
    )


def _number(value) -> str:
    """A coordinate with 3 decimals, without trailing zeros."""
    return f"{round(float(value), 3):.15g}"
