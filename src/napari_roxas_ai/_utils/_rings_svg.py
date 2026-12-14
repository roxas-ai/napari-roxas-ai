"""
The rings file of a sample: its ring boundaries as SVG polylines, in an SVG
of the size of the scan.

A boundary is a list of [row, col] points (the RBXY of the rings table); the
SVG has (x, y) = (col, row). The scan can be shown behind them, referenced by
its file name (so only while both files are in the same directory).
"""

import xml.etree.ElementTree as ET
from pathlib import Path

SVG_NAMESPACE = "http://www.w3.org/2000/svg"
ET.register_namespace("", SVG_NAMESPACE)


def write_rings_svg(
    path: str | Path,
    boundaries: list,
    image_shape: tuple[int, int],
    scan: str | Path | None = None,
) -> Path:
    """Write the ring boundaries, from the top of the image down, to an SVG
    of ``image_shape`` (height, width), over the image ``scan`` if given."""
    height, width = (int(n) for n in image_shape[:2])
    svg = ET.Element(
        f"{{{SVG_NAMESPACE}}}svg",
        {
            "width": str(width),
            "height": str(height),
            "viewBox": f"0 0 {width} {height}",
        },
    )
    if scan is not None:
        ET.SubElement(
            svg,
            f"{{{SVG_NAMESPACE}}}image",
            {
                "href": Path(scan).name,
                "width": str(width),
                "height": str(height),
            },
        )
    for boundary in boundaries:
        points = " ".join(
            f"{_number(col)},{_number(row)}" for row, col in boundary
        )
        ET.SubElement(
            svg,
            f"{{{SVG_NAMESPACE}}}polyline",
            {"points": points, "fill": "none", "stroke": "black", "stroke-width": "0.1%"},
        )
    ET.indent(svg)
    path = Path(path)
    ET.ElementTree(svg).write(path, encoding="utf-8", xml_declaration=True)
    return path


def _number(value) -> str:
    """A coordinate with 3 decimals, without trailing zeros."""
    return f"{round(float(value), 3):.15g}"


def read_rings_svg(path: str | Path) -> tuple[list, tuple[int, int]]:
    """The ring boundaries ([row, col] points each) and the image shape
    (height, width) of a rings SVG."""
    svg = ET.parse(path).getroot()
    image_shape = (int(float(svg.get("height"))), int(float(svg.get("width"))))
    boundaries = []
    for polyline in svg.iter(f"{{{SVG_NAMESPACE}}}polyline"):
        boundary = []
        for point in polyline.get("points", "").split():
            col, row = point.split(",")
            boundary.append([float(row), float(col)])
        boundaries.append(boundary)
    return boundaries, image_shape
