"""The image files of a sample: its scan and its cells."""

from __future__ import annotations

import io
from dataclasses import dataclass

import numpy as np
from PIL import Image

from napari_roxas_ai._utils._colormap_utils import make_binary_labels_colormap

from ..keys import Kind, Part
from .base import DataFile, InputFile, LayerData, LayerFile, array_bytes, sha1

# Scans are large on purpose
Image.MAX_IMAGE_PIXELS = None


def _pixels(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.array(image)


@dataclass(frozen=True)
class ScanFile(InputFile, LayerFile):
    """The scan: its pixels, an image layer."""

    kind = Kind.SCAN

    def content_of(self, layer) -> np.ndarray:
        return layer.data

    def layer_from(self, content: np.ndarray, metadata) -> LayerData:
        return content, {}, "image"

    def decode(self, data: bytes) -> np.ndarray:
        return _pixels(data)

    def fingerprint(self, content: np.ndarray) -> str:
        pixels = np.asarray(content)
        return sha1(repr(pixels.shape), pixels.dtype.str, array_bytes(pixels))


@dataclass(frozen=True)
class CellsFile(DataFile, LayerFile):
    """The cells image: which pixels are cells (white on black). The content
    is a labels array, cells where it is not 0: a labels layer."""

    kind = Kind.CELLS
    TBR_part = Part.CELLS

    def content_of(self, layer) -> np.ndarray:
        return layer.data

    def layer_from(self, content: np.ndarray, metadata) -> LayerData:
        colormap = make_binary_labels_colormap(create_random_color=False)
        return content, {"colormap": colormap}, "labels"

    def decode(self, data: bytes) -> np.ndarray:
        """1 where the image has its brightest value (the cells), else 0
        (an image of one value has no cells)."""
        pixels = _pixels(data)
        if pixels.size == 0 or pixels.max() == pixels.min():
            return np.zeros(pixels.shape, dtype=int)
        return (pixels == pixels.max()).astype(int)

    def encode(self, content: np.ndarray, paths) -> bytes:
        mask = np.asarray(content) > 0
        buffer = io.BytesIO()
        Image.fromarray(mask.astype(np.uint8) * 255).save(buffer, format="PNG")
        return buffer.getvalue()

    def fingerprint(self, content: np.ndarray) -> str:
        mask = np.asarray(content) > 0
        return sha1(repr(mask.shape), array_bytes(np.packbits(mask, axis=None)))
