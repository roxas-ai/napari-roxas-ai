"""
Fingerprints of a sample's cells and rings, to tell whether its measurements
are out of date.

Measuring records, for each measurement file, the fingerprints of the cells
and rings it was measured from (``Key.MEASURED_FROM``, see
``measurement_sources``). The file is out of date once the sample's cells or
rings no longer have that fingerprint (``out_of_date``), also after a save
and a reload.

A fingerprint is taken of what the sample's files keep, so that saving and
reading give the same one:
- the cells: which pixels are cells (the file stores them rescaled, the
  reader reads them back as floats of 0 to 1);
- the rings: the boundary points as the rings SVG writes them (3 decimals),
  not their years.
"""

import hashlib
from collections.abc import Mapping

import numpy as np

from napari_roxas_ai._utils._rings_svg import _number

from .keys import Part

# The measurement files, as named in ``Key.MEASURED_FROM``; the CWT data
# are measured with the cells table
CELLS_TABLE = "cells_table"
RINGS_TABLE = "rings_table"

# The files each measurement ("both", "cells" or "rings") makes
_FILES = {
    "both": (CELLS_TABLE, RINGS_TABLE),
    "cells": (CELLS_TABLE,),
    "rings": (RINGS_TABLE,),
}


def _digest() -> "hashlib.blake2b":
    return hashlib.blake2b(digest_size=16)


def cells_fingerprint(data) -> str:
    """The fingerprint of cells data: its shape and which pixels are cells."""
    mask = np.asarray(data) > 0
    digest = _digest()
    digest.update(repr(mask.shape).encode())
    digest.update(np.packbits(mask, axis=None).tobytes())
    return digest.hexdigest()


def rings_fingerprint(features) -> str:
    """The fingerprint of rings (a rings layer's features): their boundary
    points, as the rings file keeps them."""
    digest = _digest()
    if features is not None and "RBXY" in features.columns:
        for boundary in features["RBXY"]:
            points = " ".join(
                f"{_number(row)},{_number(col)}" for row, col in boundary
            )
            digest.update(points.encode())
            digest.update(b";")
    return digest.hexdigest()


def measurement_sources(
    measurement: str, cells=None, rings=None
) -> dict[str, dict[str, str]]:
    """
    What a measurement ("both", "cells" or "rings") of ``cells`` (data)
    and ``rings`` (features) is measured from, by measurement file: the
    fingerprints of its inputs. Measuring both, each table depends on both
    (cells per ring, the ring of each cell).
    """
    inputs = {}
    if measurement in ("both", "cells"):
        inputs[Part.CELLS.value] = cells_fingerprint(cells)
    if measurement in ("both", "rings"):
        inputs[Part.RINGS.value] = rings_fingerprint(rings)
    return {file: dict(inputs) for file in _FILES[measurement]}


def out_of_date(
    measured_from: Mapping | None, fingerprints: Mapping[Part, str]
) -> frozenset[str]:
    """The measurement files whose cells or rings changed since they were
    measured. Unknown is not out of date: a file measured before
    fingerprints were recorded, or an input without a current
    fingerprint."""
    if not isinstance(measured_from, Mapping):
        return frozenset()
    current = {part.value: value for part, value in fingerprints.items()}
    return frozenset(
        file
        for file, inputs in measured_from.items()
        if isinstance(inputs, Mapping)
        and any(
            part in current and current[part] != fingerprint
            for part, fingerprint in inputs.items()
        )
    )
