from typing import Optional

from napari_roxas_ai._utils._rings_geometry import UNDATED_OUTMOST_YEAR
from napari_roxas_ai._workspace import RINGS, Key, Sample


def shift_rings_years(sample: Sample, offset: int) -> Optional[tuple[int, int]]:
    """
    Shift the sample's outmost year by `offset`, leaving it to be saved: its
    rings (and their layer) are dated from it.

    Returns the new first and last ring year, or None without rings.
    """
    last_year = sample.metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
    new_last_year = (
        last_year if last_year is not None else UNDATED_OUTMOST_YEAR
    ) + offset
    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: new_last_year})
    rings = sample.content(RINGS)
    if rings is None or not len(rings.boundaries):
        return None
    features = rings.features(new_last_year)
    return int(features["YEAR"].min()), int(features["YEAR"].max())
