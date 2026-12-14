from typing import TYPE_CHECKING, Optional

from napari_roxas_ai._utils._rings_geometry import (
    UNDATED_OUTMOST_YEAR,
    update_rings_geometries,
)
from napari_roxas_ai._workspace import Key, Sample

if TYPE_CHECKING:
    import napari


def shift_rings_layer_years(
    viewer: "napari.viewer.Viewer",
    sample: Sample,
    layer: "napari.layers.Labels",
    offset: int,
) -> Optional[tuple[int, int]]:
    """
    Shift the sample's outmost year by `offset`, and the years of its rings
    layer (table, labels) with it, leaving them to be saved.

    Returns the new first and last ring year, or None without a ring table.
    """
    last_year = sample.metadata.get(Key.RINGS_OUTMOST_COMPLETE_YEAR)
    new_last_year = (
        last_year if last_year is not None else UNDATED_OUTMOST_YEAR
    ) + offset

    features = layer.features.copy()
    years = None
    if len(features) > 0 and "YEAR" in features.columns:
        start = new_last_year - len(features) + 1
        features["YEAR"] = list(range(start, new_last_year + 1))
        years = (start, new_last_year)

    new_rings_table, new_rings_raster, new_colormap = update_rings_geometries(
        rings_table=features,
        last_year=new_last_year,
        image_shape=layer.data.shape,
    )
    # The year first: whoever hears of the new features reads it
    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: new_last_year})
    # Batch the update so napari syncs the GPU once the old colormap
    # textures are released, as the rings editor does on apply
    with viewer.layers.batched_update():
        layer.data = new_rings_raster
        layer.features = new_rings_table
        layer.colormap = new_colormap
    layer.metadata["_is_dirty"] = True
    return years
