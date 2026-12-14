from typing import TYPE_CHECKING, Optional

from napari_roxas_ai._utils._rings_geometry import update_rings_geometries

if TYPE_CHECKING:
    import napari


def shift_rings_layer_years(
    viewer: "napari.viewer.Viewer", layer: "napari.layers.Labels", offset: int
) -> Optional[tuple[int, int]]:
    """
    Shift the years of a rings layer (outmost year, table, labels) by
    `offset`, leaving it to be saved.

    Returns the new first and last ring year, or None without a ring table.
    """
    new_last_year = layer.metadata["rings_outmost_complete_year"] + offset

    years = None
    n = (
        len(layer.features)
        if getattr(layer, "features", None) is not None
        else 0
    )
    if n > 0 and "YEAR" in layer.features.columns:
        start = int(new_last_year) - n + 1
        layer.features = layer.features.copy()
        layer.features["YEAR"] = list(range(start, int(new_last_year) + 1))
        years = (start, int(new_last_year))

    layer.metadata["rings_outmost_complete_year"] = new_last_year
    new_rings_table, new_rings_raster, new_colormap = update_rings_geometries(
        rings_table=layer.features,
        last_year=new_last_year,
        image_shape=layer.data.shape,
    )
    # Batch the update so napari syncs the GPU once the old colormap
    # textures are released, as the rings editor does on apply
    with viewer.layers.batched_update():
        layer.data = new_rings_raster
        layer.features = new_rings_table
        layer.colormap = new_colormap
    layer.metadata["_is_dirty"] = True
    return years
