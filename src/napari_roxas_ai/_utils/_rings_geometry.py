"""
The geometry of the rings: cleaning the ring boundaries of a rings table
(``RBXY``) and rasterizing them into a rings image labelled by year.
"""

import cv2
import numpy as np
import pandas as pd

from napari_roxas_ai._settings import SettingsManager

from ._colormap_utils import make_rings_colormap

settings = SettingsManager()


# The outmost complete ring year of an undated sample
UNDATED_OUTMOST_YEAR = 9999


def rearrange_coordinates(coords: list) -> list:
    """
    Rearrange coordinates from left to right if needed.
    Args:
        coords (list): List of coordinates.
    Returns:
        list: Rearranged coordinates.
    """
    if coords is None or len(coords) < 2:
        return coords

    if coords[0][1] > coords[-1][1]:
        coords = coords[::-1]
    return coords


def outside_rings_deletion(
    rings_table: pd.DataFrame, shape: tuple
) -> pd.DataFrame:
    """
    Delete rings that are outside the rings raster.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        shape (tuple): Shape of the image (height, width).
    Returns:
        pd.DataFrame: Updated rings table with only valid rings.
    """

    # Check if any point of the ring is inside the mask
    for i, coords in rings_table["RBXY"].items():
        coords = np.array(coords)
        is_any_valid = np.any(
            (coords[:, 0] >= 0)
            & (coords[:, 0] <= shape[0])
            & (coords[:, 1] >= 0)
            & (coords[:, 1] <= shape[1])
        )
        if not is_any_valid:
            rings_table.drop(i, inplace=True)
    return rings_table


def horizontal_rings_completion(coords: list, width: int) -> list:
    """
    This function takes a list of coordinates and a width, and ensures that the
    coordinates start at (x, 0) and end at (x, width).
    This allows to have complete rings across the entire width of the image.
    Straight lines to the edges is not the best approximation, but it allows to avoid crossing rings resulting from other interpolations.
    Args:
        coords (list): List of coordinates.
        width (int): Width of the image.
    Returns:
        list: Completed coordinates.
    """
    if hasattr(coords, "tolist"):
        coords = coords.tolist()

    if not coords:
        return []

    if coords[0][1] > 0:
        coords = [[coords[0][0], 0]] + coords
    if coords[-1][1] < width:
        coords = coords + [[coords[-1][0], width]]
    return coords


def horizontal_rings_clipping(coords: list, shape: tuple) -> list:
    """
    Clip the coordinates of the rings to the image shape.
    This ensures that all ring boundary vertices stay within the image boundaries.

    Args:
        coords (list): List of coordinates (y, x).
        shape (tuple): Shape of the image (height, width).
    Returns:
        list: Clipped coordinates.
    """
    if not coords:
        return []

    coords = np.array(coords)

    # Find the indices of points that are at or beyond the left (x<=0) and right (x>=width) boundaries
    width = shape[1]
    left_points = np.where(coords[:, 1] <= 0)[0]
    right_points = np.where(coords[:, 1] >= width)[0]

    # Safety check: if no points are at or beyond boundaries, use the full range.
    # This can happen after a lasso-delete operation removes vertices near the image edges,
    # leaving only internal points. We must avoid IndexError by checking if boundary indices exist.
    start_idx = left_points[-1] if len(left_points) > 0 else 0
    end_idx = right_points[0] + 1 if len(right_points) > 0 else len(coords)

    # Slice the coordinates to only include the relevant range within the boundaries
    coords = coords[start_idx:end_idx]

    # Final safeguard: Ensure we don't operate on empty arrays and clip everything precisely to [0, shape]
    if len(coords) > 0:
        coords[:, 0] = np.clip(coords[:, 0], 0, shape[0])
        coords[:, 1] = np.clip(coords[:, 1], 0, shape[1])

    return coords.tolist()


def calculate_polygon_area(coords: list, width: int) -> int:
    """
    This function calculates the number of pixels that would be drawn
    for a polygon defined by the given coordinates using the Shoelace formula.
    Args:
        coords (list): List of coordinates.
        width (int): Width of the canvas.
    Returns:
        int: Number of pixels that would be drawn for the polygon.
    """
    if hasattr(coords, "tolist"):
        coords = coords.tolist()

    if not coords:
        return 0

    coords = np.array([[0, 0]] + coords + [[0, width]])
    x, y = coords[:, 0], coords[:, 1]
    area = 0.5 * np.abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
    return int(area)


def rasterize_rings(
    rings_table: pd.DataFrame, image_shape: tuple
) -> np.ndarray:
    """
    Rasterize the rings from the rings table into a 2D array.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        image_shape (tuple): Shape of the image (height, width).
    Returns:
        np.ndarray: Rasterized rings as a 2D array.
    """

    rings_raster = np.ones(image_shape) * settings.get(
        "rasterization.uncomplete_ring_value"
    )
    previous_boundary = np.flip(
        np.array([[0, 0], [0, image_shape[1]]]).round().astype("int32"), axis=1
    )[::-1]

    for _i, row in rings_table.iterrows():
        coords = np.flip(
            np.array(row["RBXY"]).round().astype("int32"),
            axis=1,
        )
        value = (
            row["YEAR"]
            if row["enabled"]
            else settings.get("rasterization.uncomplete_ring_value")
        )
        cv2.fillPoly(
            rings_raster, [np.vstack([previous_boundary, coords])], value
        )
        previous_boundary = coords[::-1]
    return rings_raster.astype("int32")


def update_rings_geometries(
    rings_table: pd.DataFrame, last_year: int, image_shape: tuple
) -> tuple:
    """
    Update the rings table with the new geometries and rasterize the rings.
    Args:
        rings_table (pd.DataFrame): DataFrame containing the rings data.
        last_year (int): Year of the last complete ring.
        image_shape (tuple): Shape of the image (height, width).
    Returns:
        tuple: Updated rings table, rasterized rings, and colormap.
    """
    rings_table = rings_features(rings_table, last_year, image_shape)
    return (rings_table, *rasterized(rings_table, image_shape))


def rings_features(
    rings_table: pd.DataFrame, last_year: int, image_shape: tuple
) -> pd.DataFrame:
    """
    The rings table of the boundaries (``RBXY``) of ``rings_table``: within
    the image and completed to its edges, sorted from the pith side with the
    area above each (``cells_above``), dated back from ``last_year``
    (``YEAR``), the first ring disabled (``enabled``).
    """

    # Defensive check: if table is empty or missing RBXY, ensure it has the required structure
    if rings_table is None or rings_table.empty or "RBXY" not in rings_table.columns:
        # If RBXY is missing, we can't do much, so initialize with a dummy if totally empty
        if rings_table is None or rings_table.empty:
            rings_table = pd.DataFrame(
                {"RBXY": [[[0, 0], [0, image_shape[1] - 1]]]}
            )
        else:
            # Table has some data but not RBXY? Should not happen with new workers, but just in case
            if "RBXY" not in rings_table.columns:
                rings_table["RBXY"] = [
                    [[0, 0], [0, image_shape[1] - 1]]
                ] * len(rings_table)

    # Rearrange coordinates from left to right if needed
    rings_table["RBXY"] = rings_table["RBXY"].apply(rearrange_coordinates)

    # Ensure rings are inside the image
    rings_table = outside_rings_deletion(rings_table, image_shape)

    # Ensure complete rings
    rings_table["RBXY"] = rings_table["RBXY"].apply(
        lambda x: horizontal_rings_completion(x, image_shape[1])
    )

    # Clip rings to the image dimensions
    rings_table["RBXY"] = rings_table["RBXY"].apply(
        lambda x: horizontal_rings_clipping(x, image_shape)
    )

    # Sort new rings chronologically by using the area of the polygon formed with the ring and the image top edge
    rings_table["cells_above"] = rings_table["RBXY"].apply(
        lambda x: calculate_polygon_area(x, image_shape[1])
    )
    rings_table = (
        rings_table.sort_values(by="cells_above", ascending=True)
        .reset_index(drop=True)
        .rename_axis("id")
    )

    # Remove dummy boundary (at row 0) if other boundaries exist
    if len(rings_table) > 1:
        first_ring_coords = np.asarray(rings_table.iloc[0]["RBXY"])
        # If all points in the first boundary are at row 0 (within a small tolerance)
        if np.all(first_ring_coords[:, 0] <= 1e-3):
            rings_table = (
                rings_table.iloc[1:]
                .reset_index(drop=True)
                .rename_axis("id")
            )

    rings_table["YEAR"] = [
        a + 1 for a in range(last_year - len(rings_table), last_year)
    ]

    # Disable rings (strictly enforce that ONLY the first ring is uncomplete/disabled)
    rings_table["enabled"] = True
    rings_table.loc[0, "enabled"] = False
    return rings_table


def rasterized(rings_table: pd.DataFrame, image_shape: tuple) -> tuple:
    """The rings of ``rings_table`` (see ``rings_features``) as an image
    labelled by year, and its colormap."""
    rings_raster = rasterize_rings(rings_table, image_shape)

    # Build a new colormap
    unique_rings_raster_values = np.unique(rings_raster)
    colormap = make_rings_colormap(unique_rings_raster_values)

    return rings_raster, colormap
