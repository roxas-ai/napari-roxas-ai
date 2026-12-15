"""
The files of a sample's cells and rings, written from their data.
"""

from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

from napari_roxas_ai._utils._rings_svg import write_rings_svg
from napari_roxas_ai._workspace.paths import SamplePaths


def save_image(path: str, image: np.ndarray, rescale: bool = False) -> str:
    """
    Save the image to a file.

    Parameters
    ----------
    path : str
        The path to save the image to.
    image : np.ndarray
        The image to save.

    Returns
    -------
    str
        The path to the saved image.
    """
    # Rescale the image to 0-255 uint8 if required
    if rescale:
        if image.size == 0:
            image = np.zeros_like(image, dtype=np.uint8)
        else:
            min_val = np.min(image)
            max_val = np.max(image)
            if min_val == max_val:
                image = np.zeros_like(image, dtype=np.uint8)
            elif min_val == 0 and max_val == 1:
                image = (image.astype(np.uint8)) * 255
            elif min_val == 0 and max_val == 255 and image.dtype == np.uint8:
                pass
            else:
                image = (
                    (image - min_val) / (max_val - min_val) * 255
                ).astype(np.uint8)

    # Create a PIL Image from the numpy array
    pil_image = Image.fromarray(image)

    # Save the image to the specified path
    pil_image.save(path, compression="tiff_deflate")

    return path


def rename_column(df: pd.DataFrame, old_name: str, roxas_name: str):
    if old_name in df.columns:
        df.rename(columns={old_name: roxas_name}, inplace=True)

def format_rings_output_table(df: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    """
    Standardize ROXAS-AI rings output table
    """

    df = df.copy()

    # Remove internal numeric id if present
    df = df.reset_index(drop=True)
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    if "ID" in df.columns:
        df["ID"] = sample_name
    else:
        df.insert(0, "ID", sample_name)

    if "MRW" in df.columns and "ring_angle_width" in df.columns:
        df = df.drop(columns=["ring_angle_width"])
    elif "MRW" not in df.columns and "ring_angle_width" in df.columns:
        df = df.rename(columns={"ring_angle_width": "MRW"})

    columns_order = [
        "ID",
        "YEAR",
        "RA",
        "MRW",
        "CNO",
        "CD",
        "CTA",
        "RCTA",
        "MLA",
        "MINLA",
        "MAXLA",
        "KH",
        "KS",
        "RVGI",
        "RVSF",
        "RGSGV",
        "AOIAR",
        "RAOIAR",
        "CWTPI",
        "CWTBA",
        "CWTLE",
        "CWTRI",
        "CWTTAN",
        "CWTRAD",
        "CWTALL",
        "RTSR",
        "CTSR",
        "DHW",
        "DHM",
        "DRAD",
        "DTAN",
        "TB2",
        "CWA",
        "RWD",
    ]

    # Keep only those that actually exist in df
    columns_order_existing = [c for c in columns_order if c in df.columns]

    # All columns not listed are appended at the end
    # other_cols = [c for c in df.columns if c not in columns_order_existing]
    # df = df[columns_order_existing + other_cols]

    df = df[columns_order_existing]

    # round columns with column name and number of decimals
    df = (df
          .pipe(round_column, "MRW", 0, integer=True)
          .pipe(round_column, "RA", 3)
          .pipe(round_column, "CD", 2)
          .pipe(round_column, "CTA", 3)
          .pipe(round_column, "RCTA", 2)
          .pipe(round_column, "MLA", 2)
          .pipe(round_column, "MINLA", 2)
          .pipe(round_column, "MAXLA", 2)
          .pipe(round_column_sci, "KH", 3)  # round KH using a scientific notation format
          .pipe(round_column_sci, "KS", 3)  # round KS using a scientific notation format
          .pipe(round_column, "CWTPI", 2)
          .pipe(round_column, "CWTBA", 2)
          .pipe(round_column, "CWTLE", 2)
          .pipe(round_column, "CWTRI", 2)
          .pipe(round_column, "CWTTAN", 2)
          .pipe(round_column, "CWTRAD", 2)
          .pipe(round_column, "CWTALL", 2)
          .pipe(round_column, "RTSR", 3)
          .pipe(round_column, "CTSR", 3)
          .pipe(round_column, "DHW", 2)
          .pipe(round_column, "DHM", 2)
          .pipe(round_column, "DRAD", 2)
          .pipe(round_column, "DTAN", 2)
          .pipe(round_column, "TB2", 4)
          .pipe(round_column, "CWA", 2)
          .pipe(round_column, "RWD", 3)
          )

    return df

def format_cells_output_table(df: pd.DataFrame, sample_name: str) -> pd.DataFrame:
    """
    Standardize ROXAS-AI cells output table
    """

    df = df.copy()
    # Reset index so CID is stable and no index leaks into CSV
    df = df.reset_index(drop=True)

    # Remove internal numeric id if present
    if "id" in df.columns:
        df = df.drop(columns=["id"])

    # Remove centroid column if present
    if "centroid" in df.columns:
        df = df.drop(columns=["centroid"])

    # Insert ID and CID
    if "ID" in df.columns:
        df["ID"] = sample_name
    else:
        df.insert(0, "ID", sample_name)
    if "CID" not in df.columns:
        df.insert(1, "CID", range(1, len(df) + 1))

    rename_column(df, "lumen_area", "LA")
    rename_column(df, "top_angled_dist", "RADDISTR")
    rename_column(df, "CWT_pith", "CWTPI")
    rename_column(df, "CWT_bark", "CWTBA")
    rename_column(df, "CWT_left", "CWTLE")
    rename_column(df, "CWT_right", "CWTRI")
    rename_column(df, "lumen_diam_rad", "DRAD")
    rename_column(df, "lumen_diam_tang", "DTAN")

    columns_order = [
        "ID",
        "CID",
        "YEAR",
        "LA",
        "XPIX",
        "YPIX",
        "RADDISTR",
        "RRADDISTR",
        "NBRNO",
        "NBRID",
        "ASP",
        "MAJAX",
        "KH",
        "AOI",
        "CWTPI",
        "CWTBA",
        "CWTLE",
        "CWTRI",
        "CWTTAN",
        "CWTRAD",
        "CWTALL",
        "RTSR",
        "CTSR",
        "DH",
        "DRAD",
        "DTAN",
        "TB2",
        "CWA",
        "RWD"
    ]

    # Keep only those that actually exist in df
    columns_order_existing = [c for c in columns_order if c in df.columns]

    # All columns not listed are appended at the end
    # other_cols = [c for c in df.columns if c not in columns_order_existing]

    df = df[columns_order_existing]

    df = (df
          .pipe(round_column, "LA", 1)
          .pipe(round_column, "RADDISTR", 1)
          .pipe(round_column, "RRADDISTR", 2)
          .pipe(round_column, "ASP", 2)
          .pipe(round_column, "MAJAX", 2)
          .pipe(round_column_sci, "KH", 3)  # round KH using a scientific notation format
          .pipe(round_column, "CWTPI", 2)
          .pipe(round_column, "CWTBA", 2)
          .pipe(round_column, "CWTLE", 2)
          .pipe(round_column, "CWTRI", 2)
          .pipe(round_column, "CWTTAN", 2)
          .pipe(round_column, "CWTRAD", 2)
          .pipe(round_column, "CWTALL", 2)
          .pipe(round_column, "RTSR", 3)
          .pipe(round_column, "CTSR", 3)
          .pipe(round_column, "DH", 2)
          .pipe(round_column, "DRAD", 2)
          .pipe(round_column, "DTAN", 2)
          .pipe(round_column, "TB2", 4)
          .pipe(round_column, "CWA", 0, integer=True)
          .pipe(round_column, "RWD", 3)
          )

    return df

def round_column(df, col, decimals, integer=False):
    if col in df.columns:
        df[col] = pd.to_numeric(df[col], errors="coerce").round(decimals)
        if integer:
            df[col] = df[col].astype("Int64")
    return df

def round_column_sci(df, col, decimals):
    if col in df.columns:
        df[col] = (
            pd.to_numeric(df[col], errors="coerce")
            .apply(lambda x: f"{x:.{decimals}E}" if pd.notna(x) else np.nan)
        )
    return df


def _table_bytes(table: pd.DataFrame) -> bytes:
    return table.to_csv(sep=";", index=False).encode("utf-8-sig")


def cells_table_bytes(features: pd.DataFrame, sample_name: str) -> bytes:
    """What ``write_cells_table`` writes, byte for byte."""
    return _table_bytes(format_cells_output_table(features, sample_name))


def rings_table_bytes(features: pd.DataFrame, sample_name: str) -> bytes:
    """What ``write_rings_table`` writes, byte for byte."""
    return _table_bytes(format_rings_output_table(features, sample_name))


def write_cells(paths: SamplePaths, data: np.ndarray) -> list[Path]:
    """Write the cells image. Returns the files written."""
    save_image(str(paths.cells), data, rescale=True)
    return [paths.cells]


def write_cells_table(paths: SamplePaths, features: pd.DataFrame) -> Path:
    """Write the cells measurements to the cells table (only measuring
    writes it). Returns the file written."""
    paths.cells_table.write_bytes(cells_table_bytes(features, paths.name))
    return paths.cells_table


def write_rings(
    paths: SamplePaths, features: pd.DataFrame, image_shape: tuple[int, int]
) -> list[Path]:
    """
    Write the ring boundaries of ``features`` (``RBXY``) to the rings file,
    an SVG of ``image_shape`` over the scan. Returns the files written
    (none without boundaries).
    """
    if features.empty or "RBXY" not in features.columns:
        return []
    return [
        write_rings_svg(
            paths.rings,
            features["RBXY"].tolist(),
            image_shape,
            scan=paths.scan,
        )
    ]


def write_rings_table(paths: SamplePaths, features: pd.DataFrame) -> Path:
    """Write the rings measurements to the rings table (only measuring
    writes it). Returns the file written."""
    paths.rings_table.write_bytes(rings_table_bytes(features, paths.name))
    return paths.rings_table
