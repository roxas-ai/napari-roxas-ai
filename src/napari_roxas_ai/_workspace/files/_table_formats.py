"""
The columns of the measurement tables as their files keep them (ROXAS
names, rounding, the sample name as ``ID``).
"""

import numpy as np
import pandas as pd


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

