from pathlib import Path

import numpy as np
import pandas as pd

from napari_roxas_ai._crossdating._reference._loader import (
    ReferenceFile,
    find_crossdating_files,
)
from napari_roxas_ai._utils._metadata_keys import NO_REFERENCE_SERIES


def _write_crossdating_file(path: Path, columns: dict) -> Path:
    years = np.arange(1900, 1910)
    pd.DataFrame(columns, index=pd.Index(years, name="YEAR")).to_csv(
        path, sep="\t"
    )
    return path


def test_closest_crossdating_files_win(tmp_path):
    """A sample's own folder wins over the project root."""
    root_file = _write_crossdating_file(
        tmp_path / "root.crossdating.txt", {"A": np.ones(10)}
    )
    site = tmp_path / "site"
    site.mkdir()
    site_file = _write_crossdating_file(
        site / "site.crossdating.txt", {"B": np.ones(10)}
    )
    sample_dir = site / "sample"
    sample_dir.mkdir()

    assert find_crossdating_files(sample_dir) == [site_file]
    assert find_crossdating_files(tmp_path) == [root_file]


def test_default_series_prefers_the_stored_one(tmp_path):
    path = _write_crossdating_file(
        tmp_path / "ref.crossdating.txt",
        {"OTHER": np.ones(10), "RAL16A": np.ones(10)},
    )
    reference_file = ReferenceFile(path)

    assert (
        reference_file.default_series("RAL16A_02", stored="OTHER") == "OTHER"
    )
    # Without a usable stored series, the one matching the sample's name
    assert (
        reference_file.default_series("RAL16A_02", stored=NO_REFERENCE_SERIES)
        == "RAL16A"
    )
    assert (
        reference_file.default_series("RAL16A_02", stored="GONE") == "RAL16A"
    )
    # Without one matching either, the first
    assert reference_file.default_series("XYZ") in {"OTHER", "RAL16A"}
