from pathlib import Path
from typing import Optional, Union

import pandas as pd
from rapidfuzz.distance import Levenshtein

from napari_roxas_ai._reader._crossdating_reader import read_crossdating_file
from napari_roxas_ai._settings import SettingsManager
from napari_roxas_ai._utils._metadata_keys import NO_REFERENCE_SERIES

from .._analysis._series import build_crossdating_plot_df

settings = SettingsManager()


def simplify_string(string: str) -> str:
    """The letters and digits of a string, lowercased."""
    return "".join(
        character for character in string if character.isalnum()
    ).lower()


def name_distance(sample_name: str, series_name: str) -> float:
    """
    How far a series name is from a sample name: the edits turning one into
    the other (letters and digits only, case ignored), each weighing less the
    further along the sample name it is. Names go from coarse to specific, so
    a typo at the end matters less than one at the start.
    """
    sample = simplify_string(sample_name)
    series = simplify_string(series_name)
    return sum(
        1 - edit.dest_pos / (len(sample) + 1)
        for edit in Levenshtein.editops(series, sample)
    )


def find_crossdating_files(start_dir: Union[str, Path]) -> list[Path]:
    """
    The crossdating files of the closest directory having any: `start_dir` or
    one of its parents.
    """
    pattern = f"*{''.join(settings.get('file_extensions.crossdating_file_extension'))}"
    current_path = Path(start_dir)
    while True:
        files = sorted(current_path.glob(pattern))
        if files or current_path == current_path.parent:
            return files
        current_path = current_path.parent


def sample_directory(
    metadata: dict, layer_name: str, project_dir: Optional[str]
) -> Path:
    """
    Directory of a sample, resolved against its layer file's directory, else
    the project directory.
    """
    stem = Path(metadata.get("sample_stem_path", layer_name))

    base_dir = None
    layer_file = metadata.get("path")
    if isinstance(layer_file, str) and layer_file:
        base_dir = Path(layer_file).parent
    if base_dir is None and isinstance(project_dir, str) and project_dir:
        base_dir = Path(project_dir)

    if base_dir is not None and not stem.is_absolute():
        stem = base_dir / stem

    if stem.parent != Path("."):
        return stem.parent
    return base_dir or Path.cwd()


class ReferenceFile:
    """The reference series of a crossdating file by year, plus their "average"."""

    def __init__(self, path: Union[str, Path]) -> None:
        self.path = Path(path)
        self.table: pd.DataFrame = read_crossdating_file(str(self.path))
        self.table["average"] = self.table.mean(axis=1, skipna=True)

    @property
    def series_names(self) -> list[str]:
        """The reference series, longest name first."""
        return sorted(
            self.table.drop("average", axis=1).columns,
            key=len,
            reverse=True,
        )

    def matching_series(self, sample_name: str) -> list[str]:
        """The series whose name is part of the sample's name, longest first."""
        sample = simplify_string(sample_name)
        return [
            name
            for name in self.series_names
            if simplify_string(name) in sample
        ]

    def series_names_for(self, sample_name: str) -> list[str]:
        """
        All series: those matching the sample's name first, then the others
        by how close their name is to it (name_distance).
        """
        matching = self.matching_series(sample_name)
        others = [name for name in self.series_names if name not in matching]
        return matching + sorted(
            others, key=lambda name: name_distance(sample_name, name)
        )

    def default_series(
        self,
        sample_name: str,
        stored: Optional[str] = None,
        names: Optional[list[str]] = None,
    ) -> Optional[str]:
        """
        The series to compare a sample with: the one stored for it, else the
        first matching its name, else the one with the closest name. `names`:
        series_names_for(sample_name), if already known.
        """
        if (
            isinstance(stored, str)
            and stored != NO_REFERENCE_SERIES
            and stored in self.series_names
        ):
            return stored
        if names is None:
            names = self.series_names_for(sample_name)
        return names[0] if names else None

    def plot_df(
        self, series_name: str, width_series: pd.Series
    ) -> pd.DataFrame:
        """The series, the average and the sample's widths in one table."""
        return build_crossdating_plot_df(self.table, series_name, width_series)
