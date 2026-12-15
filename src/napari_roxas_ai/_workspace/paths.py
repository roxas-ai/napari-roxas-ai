"""
``SamplePaths``: the files of a sample, from its stem.

The stem is the sample's path without suffix, relative to the project
directory (``"site/tree_01"`` for ``<project>/site/tree_01.scan.jpg``).
"""

import glob
from dataclasses import dataclass
from pathlib import Path, PurePath

from napari_roxas_ai._settings import SettingsManager

from .file_names import IMAGE_EXTENSIONS, SCAN_SUFFIX, Suffix


def _project_directory() -> Path | None:
    project = SettingsManager().get("project_directory")
    return Path(project) if project else None


def _scan_stem(name: str) -> str | None:
    """The stem of a scan file name ("tree.scan.JPG" -> "tree"), None if it
    is no scan."""
    base, dot, extension = name.rpartition(".")
    if (
        dot
        and base.endswith(SCAN_SUFFIX)
        and f".{extension.lower()}" in IMAGE_EXTENSIONS
    ):
        return base[: -len(SCAN_SUFFIX)]
    return None


@dataclass(frozen=True)
class SamplePaths:
    """The files of the sample ``stem`` (see the module docstring)."""

    stem: str

    def __post_init__(self):
        # Posix separators
        object.__setattr__(self, "stem", PurePath(self.stem).as_posix())

    @classmethod
    def of_file(cls, path: str | Path) -> "SamplePaths":
        """The sample a file belongs to (any of its files); ``ValueError``
        for a file that is none."""
        path = Path(path)
        name = _scan_stem(path.name)
        if name is None:
            suffix = next(
                (s for s in Suffix if path.name.endswith(s.value)), None
            )
            if suffix is None:
                raise ValueError(f"{path} is no sample file")
            name = path.name[: -len(suffix.value)]
        base = path.parent / name

        project = _project_directory()
        if project is not None:
            try:
                return cls(
                    base.resolve().relative_to(project.resolve()).as_posix()
                )
            except ValueError:
                pass  # Outside the project: the full path is the stem
        return cls(base.as_posix())

    @property
    def base(self) -> Path:
        """The stem as an absolute path (in the project, when it is
        relative)."""
        stem = Path(self.stem)
        project = _project_directory()
        if stem.is_absolute() or project is None:
            return stem
        return project / stem

    @property
    def name(self) -> str:
        """The file name part of the stem (e.g. "tree_01")."""
        return PurePath(self.stem).name

    def _with(self, suffix: Suffix) -> Path:
        base = self.base
        return base.with_name(base.name + suffix.value)

    @property
    def scan(self) -> Path | None:
        """The scan image, whatever its image extension; None if there is
        none."""
        base = self.base
        pattern = glob.escape(str(base.with_name(base.name + SCAN_SUFFIX))) + ".*"
        found = sorted(
            Path(file)
            for file in glob.glob(pattern)
            if _scan_stem(Path(file).name) == base.name
        )
        return found[0] if found else None

    @property
    def metadata(self) -> Path:
        return self._with(Suffix.METADATA)

    @property
    def cells(self) -> Path:
        return self._with(Suffix.CELLS)

    @property
    def cells_table(self) -> Path:
        return self._with(Suffix.CELLS_TABLE)

    @property
    def rings(self) -> Path:
        return self._with(Suffix.RINGS)

    @property
    def rings_table(self) -> Path:
        return self._with(Suffix.RINGS_TABLE)

    @property
    def cwt(self) -> Path:
        return self._with(Suffix.CWT)

    @property
    def annotated_image(self) -> Path:
        return self._with(Suffix.ANNOTATED_IMAGE)

    @property
    def reference_plot(self) -> Path:
        return self._with(Suffix.REFERENCE_PLOT)
