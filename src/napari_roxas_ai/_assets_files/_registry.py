"""
The downloaded assets: one entry per archive (see DOWNLOAD_URL_SETTING).

Files that are updated independently of the plugin (the models) carry their
version in their name, e.g. ``linear_rings_model.v2.pth``. The code names
them without it (``linear_rings_model.pth``, see ``matches``). A new version
must run with the same code; one that does not gets another name.

A new file only needs its name added to ``required`` here, so that
installations without it download the archive again.
"""

import json
import os
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

PACKAGE_PATH = Path(__file__).parent.parent.absolute()

# The archive a directory was last filled from: its source (ETag or URL)
# and the files it contains
ASSET_ID_FILE = ".asset_id"


def matches(spec: str, path: str) -> bool:
    """
    Whether the file ``path`` is ``spec`` or a version of it: ``name.ext``
    matches ``name.ext`` and ``name.<anything>.ext``. Both are relative
    paths with "/" separators.
    """
    spec_dir, _, spec_name = spec.rpartition("/")
    path_dir, _, path_name = path.rpartition("/")
    stem, ext = os.path.splitext(spec_name)
    return path_dir == spec_dir and (
        path_name == spec_name
        or (path_name.startswith(f"{stem}.") and path_name.endswith(ext))
    )


def first_match(spec: str, paths: Iterable[str]) -> str | None:
    """The first of ``paths`` that matches ``spec``, if any."""
    return next((path for path in paths if matches(spec, path)), None)


@dataclass(frozen=True)
class Asset:
    """
    An archive and where its content is installed.

    Args:
        label: Shown to the user, e.g. in the download dialog.
        archive: Name of the archive, {archive} in the download URL.
        directory: Where the archive's content is installed.
        required: Paths (relative to ``directory``, see ``matches``)
            that must be present.
    """

    label: str
    archive: str
    directory: Path
    required: tuple[str, ...]

    def missing(self) -> list[str]:
        """The required files that are not present."""
        present = self._present()
        return [
            spec
            for spec in self.required
            if first_match(spec, present) is None
        ]

    def is_available(self) -> bool:
        return not self.missing()

    def installed_contents(self) -> list[str]:
        """The files of the archive installed last, [] if unknown."""
        installed = self._installed()
        return list(installed["contains"]) if installed else []

    def archive_installed(self, source: str) -> bool:
        """
        Whether the archive from ``source`` is installed and as complete as
        it can be: the missing files are not in it either, so downloading it
        again won't help. False if a missing file is in it, e.g. deleted
        after the install.
        """
        installed = self._installed()
        if installed is None or installed["source"] != source:
            return False
        return not any(
            first_match(spec, installed["contains"]) is not None
            for spec in self.missing()
        )

    def _present(self) -> list[str]:
        """The files in ``directory``, relative to it."""
        if not self.directory.is_dir():
            return []
        return [
            path.relative_to(self.directory).as_posix()
            for path in self.directory.rglob("*")
            if path.is_file()
        ]

    def _installed(self) -> dict | None:
        """The content of ASSET_ID_FILE, None if missing or unreadable."""
        try:
            installed = json.loads(
                (self.directory / ASSET_ID_FILE).read_text()
            )
            if isinstance(installed["source"], str) and isinstance(
                installed["contains"], list
            ):
                return installed
        except (OSError, ValueError, KeyError, TypeError):
            pass
        # Not installed yet, or by an older version of the plugin
        return None


SEGMENTATION_MODELS_PATH = PACKAGE_PATH / "_segmentation" / "_models"

CELLS_MODELS = Asset(
    label="Cell models",
    archive="cells_models",
    directory=SEGMENTATION_MODELS_PATH / "_cells",
    required=("linear_cells_model.pth",),
)

RINGS_MODELS = Asset(
    label="Ring models",
    archive="rings_models",
    directory=SEGMENTATION_MODELS_PATH / "_rings",
    # The segmentation model and the rings editor's rerun model
    required=(
        "linear_rings_model.pth",
        "linear_rings_model_iterative.pt",
    ),
)

SAMPLE_DATA = Asset(
    label="Sample data",
    archive="sample_data",
    directory=PACKAGE_PATH / "_sample_data" / "sample_data",
    required=tuple(
        f"conifer_sample/conifer_sample.{suffix}"
        for suffix in (
            "scan.jpg",
            "cells.png",
            "cells_table.txt",
            "rings.tif",
            "rings_table.txt",
            "metadata.json",
        )
    ),
)

ALL_ASSETS = (CELLS_MODELS, RINGS_MODELS, SAMPLE_DATA)
