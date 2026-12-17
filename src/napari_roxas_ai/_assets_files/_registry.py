"""
The downloaded assets: one entry per archive (see DOWNLOAD_URL_SETTING).

Files that are updated independently of the plugin (the models) carry their
version in their name, e.g. ``linear_rings_conifers_v1.0.pt``. The code
names them without it (``linear_rings_conifers.pt``, see ``latest_match``).
A new version must run with the same code; one that does not gets another
name.

A new file only needs its name added to ``required`` here, so that
installations without it download the archive again.
"""

import json
import os
import re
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
    matches ``name.ext`` and ``name_v<version>.ext``, the version being
    digits and dots (``name_v1.0.ext``). Other names are other files, e.g.
    ``name_larch.ext``. Both are relative paths with "/" separators.
    """
    spec_dir, _, spec_name = spec.rpartition("/")
    path_dir, _, path_name = path.rpartition("/")
    stem, ext = os.path.splitext(spec_name)
    return path_dir == spec_dir and (
        path_name == spec_name
        or re.fullmatch(
            rf"{re.escape(stem)}_v\d[\d.]*{re.escape(ext)}", path_name
        )
        is not None
    )


def latest_match(spec: str, paths: Iterable[str]) -> str | None:
    """
    The one of ``paths`` that matches ``spec`` with the highest version,
    if any. Versions compare by their numbers (``v10.0`` is above ``v2.1``);
    ``spec`` itself, without version, is below any version.
    """
    found = [path for path in paths if matches(spec, path)]
    return max(found, key=lambda path: _version(spec, path), default=None)


def _version(spec: str, path: str) -> tuple[int, ...]:
    """The numbers of the version of ``path``, a match of ``spec``."""
    stem, ext = os.path.splitext(spec.rpartition("/")[2])
    name = path.rpartition("/")[2]
    if name == stem + ext:
        return ()
    version = name[len(stem) : -len(ext)]
    return tuple(int(number) for number in re.findall(r"\d+", version))


@dataclass(frozen=True)
class Asset:
    """
    An archive and where its content is installed.

    Args:
        label: Shown to the user, e.g. in the download dialog.
        archive: Name of the archive, {archive} in the download URL.
        directory: Where the archive's content is installed.
        required: Paths (relative to ``directory``, see ``latest_match``)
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
            if latest_match(spec, present) is None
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
            latest_match(spec, installed["contains"]) is not None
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

# Selected by default in the segmentation widgets and the rings editor
DEFAULT_CELLS_MODEL = "linear_cells_conifers.pt"
DEFAULT_RINGS_MODEL = "linear_rings_conifers.pt"
DEFAULT_DECAY_MODEL = "linear_decay_conifers.pt"

CELLS_MODELS = Asset(
    label="Cell models",
    archive="cells_models",
    directory=SEGMENTATION_MODELS_PATH / "_cells",
    required=(DEFAULT_CELLS_MODEL,),
)

RINGS_MODELS = Asset(
    label="Ring models",
    archive="rings_models",
    directory=SEGMENTATION_MODELS_PATH / "_rings",
    # The segmentation and the rings editor's rerun use the same models
    required=(
        "linear_rings_angiosperms.pt",
        DEFAULT_RINGS_MODEL,
    ),
)

# The "use decay analysis" option of the cells segmentation
DECAY_MODELS = Asset(
    label="Decay models",
    archive="decay_models",
    directory=SEGMENTATION_MODELS_PATH / "_decay",
    required=(DEFAULT_DECAY_MODEL,),
)

SAMPLE_DATA = Asset(
    label="Sample data",
    archive="sample_data",
    directory=PACKAGE_PATH / "_sample_data" / "sample_data",
    # Today's names (see _workspace.file_names, not imported: it loads the
    # workspace; test_sample_data checks they match)
    required=(
        *(
            f"conifer_sample/conifer_sample{suffix}"
            for suffix in (
                ".rxs.jpg",
                ".cells.png",
                ".cells_data.csv",
                ".rings.svg",
                ".rings_data.csv",
                ".cwt.json",
                ".metadata.json",
                ".annotated.jpg",
                ".xdated_series.jpg",
            )
        ),
        # The crossdating series the sample is dated against
        "conifer_sample/conifer_series.xdating.txt",
    ),
)

ALL_ASSETS = (CELLS_MODELS, RINGS_MODELS, DECAY_MODELS, SAMPLE_DATA)
