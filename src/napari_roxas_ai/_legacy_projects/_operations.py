"""
Converting the samples of a project made by an older version.

Older versions kept a sample's files differently:

- the rings as a raster (``<stem>.rings.tif``), their boundaries (``RBXY``)
  in the rings table, or in a still older tab-separated
  ``<stem>.rings_table.txt`` (``boundary_coordinates``, ``ring_year``);
- metadata keys under older names (``sample_scale``, ``sample_geometry``),
  and the sample's path (``sample_stem_path``);
- no records of what each file was made from (``built_from``) or holds
  (``written``);
- files under names the user could change (the old ``file_extensions``
  setting).

A sample is converted to today's files: its boundaries go to
``<stem>.rings.svg``, the rings table keeps its measurements only, the keys
get today's names and the records are written, vouching that the files
belong together (as an older version made them). No backup is made: the
user is asked to back up their work. A sample that fails is put back as it
was (its originals are kept in memory while it converts). A sample is old when its metadata
file lacks the stamp of a current version (``is_current``); converting it
stamps it, whatever else it had to change.
"""

from __future__ import annotations

import ast
import glob
import json
import os
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field, fields
from pathlib import Path

import pandas as pd
from PIL import Image

from napari_roxas_ai._jobs import Message, Progress
from napari_roxas_ai._utils._rings_geometry import (
    UNDATED_OUTMOST_YEAR,
    rings_features,
)
from napari_roxas_ai._workspace import (
    CELLS,
    METADATA,
    RINGS,
    RINGS_TABLE,
    Key,
    Rings,
    SampleMetadata,
    SamplePaths,
    files,
    record_files,
)
from napari_roxas_ai._workspace.file_names import (
    CROSSDATING,
    IMAGE_EXTENSIONS,
    SCAN_SUFFIX,
    Suffix,
)

# Disable DecompressionBomb warnings for large scans (only their size is read)
Image.MAX_IMAGE_PIXELS = None

# Metadata keys older versions wrote under another name
RENAMED_KEYS = {
    "sample_scale": Key.SPATIAL_RESOLUTION.value,
    "sample_geometry": Key.MEAS_GEOMETRY.value,
}
# Metadata keys older versions wrote that are no longer kept
DROPPED_KEYS = ("sample_stem_path",)
# Rings table columns older versions wrote under another name
RENAMED_COLUMNS = {
    "boundary_coordinates": "RBXY",
    "ring_year": "YEAR",
    "ring_angle_width": "MRW",
}
# Rings table columns holding the rings' geometry, kept by the rings file now
GEOMETRY_COLUMNS = ("RBXY", "cells_above", "enabled")
# The files made from others: without records an older version made them
# (the drawn ones too: as they are, they show the files they were drawn from)
RECORDED = (
    CELLS,
    RINGS,
    files.CELLS_TABLE,
    files.CWT,
    RINGS_TABLE,
    files.ANNOTATED_IMAGE,
    files.REFERENCE_PLOT,
)

# Name of older versions that wasn't configurable (see LegacyNames)
OLD_CROSSDATING = ".crossdating.txt"
# The first version stamping its metadata files (``Key.FILES_VERSION``)
FIRST_CURRENT_VERSION = (0, 2, 3)
# Samples converted at once (each holds its decoded scan and cells)
MAX_PARALLEL_SAMPLES = 4


@dataclass(frozen=True)
class LegacyNames:
    """What older versions appended to a sample's stem to name its files
    (changeable there: the ``file_extensions`` setting). The scan is
    ``<stem><scan>.<image extension>``."""

    # The defaults of older versions (not today's names: they may differ)
    scan: str = ".scan"
    metadata: str = ".metadata.json"
    cells: str = ".cells.png"
    cells_table: str = ".cells_table.csv"
    rings: str = ".rings.tif"
    rings_table: str = ".rings_table.csv"
    cwt: str = ".cwt.json"
    annotated: str = "_annotated.jpg"
    reference_plot: str = "_ReferenceSeries.jpg"

    @property
    def renamed(self) -> dict[str, str]:
        """Today's suffix of each file named otherwise (by field name)."""
        today = {
            "metadata": Suffix.METADATA.value,
            "cells": Suffix.CELLS.value,
            "cells_table": Suffix.CELLS_TABLE.value,
            "rings_table": Suffix.RINGS_TABLE.value,
            "cwt": Suffix.CWT.value,
            "annotated": Suffix.ANNOTATED_IMAGE.value,
            "reference_plot": Suffix.REFERENCE_PLOT.value,
        }
        return {
            name: suffix
            for name, suffix in today.items()
            if getattr(self, name) != suffix
        }

    @property
    def labels(self) -> dict[str, str]:
        """Each field's file, for the user."""
        return {
            "scan": "Scan (before the image extension)",
            "metadata": "Metadata",
            "cells": "Cells",
            "cells_table": "Cells table",
            "rings": "Rings image",
            "rings_table": "Rings table",
            "cwt": "CWT circles",
            "annotated": "Annotated image",
            "reference_plot": "Reference plot",
        }

    def as_dict(self) -> dict[str, str]:
        return {f.name: getattr(self, f.name) for f in fields(self)}


@dataclass(frozen=True)
class ConversionResult:
    # The samples converted, each with what was done
    converted: list[tuple[str, list[str]]]
    # The samples that failed, each with why
    failed: list[tuple[str, str]]
    # The project's files renamed (crossdating files)
    project_files: list[str] = field(default_factory=list)


class Backup:
    """The originals of one sample's files while it converts (in memory),
    to put it back as it was if converting it fails (``restore``)."""

    def __init__(self):
        # Undone in reverse: (path, its original bytes) or (old, new) for a
        # rename
        self._log: list[tuple[Path, bytes | Path]] = []
        self._kept: set[Path] = set()

    def copy(self, path: Path) -> None:
        """Keep the original of a file about to be rewritten (its first)."""
        if path not in self._kept:
            self._kept.add(path)
            self._log.append((path, path.read_bytes()))

    def move(self, path: Path) -> None:
        """Remove a file no longer kept."""
        self.copy(path)
        path.unlink()

    def rename(self, old: Path, new: Path) -> None:
        old.rename(new)
        self._log.append((old, new))

    def restore(self) -> None:
        """Put back the files as they were."""
        for path, original in reversed(self._log):
            if isinstance(original, Path):
                original.rename(path)
            else:
                path.write_bytes(original)
        self._log.clear()
        self._kept.clear()


# -- Finding the samples to convert --


def _with(base: Path, suffix: str) -> Path:
    return base.with_name(base.name + suffix)


def _scans(base: Path, scan_suffix: str) -> list[Path]:
    """The scan images of the sample ``base`` named with ``scan_suffix``."""
    prefix = base.name + scan_suffix
    if not base.parent.is_dir():
        return []
    return sorted(
        path
        for path in base.parent.iterdir()
        if path.name.startswith(prefix)
        and path.name[len(prefix):].lower() in IMAGE_EXTENSIONS
    )


def _txt_table(base: Path, names: LegacyNames) -> Path:
    """The still older tab-separated rings table."""
    return _with(base, names.rings_table).with_suffix(".txt")


def _raw_metadata(path: Path) -> dict:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8-sig"))


def _has_geometry(table: Path) -> bool:
    """Whether a rings table holds the boundaries (its header only)."""
    if not table.exists():
        return False
    with table.open(encoding="utf-8-sig") as file:
        header = file.readline()
    return any(name in header for name in ("RBXY", "boundary_coordinates"))


def sample_bases(directory: Path, names: LegacyNames) -> list[Path]:
    """The samples of the project: each metadata file's stem (absolute)."""
    directory = Path(directory)
    if not directory.is_dir():
        return []
    suffix = names.metadata
    return sorted(
        path.with_name(path.name[: -len(suffix)])
        for path in directory.rglob(f"*{suffix}")
    )


def _version(text) -> tuple[int, ...] | None:
    try:
        return tuple(int(part) for part in str(text).split("."))
    except ValueError:
        return None


def is_current(metadata: dict) -> bool:
    """Whether a metadata file was written by a version with today's files
    (stamped ``files_version``, see ``Key.FILES_VERSION``)."""
    version = _version(metadata.get(Key.FILES_VERSION.value, ""))
    return version is not None and version >= FIRST_CURRENT_VERSION


def samples_to_convert(directory, names: LegacyNames) -> list[Path]:
    """The samples of the project written by an older version: without the
    stamp of a current one (see ``is_current``). Their stems, absolute."""
    return [
        base
        for base in sample_bases(Path(directory), names)
        if not is_current(_raw_metadata(_with(base, names.metadata)))
    ]


# -- Converting a sample --


def _read_rings_table(path: Path) -> pd.DataFrame:
    """A rings table as older versions wrote it: ``;``-separated, else
    tab-separated; older column names renamed."""
    converters = {
        "RBXY": ast.literal_eval,
        "boundary_coordinates": ast.literal_eval,
    }
    table = None
    for separator in (";", "\t"):
        table = pd.read_csv(
            path,
            sep=separator,
            encoding="utf-8-sig",
            converters=converters,
        )
        if not set(table.columns).isdisjoint({"RBXY", "boundary_coordinates"}):
            break
    renamed = {
        old: new
        for old, new in RENAMED_COLUMNS.items()
        if old in table.columns and new not in table.columns
    }
    return table.rename(columns=renamed)


def _image_shape(base: Path, rings_image: Path) -> tuple[int, int]:
    """The size of the sample's image (height, width), from the header of
    its scan, else of its rings image."""
    for path in [*_scans(base, SCAN_SUFFIX), rings_image]:
        if path.exists():
            with Image.open(path) as image:
                width, height = image.size
            return height, width
    raise ValueError("no scan or rings image to take the image size from")


def _rename_files(base: Path, names: LegacyNames, backup: Backup) -> list[str]:
    """Give the files named otherwise today's names."""
    done = []
    renames = [
        (_with(base, getattr(names, name)), _with(base, suffix))
        for name, suffix in names.renamed.items()
    ]
    if names.scan != SCAN_SUFFIX:
        prefix = base.name + names.scan
        renames += [
            (scan, _with(base, SCAN_SUFFIX + scan.name[len(prefix):]))
            for scan in _scans(base, names.scan)
        ]
    for old, new in renames:
        if not old.exists():
            continue
        if new.exists():
            raise ValueError(f"both {old.name} and {new.name} exist")
        backup.rename(old, new)
        done.append(f"{old.name} → {new.name}")
    return done


def _convert_metadata(paths: SamplePaths, backup: Backup) -> list[str]:
    """Today's key names; the sample's path is no longer kept."""
    raw = _raw_metadata(paths.metadata)
    done = []
    converted = {}
    for key, value in raw.items():
        if key in DROPPED_KEYS:
            done.append(f"{key} dropped")
            continue
        new = RENAMED_KEYS.get(key, key)
        if new != key:
            if new in raw:
                done.append(f"{key} dropped ({new} kept)")
                continue
            done.append(f"{key} → {new}")
        converted[new] = value
    if done:
        backup.copy(paths.metadata)
        METADATA.write(paths, SampleMetadata.from_json(converted))
    return done


def _convert_rings(
    base: Path, paths: SamplePaths, names: LegacyNames, backup: Backup
) -> list[str]:
    """The boundaries to the rings file, the measurements to the rings
    table; the rings image goes."""
    rings_image = _with(base, names.rings)
    txt = _txt_table(base, names)
    table_path = paths.rings_table
    if not _has_geometry(table_path) and txt.exists():
        table_path = txt
    done = []
    if _has_geometry(table_path):
        table = _read_rings_table(table_path)
        if "RBXY" not in table.columns:
            raise ValueError(f"{table_path.name} has no ring boundaries")
        shape = _image_shape(base, rings_image)
        # Normalized, as every rings file is kept
        year = _raw_metadata(paths.metadata).get(
            Key.RINGS_OUTMOST_COMPLETE_YEAR.value
        )
        features = rings_features(
            table[["RBXY"]],
            UNDATED_OUTMOST_YEAR if year is None else int(year),
            shape,
        )
        RINGS.write(paths, Rings.of(features, shape))
        done.append("ring boundaries → rings.svg")

        measured = table.drop(
            columns=[c for c in GEOMETRY_COLUMNS if c in table.columns]
        )
        formatted = RINGS_TABLE.format(measured, paths.name)
        has_measurements = bool(set(formatted.columns) - {"ID", "YEAR"})
        if table_path == paths.rings_table:
            backup.copy(table_path)
        else:
            backup.move(table_path)
        if has_measurements:
            RINGS_TABLE.write(paths, formatted)
            done.append("rings table: measurements only")
        elif paths.rings_table.exists():
            backup.move(paths.rings_table)
            done.append("rings table removed (no measurements)")
    if rings_image.exists():
        if not done:
            raise ValueError(
                f"{rings_image.name} has no ring boundaries in a rings table"
            )
        backup.move(rings_image)
        done.append(f"{rings_image.name} removed")
    return done


def _record(paths: SamplePaths) -> list[str]:
    """Record what each file was made from (and each data file holds):
    vouching that the files an older version made belong together."""
    recorded = record_files(paths, RECORDED)
    return [f"records ({', '.join(recorded)})"] if recorded else []


def _old_reference_plot(
    base: Path, paths: SamplePaths, names: LegacyNames, backup: Backup
):
    """A reference plot an older version named after the sample name, under
    today's name (one named after the stem is renamed with the other files;
    if both exist, this one is backed up)."""
    name = _raw_metadata(paths.metadata).get(Key.SAMPLE_NAME.value)
    if not isinstance(name, str) or name == paths.name:
        return []
    old = base.with_name(f"{name}{names.reference_plot}")
    if not old.exists() or old == paths.reference_plot:
        return []
    if paths.reference_plot.exists():
        backup.move(old)
        return [f"{old.name} removed"]
    backup.rename(old, paths.reference_plot)
    return [f"{old.name} → {paths.reference_plot.name}"]


def _rename_crossdating_files(directory: Path) -> list[str]:
    """The project's crossdating files under today's name."""
    done = []
    if OLD_CROSSDATING == CROSSDATING:
        return done
    for old in sorted(directory.rglob(f"*{OLD_CROSSDATING}")):
        new = old.with_name(old.name[: -len(OLD_CROSSDATING)] + CROSSDATING)
        if new.exists():
            continue
        old.rename(new)
        done.append(f"{old.relative_to(directory).as_posix()} → {new.name}")
    return done


def convert_sample(base: Path, names: LegacyNames, backup: Backup) -> list[str]:
    """Convert the sample ``base`` (its stem, absolute) to today's files;
    returns what was done."""
    base = Path(base)
    paths = SamplePaths(base.as_posix())
    done = _rename_files(base, names, backup)
    if not paths.metadata.exists():
        raise ValueError("no metadata file")
    done += _convert_metadata(paths, backup)
    done += _convert_rings(base, paths, names, backup)
    done += _old_reference_plot(base, paths, names, backup)
    metadata = _raw_metadata(paths.metadata)
    if Key.BUILT_FROM.value not in metadata and Key.WRITTEN.value not in metadata:
        backup.copy(paths.metadata)
        done += _record(paths)
    if not is_current(_raw_metadata(paths.metadata)):
        # Stamped: its files have today's layout (see is_current)
        backup.copy(paths.metadata)
        METADATA.write(paths, METADATA.read(paths))
    return done


def _sample_files(base: Path) -> set[Path]:
    """The files of the sample ``base`` (``<name>.``: not those of a sample
    whose name starts with its own, converted meanwhile)."""
    return {
        path
        for path in base.parent.glob(glob.escape(base.name) + ".*")
        if path.is_file()
    }


def _convert_or_restore(base: Path, names: LegacyNames, backup: Backup):
    """Convert the sample ``base``; if it fails, leave it as it was. Returns
    (what was done, None) or (None, why it failed)."""
    before = _sample_files(base)
    try:
        return convert_sample(base, names, backup), None
    except Exception as e:  # noqa: BLE001
        backup.restore()
        for path in _sample_files(base) - before:
            path.unlink()
        return None, str(e)


def convert_project(directory, names: LegacyNames | None = None):
    """Convert the project's samples that need it (a job), a few at a time:
    most of the time goes to decoding images, which runs in parallel. A
    sample that fails is reported and left as it was; the others go on.
    Returns a ``ConversionResult``."""
    directory = Path(directory)
    names = names or LegacyNames()
    bases = samples_to_convert(directory, names)
    converted, failed = [], []
    total = len(bases)
    yield Progress(0, total, f"Converting {total} samples")
    # Few: each holds its decoded images in memory
    workers = max(1, min(MAX_PARALLEL_SAMPLES, os.cpu_count() or 1))
    project_files = _rename_crossdating_files(directory)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {
            pool.submit(
                _convert_or_restore, base, names, Backup()
            ): base.relative_to(directory).as_posix()
            for base in bases
        }
        for count, future in enumerate(as_completed(futures), start=1):
            name = futures[future]
            done, error = future.result()
            if error is None:
                converted.append((name, done))
            else:
                failed.append((name, error))
                yield Message(f"[Conversion] {name} failed: {error}")
            yield Progress(
                count, total, f"Converted {name} ({count}/{total})"
            )
    converted.sort()
    failed.sort()
    return ConversionResult(converted, failed, project_files)


__all__ = [
    "Backup",
    "ConversionResult",
    "LegacyNames",
    "convert_project",
    "convert_sample",
    "is_current",
    "samples_to_convert",
]
