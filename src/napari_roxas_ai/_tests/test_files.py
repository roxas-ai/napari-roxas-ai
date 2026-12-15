"""
Tests for how the sample's files keep their content (``_workspace.files``):
each file's encode, decode and fingerprint, and the storage they share.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._workspace import (
    CELLS,
    CELLS_TABLE,
    CWT,
    METADATA,
    RINGS,
    RINGS_TABLE,
    SCAN,
    Key,
    Rings,
    SampleMetadata,
    SamplePaths,
)
from napari_roxas_ai._workspace.files import storage
from napari_roxas_ai._workspace.files._table_formats import round_column_sci


@pytest.fixture
def paths(tmp_path) -> SamplePaths:
    return SamplePaths((tmp_path / "tree").as_posix())


def files_in(directory: Path) -> set[str]:
    return {path.name for path in directory.iterdir()}


# -- storage --


def test_storage_writes_the_bytes_and_makes_the_folder(tmp_path):
    path = tmp_path / "site" / "tree.cwt.json"

    storage.write_file(path, b"data")

    assert storage.read_file(path) == b"data"
    assert files_in(tmp_path / "site") == {"tree.cwt.json"}
    assert storage.read_file(tmp_path / "missing") is None


def test_a_failed_write_leaves_the_old_file(tmp_path, monkeypatch):
    path = tmp_path / "tree.cwt.json"
    storage.write_file(path, b"old")

    def failing_replace(source, target):
        raise OSError("disk full")

    monkeypatch.setattr(storage.os, "replace", failing_replace)
    with pytest.raises(OSError):
        storage.write_file(path, b"new")

    assert path.read_bytes() == b"old"
    assert files_in(tmp_path) == {"tree.cwt.json"}  # no leftover


# -- images --


def test_the_scan_is_its_pixels(paths):
    pixels = np.arange(12, dtype=np.uint8).reshape(3, 4)
    Image.fromarray(pixels).save(paths.base.with_name("tree.scan.png"))

    read = SCAN.read(paths)

    assert np.array_equal(read, pixels)
    assert SCAN.fingerprint(read) == SCAN.fingerprint(pixels.copy())
    assert SCAN.fingerprint(read) != SCAN.fingerprint(pixels.T)


def test_the_cells_are_written_white_on_black(paths, tmp_path):
    data = np.zeros((10, 10), dtype=np.uint8)
    data[2:5, 2:5] = 1
    data[7, 7] = 9  # any label is a cell

    assert CELLS.write(paths, data) == paths.cells

    assert files_in(tmp_path) == {"tree.cells.png"}
    with Image.open(paths.cells) as image:
        assert set(np.unique(np.array(image))) == {0, 255}
    read = CELLS.read(paths)
    assert np.array_equal(read, (data > 0).astype(int))
    assert CELLS.fingerprint(read) == CELLS.fingerprint(data)


@pytest.mark.parametrize(
    "pixels, cells",
    [
        ([[0, 255], [255, 0]], [[0, 1], [1, 0]]),
        # Older files: the brightest value is the cells
        ([[0, 1], [1, 0]], [[0, 1], [1, 0]]),
        ([[0, 40], [255, 0]], [[0, 0], [1, 0]]),
        # One value: no cells
        ([[42, 42], [42, 42]], [[0, 0], [0, 0]]),
    ],
)
def test_reading_cells(paths, pixels, cells):
    Image.fromarray(np.array(pixels, dtype=np.uint8)).save(paths.cells)

    assert CELLS.read(paths).tolist() == cells


# -- rings --


def test_the_rings_are_an_svg_over_the_scan(paths, tmp_path):
    Image.fromarray(np.zeros((20, 10), np.uint8)).save(tmp_path / "tree.scan.png")
    rings = Rings(
        [[[5.25, 0.0], [5.5, 4.125], [6.0, 9.0]], [[12.0, 0.0], [12.0, 9.0]]],
        (20, 10),
    )

    assert RINGS.write(paths, rings) == paths.rings

    text = paths.rings.read_text(encoding="utf-8")
    assert '<image href="tree.scan.png"' in text
    assert 'points="0,5.25 4.125,5.5 9,6"' in text  # x,y = col,row
    read = RINGS.read(paths)
    assert read.boundaries == list(rings.boundaries)
    assert read.image_shape == (20, 10)
    assert RINGS.fingerprint(read) == RINGS.fingerprint(rings)


def test_rings_are_kept_with_3_decimals(paths):
    rings = Rings([[[5.12345, 0.0], [5.0, 9.0]]], (20, 10))
    RINGS.write(paths, rings)

    assert RINGS.read(paths).boundaries == [[[5.123, 0.0], [5.0, 9.0]]]
    # The fingerprint is of what the file keeps
    assert RINGS.fingerprint(RINGS.read(paths)) == RINGS.fingerprint(rings)


def test_rings_of_a_layer_are_its_boundaries():
    features = pd.DataFrame(
        {"RBXY": [[[5.0, 0.0], [5.0, 9.0]]], "YEAR": [2020], "MRW": [1.0]}
    )
    renumbered = features.assign(YEAR=[2010])

    rings = Rings.of(features, (20, 10, 3))

    assert rings.boundaries == [[[5.0, 0.0], [5.0, 9.0]]]
    assert rings.image_shape == (20, 10)
    # Not their years
    assert RINGS.fingerprint(rings) == RINGS.fingerprint(Rings.of(renumbered))


def test_without_boundaries_no_rings_file(paths, tmp_path):
    for rings in (Rings([], (20, 10)), Rings.of(pd.DataFrame()), Rings.of(None)):
        assert RINGS.fingerprint(rings) is None
        assert RINGS.write(paths, rings) is None
    assert files_in(tmp_path) == set()


def test_writing_rings_needs_the_image_size(paths):
    with pytest.raises(ValueError):
        RINGS.write(paths, Rings([[[5.0, 0.0], [5.0, 9.0]]]))


# -- tables --


def test_the_cells_table_is_kept_as_formatted(paths, tmp_path):
    table = CELLS_TABLE.format(pd.DataFrame({"lumen_area": [12.5, 30.0]}), "tree")

    assert CELLS_TABLE.write(paths, table) == paths.cells_table

    assert files_in(tmp_path) == {"tree.cells_table.csv"}
    read = CELLS_TABLE.read(paths)
    assert list(read["ID"]) == ["tree", "tree"]
    # The fingerprint is that of the file's bytes
    assert CELLS_TABLE.fingerprint(table) == CELLS_TABLE.fingerprint_bytes(
        paths.cells_table.read_bytes()
    )


def test_the_rings_table_keeps_the_measurements_only(paths):
    measured = pd.DataFrame(
        {
            "RBXY": [[[5.0, 0.0], [5.0, 9.0]]],
            "YEAR": [2020],
            "enabled": [True],
            "cells_above": [50.0],
            "MRW": [120.4],
        }
    )

    RINGS_TABLE.write(paths, RINGS_TABLE.format(measured, "s"))

    assert list(RINGS_TABLE.read(paths).columns) == ["ID", "YEAR", "MRW"]


def test_renumbering_a_table_back_gives_its_fingerprint():
    fingerprint = CELLS_TABLE.fingerprint(pd.DataFrame({"YEAR": [2020]}))
    shifted = CELLS_TABLE.shifted(fingerprint, 5)

    assert shifted != fingerprint
    assert CELLS_TABLE.shifted(fingerprint, 0) == fingerprint


def test_round_column_sci():
    df = pd.DataFrame(
        {
            "col_sci": [0.0001234567, 123456.789, 0.000000005079, np.nan, "x"],
            "col_other": [1, 2, 3, 4, 5],
        }
    )
    result = round_column_sci(df.copy(), "col_sci", 3)
    assert result.loc[0, "col_sci"] == "1.235E-04"
    assert result.loc[1, "col_sci"] == "1.235E+05"
    assert result.loc[2, "col_sci"] == "5.079E-09"
    assert pd.isna(result.loc[3, "col_sci"])
    assert pd.isna(result.loc[4, "col_sci"])
    # A column that doesn't exist is left alone
    assert round_column_sci(df.copy(), "missing", 3).equals(df)


# -- CWT data --


def test_the_cwt_data_is_json_rounded(paths):
    data = {"circles": [{"x": 1.23456, "y": 2.0}], "sample_name": "tree"}

    CWT.write(paths, data)

    assert json.loads(paths.cwt.read_text()) == {
        "circles": [{"x": 1.23, "y": 2.0}],
        "sample_name": "tree",
    }
    assert CWT.read(paths)["sample_name"] == "tree"
    assert CWT.fingerprint(data) == CWT.fingerprint_bytes(paths.cwt.read_bytes())


# -- metadata --


def test_no_metadata_file_reads_as_empty_metadata(paths):
    assert METADATA.read(paths) == SampleMetadata()


def test_the_metadata_keeps_the_entries_it_does_not_know(paths):
    paths.metadata.write_text(
        json.dumps({"sample_name": "tree", "legacy_key": [1, 2]})
    )

    metadata = METADATA.read(paths).with_values({Key.SAMPLE_TYPE: "conifer"})
    METADATA.write(paths, metadata)

    assert json.loads(paths.metadata.read_text()) == {
        "legacy_key": [1, 2],
        "sample_name": "tree",
        "sample_type": "conifer",
    }
    assert METADATA.fingerprint(METADATA.read(paths)) == METADATA.fingerprint(
        metadata
    )
