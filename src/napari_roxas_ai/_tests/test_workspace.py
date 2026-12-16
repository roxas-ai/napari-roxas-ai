import json
import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._workspace.file_names import SCAN_SUFFIX, Suffix
from napari_roxas_ai import __version__
from napari_roxas_ai._settings import DEFAULT_SETTINGS, SettingsManager
from napari_roxas_ai._jobs import Job, JobStatus, run_job_sync, run_to_end
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._utils._rings_geometry import update_rings_geometries
from napari_roxas_ai._tests._sample_state import (
    as_saved,
    show,
    states,
    unsaved,
)
from napari_roxas_ai._workspace import (
    FileState,
    Key,
    Kind,
    Sample,
    SampleMetadata,
    SamplePaths,
    SaveResult,
    Workspace,
    built_from,
    file_states,
    kind_of,
    files,
)


def save(snapshot):
    outcome = run_job_sync(Job("save", save_sample, args=(snapshot,)))
    assert outcome.status is JobStatus.SUCCEEDED, outcome.error
    return outcome.result


@pytest.fixture
def project(tmp_path, monkeypatch):
    """A project directory (``tmp_path``) set in the settings."""
    settings = SettingsManager()
    get = SettingsManager.get

    def patched(key, default=None):
        if key == "project_directory":
            return str(tmp_path)
        return get(settings, key, default)

    # On the instance: other tests patch it there too
    monkeypatch.setattr(settings, "get", patched)
    return tmp_path


def write_metadata(project, stem, **values):
    file = project / f"{stem}{Suffix.METADATA.value}"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(values), encoding="utf-8")
    return file


# -- SamplePaths --


def test_paths_come_from_the_stem(project):
    paths = SamplePaths("site/tree.01")
    assert paths.name == "tree.01"
    assert paths.base == project / "site" / "tree.01"
    assert paths.metadata == project / "site" / f"tree.01{Suffix.METADATA.value}"
    assert paths.cells == project / "site" / f"tree.01{Suffix.CELLS.value}"
    assert paths.cells_table == project / "site" / f"tree.01{Suffix.CELLS_TABLE.value}"
    assert paths.rings == project / "site" / f"tree.01{Suffix.RINGS.value}"
    assert paths.rings_table == project / "site" / f"tree.01{Suffix.RINGS_TABLE.value}"
    assert paths.cwt == project / "site" / f"tree.01{Suffix.CWT.value}"
    assert paths.annotated_image == project / "site" / f"tree.01{Suffix.ANNOTATED_IMAGE.value}"
    assert paths.reference_plot == (
        project / "site" / f"tree.01{Suffix.REFERENCE_PLOT.value}"
    )


def test_stem_is_derived_from_where_the_file_is(project):
    for name in (
        f"tree.01{SCAN_SUFFIX}.jpg",
        f"tree.01{Suffix.CELLS.value}",
        f"tree.01{Suffix.RINGS.value}",
        f"tree.01{Suffix.RINGS_TABLE.value}",
        f"tree.01{Suffix.CELLS_TABLE.value}",
        f"tree.01{Suffix.METADATA.value}",
    ):
        assert SamplePaths.of_file(project / "site" / name).stem == (
            "site/tree.01"
        )
    # A stale stem stored in the metadata plays no part
    write_metadata(project, "site/tree.01", sample_stem_path="old/place")
    assert SamplePaths.of_file(project / "site" / f"tree.01{SCAN_SUFFIX}.jpg").stem == (
        "site/tree.01"
    )
    for name in ("tree.01.txt", "tree.01.scan.txt"):
        with pytest.raises(ValueError):
            SamplePaths.of_file(project / name)


def test_stem_spelling_is_normalized(project):
    # Written with the platform's separator, the stem uses "/"
    assert SamplePaths(os.path.join("site", "tree")).stem == "site/tree"


def test_image_extensions_are_opened_by_the_scan_reader():
    from PIL import Image

    from napari_roxas_ai._workspace.file_names import IMAGE_EXTENSIONS

    Image.init()
    readable = Image.registered_extensions()
    for extension in IMAGE_EXTENSIONS:
        assert readable.get(extension) in Image.OPEN, extension


def test_scan_is_found_with_any_image_extension(project):
    assert SamplePaths("tree").scan is None
    (project / "tree.scan.txt").write_bytes(b"")  # no image
    (project / f"tree.other{SCAN_SUFFIX}.png").write_bytes(b"")  # another sample
    assert SamplePaths("tree").scan is None
    (project / f"tree{SCAN_SUFFIX}.TIFF").write_bytes(b"")
    assert SamplePaths("tree").scan == project / f"tree{SCAN_SUFFIX}.TIFF"


# -- SampleMetadata --


def test_metadata_keys_are_typed():
    metadata = SampleMetadata({Key.SAMPLE_NAME: "tree"})
    assert metadata[Key.SAMPLE_NAME] == "tree"
    with pytest.raises(TypeError):
        metadata["sample_name"]
    with pytest.raises(TypeError):
        metadata.with_values({"sample_name": "x"})
    with pytest.raises(TypeError):
        metadata.with_values({Key.RINGS_OUTMOST_COMPLETE_YEAR: "2020"})
    for key, value in (
        (Key.SPATIAL_RESOLUTION, True),
        (Key.SPATIAL_RESOLUTION, 2),  # an int is no float
        (Key.RINGS_OUTMOST_COMPLETE_YEAR, 2020.0),
        (Key.RINGS_OUTMOST_COMPLETE_YEAR, True),
        (Key.SCAN_SIZE, (500, 2500)),
    ):
        with pytest.raises(TypeError):
            metadata.with_values({key: value})
    changed = metadata.with_values(
        {
            Key.SPATIAL_RESOLUTION: np.float64(2.5),
            Key.RINGS_OUTMOST_COMPLETE_YEAR: np.int64(2020),
            Key.REFERENCE_SERIES: None,
        }
    )
    assert type(changed[Key.RINGS_OUTMOST_COMPLETE_YEAR]) is int
    assert type(changed[Key.SPATIAL_RESOLUTION]) is float
    assert Key.SPATIAL_RESOLUTION not in metadata  # copies, not changes


def test_unknown_file_keys_survive_a_save(project):
    file = write_metadata(
        project, "tree", by_hand="kept", sample_scale=2.5, sample_name="tree"
    )
    paths = SamplePaths("tree")
    files.METADATA.write(
        paths,
        files.METADATA.read(paths).with_values({Key.REFERENCE_SERIES: "REF1"}),
    )
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert saved == {
        "by_hand": "kept",
        "sample_scale": 2.5,  # a legacy name is no key: left as it is
        "sample_name": "tree",
        "reference_series": "REF1",
        "files_version": __version__,
    }


def test_whole_json_numbers_of_float_keys_are_floats(project):
    write_metadata(project, "tree", spatial_resolution=2)
    value = files.METADATA.read(SamplePaths("tree"))[Key.SPATIAL_RESOLUTION]
    assert type(value) is float and value == 2.0


def test_floats_are_written_rounded(project):
    paths = SamplePaths("tree")
    files.METADATA.write(
        paths,
        SampleMetadata(
            {
                Key.SPATIAL_RESOLUTION: 2.2675741234,
                Key.CLUSTER_DBL_CWT_THRESHOLD: 3.14159,
            }
        ),
    )
    saved = json.loads(paths.metadata.read_text(encoding="utf-8"))
    assert saved["spatial_resolution"] == 2.267574
    assert saved["cluster_dbl_cwt_threshold"] == 3.14


def test_user_defined_fields_round_trip(project, monkeypatch):
    fields = DEFAULT_SETTINGS["samples_metadata"]["fields"] + [
        {"id": "site", "label": "Site", "widget_type": "QLineEdit"}
    ]
    settings = SettingsManager()
    get = settings.get  # The project fixture's
    monkeypatch.setattr(
        settings,
        "get",
        lambda key, default=None: (
            fields if key == "samples_metadata.fields" else get(key, default)
        ),
    )
    write_metadata(project, "tree", site="Davos")
    paths = SamplePaths("tree")
    metadata = files.METADATA.read(paths)
    assert metadata.custom == {"site": "Davos"}
    with pytest.raises(KeyError):
        metadata.with_custom({"not_a_field": 1})
    files.METADATA.write(paths, metadata.with_custom({"site": "Bern"}))
    assert files.METADATA.read(paths).custom == {"site": "Bern"}


def test_default_settings_fields_match_their_key_types():
    """Every default metadata field is a Key, and its default value (or
    first choice) has the key's type."""
    for field in DEFAULT_SETTINGS["samples_metadata"]["fields"]:
        key = Key(field["id"])
        value = field.get("default", field.get("items", ["x"])[0])
        SampleMetadata().with_values({key: value})


# -- Sample --


def test_sample_set_reports_changed_keys(project):
    write_metadata(project, "tree", rings_outmost_complete_year=2000)
    sample = run_to_end(Sample.read(SamplePaths("tree")))
    assert sample.name == "tree"
    reported = []
    sample.changed.connect(lambda file, keys: reported.append((keys, file)))

    assert sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2000}) == frozenset()
    assert not sample.is_unsaved and reported == []

    sample.set({Key.SAMPLE_TYPE: "conifer"})
    assert unsaved(sample) == {files.METADATA}
    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2001})
    assert reported == [
        (frozenset({Key.SAMPLE_TYPE}), files.METADATA),
        (frozenset({Key.RINGS_OUTMOST_COMPLETE_YEAR}), files.METADATA),
    ]

    # Back as the file has it: saved
    sample.set({Key.SAMPLE_TYPE: None, Key.RINGS_OUTMOST_COMPLETE_YEAR: 2000})
    assert not sample.is_unsaved


def test_a_sample_without_files_has_nothing_unsaved(project):
    sample = run_to_end(Sample.read(SamplePaths("tree")))
    assert not sample.is_unsaved
    assert state_of(sample)["metadata"] is FileState.MISSING


def measured_sample(project, year=2000):
    """A sample with its three measurement files."""
    write_metadata(project, "tree", rings_outmost_complete_year=year)
    paths = SamplePaths("tree")
    files.CELLS_TABLE.write(
        paths, pd.DataFrame({"CID": [1, 2], "YEAR": [1999, 2000]})
    )
    files.RINGS_TABLE.write(
        paths, pd.DataFrame({"ID": ["tree"] * 2, "YEAR": [1999, 2000]})
    )
    files.CWT.write(paths, {"circles": []})
    return run_to_end(Sample.read(paths))


def test_measurements_are_read_with_the_sample(project):
    sample = measured_sample(project)
    assert list(sample.content(files.CELLS_TABLE)["CID"]) == [1, 2]
    assert list(sample.content(files.RINGS_TABLE)["YEAR"]) == [1999, 2000]
    assert sample.content(files.CWT) == {"circles": []}
    assert not sample.is_unsaved
    # Fingerprinted as their files are
    assert sample.fingerprint(files.CWT) == files.CWT.fingerprint_bytes(
        (project / f"tree{Suffix.CWT.value}").read_bytes()
    )
    other = run_to_end(Sample.read(SamplePaths("other")))
    assert all(
        other.content(file) is None
        for file in (files.CELLS_TABLE, files.RINGS_TABLE, files.CWT)
    )


def test_a_new_outmost_year_renumbers_the_measured_years(project):
    sample = measured_sample(project)

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})

    assert list(sample.content(files.RINGS_TABLE)["YEAR"]) == [2009, 2010]
    assert list(sample.content(files.CELLS_TABLE)["YEAR"]) == [2009, 2010]
    assert sample.content(files.CWT) == {"circles": []}
    assert unsaved(sample) == {
        files.METADATA,
        files.CELLS_TABLE,
        files.RINGS_TABLE,
    }

    # Renumbered back: as the files have them
    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2000})
    assert list(sample.content(files.RINGS_TABLE)["YEAR"]) == [1999, 2000]
    assert not sample.is_unsaved


def test_saving_records_what_was_written(project):
    write_metadata(project, "tree")
    sample = run_to_end(Sample.read(SamplePaths("tree")))
    sample.set({Key.SAMPLE_TYPE: "conifer"})
    snapshot = sample.snapshot()
    result = save(snapshot)

    # Changed while saving: unsaved still
    sample.set({Key.SAMPLE_TYPE: "broadleaf"})
    sample.saved(result)
    assert unsaved(sample) == {files.METADATA}

    # Values found while saving: set, but not unsaved
    reported = []
    sample.changed.connect(lambda file, keys: reported.append(keys))
    sample.saved(
        SaveResult(
            written={
                files.METADATA: sample.metadata.with_values(
                    {Key.REFERENCE_SERIES: "RAL16A"}
                ).fingerprint()
            },
            values={Key.REFERENCE_SERIES: "RAL16A"},
        )
    )
    assert not sample.is_unsaved
    assert sample.metadata[Key.REFERENCE_SERIES] == "RAL16A"
    assert reported == [frozenset({Key.REFERENCE_SERIES})]


# -- The files of a sample --

SCAN = np.zeros((4, 4, 3), dtype=np.uint8)
CELLS = np.zeros((4, 4), dtype=np.uint8)
CELLS[1, 1] = 1
OTHER_CELLS = CELLS.copy()
OTHER_CELLS[2, 2] = 1
BOUNDARY = [[1.23456, 0.0], [1.23456, 3.0]]


def rings_of(boundary=BOUNDARY, year=2000):
    return pd.DataFrame({"RBXY": [boundary], "YEAR": [year]})


def state_of(sample) -> dict:
    return {
        file.name: status.state
        for file, status in file_states(sample.snapshot())
    }


def detail_of(sample, name) -> str:
    return dict(
        (file.name, status.detail)
        for file, status in file_states(sample.snapshot())
    )[name]


def segmented(project, scan="scan-1", cells=CELLS, rings=None):
    """A sample whose cells and rings were segmented from ``scan`` and
    saved."""
    sample = measured_sample(project)
    rings = rings_of() if rings is None else rings
    sample.set_content(files.SCAN, SCAN, fingerprint=scan)
    sample.set_content(files.CELLS, cells)
    as_saved(sample, files.CELLS)
    sample.set_content(files.RINGS, files.Rings.of(rings, SCAN.shape))
    as_saved(sample, files.RINGS)
    sample.built(
        {
            **built_from(files.CELLS, {files.SCAN: scan}),
            **built_from(files.RINGS, {files.SCAN: scan}),
        }
    )
    return sample


def measure(sample, *names, inputs=(files.CELLS, files.RINGS)):
    """Record ``names`` as measured from the sample's current ``inputs``."""
    used = {item: sample.fingerprint(item) for item in inputs}
    measured = [files.FILES_BY_NAME[name] for name in names]
    for file in measured:
        sample.built(built_from(file, used))
    # As measuring wrote them
    sample.set(
        files.save_records(
            sample.metadata,
            {file: sample.on_disk[file] for file in measured},
        )
    )


def test_a_changed_input_makes_a_data_file_out_of_date(project):
    sample = segmented(project)
    measure(sample, "cells_table", "cwt", "rings_table")
    as_saved(sample)
    assert state_of(sample)["cells_table"] is FileState.SAVED

    sample.set_content(files.CELLS, OTHER_CELLS)

    states = state_of(sample)
    assert states["cells"] is FileState.UNSAVED  # Save writes the cells
    # Measured both: each table depends on the cells
    assert states["cells_table"] is FileState.OUTDATED
    assert states["cwt"] is FileState.OUTDATED
    assert states["rings_table"] is FileState.OUTDATED
    assert detail_of(sample, "cells_table") == "measure again: the cells changed"

    # Back as measured: saved
    sample.set_content(files.CELLS, CELLS * 255)
    assert state_of(sample)["cells_table"] is FileState.SAVED


def test_out_of_date_beats_unsaved(project):
    sample = segmented(project)
    measure(sample, "cells_table")
    sample.set_content(files.CELLS_TABLE, pd.DataFrame({"A": [1]}))
    assert state_of(sample)["cells_table"] is FileState.UNSAVED

    sample.set_content(files.CELLS, OTHER_CELLS)
    assert state_of(sample)["cells_table"] is FileState.OUTDATED


def test_out_of_date_spreads_down(project):
    """A new scan: the cells and rings are out of date, and so is what was
    measured from them; the annotated image is redrawn."""
    sample = segmented(project)
    measure(sample, "cells_table", "rings_table")
    (project / f"tree{Suffix.ANNOTATED_IMAGE.value}").write_bytes(b"")
    sample.built(
        {"annotated_image": files.ANNOTATED_IMAGE.inputs(sample)}
    )
    as_saved(sample)

    sample.set_content(files.SCAN, SCAN, fingerprint="scan-2")

    states = state_of(sample)
    assert states["cells"] is FileState.OUTDATED
    assert detail_of(sample, "cells") == "segment the cells again: the scan changed"
    assert states["cells_table"] is FileState.OUTDATED
    assert detail_of(sample, "cells_table") == (
        "measure again: the cells and the rings out of date"
    )
    assert states["annotated_image"] is FileState.REDRAWN
    assert states["metadata"] is FileState.SAVED


def test_a_file_depends_only_on_what_it_was_measured_from(project):
    sample = segmented(project)
    measure(sample, "rings_table", inputs=(files.RINGS,))
    as_saved(sample)

    sample.set_content(files.CELLS, OTHER_CELLS)
    # Other years, the same boundaries
    sample.set_content(files.RINGS, files.Rings.of(rings_of(year=2010), SCAN.shape))
    assert state_of(sample)["rings_table"] is FileState.SAVED

    moved = rings_of([[2.0, 0.0], [2.0, 3.0]])
    sample.set_content(files.RINGS, files.Rings.of(moved, SCAN.shape))
    assert state_of(sample)["rings_table"] is FileState.OUTDATED

    # Without a rings layer, unknown: not out of date
    sample.set_content(files.RINGS, None)
    assert state_of(sample)["rings_table"] is FileState.SAVED


def test_files_without_a_record_are_out_of_date(project):
    # Not known what they were measured from (e.g. measured before records
    # were kept): a change of the cells could not tell
    sample = measured_sample(project)
    (project / f"tree{Suffix.CELLS.value}").write_bytes(b"")
    sample.set_content(files.CELLS, CELLS)
    as_saved(sample, files.CELLS)
    states = state_of(sample)
    assert states["cells_table"] is FileState.OUTDATED
    assert detail_of(sample, "cells_table") == (
        "measure again: not known what it was made from"
    )
    assert states["cells"] is FileState.OUTDATED
    assert detail_of(sample, "cells") == (
        "segment the cells again: not known what it was made from"
    )


def reopened(sample) -> Sample:
    """The sample as read again from its files (its metadata saved)."""
    files.METADATA.write(sample.paths, sample.metadata)
    return run_to_end(Sample.read(sample.paths))


def test_a_file_changed_outside_the_plugin_is_out_of_date(project):
    sample = segmented(project)
    measure(sample, "cells_table", "rings_table")
    assert state_of(reopened(sample))["cells_table"] is FileState.SAVED

    files.CELLS_TABLE.write(sample.paths, pd.DataFrame({"CID": [9]}))

    again = reopened(sample)
    states = state_of(again)
    assert states["cells_table"] is FileState.OUTDATED
    assert detail_of(again, "cells_table") == (
        "measure again: changed outside the plugin"
    )
    assert states["rings_table"] is FileState.SAVED


def test_a_file_not_known_to_be_written_by_the_plugin_is_out_of_date(
    project,
):
    sample = segmented(project)
    # Measured from the current cells, but not recorded as written
    sample.built(
        built_from(
            files.CELLS_TABLE, {files.CELLS: sample.fingerprint(files.CELLS)}
        )
    )

    assert state_of(sample)["cells_table"] is FileState.OUTDATED
    assert detail_of(sample, "cells_table") == (
        "measure again: not known if it was changed outside the plugin"
    )


def test_files_the_plugin_writes_are_saved_when_read_again(project):
    """Renumbered tables too: saving records what it wrote."""
    sample = segmented(project)
    measure(sample, "cells_table", "rings_table")
    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})
    assert unsaved(sample) >= {files.CELLS_TABLE, files.RINGS_TABLE}

    sample.saved(save(sample.snapshot()))

    again = run_to_end(Sample.read(sample.paths))
    assert list(again.content(files.RINGS_TABLE)["YEAR"]) == [2009, 2010]
    states = state_of(again)
    assert states["cells_table"] is FileState.SAVED
    assert states["rings_table"] is FileState.SAVED


def test_rendered_files_are_redrawn_when_their_inputs_change(project):
    sample = segmented(project)
    assert state_of(sample)["reference_plot"] is FileState.REDRAWN  # no file

    # Drawn: its record kept, its file written
    sample.built({"reference_plot": files.REFERENCE_PLOT.inputs(sample)})
    (project / f"tree{Suffix.REFERENCE_PLOT.value}").write_bytes(b"")
    as_saved(sample)
    assert state_of(sample)["reference_plot"] is FileState.SAVED

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})
    assert state_of(sample)["reference_plot"] is FileState.REDRAWN
    assert detail_of(sample, "reference_plot") == "the outermost year changed"

    # It can't be drawn without rings
    sample.set_content(files.RINGS, None)
    assert state_of(sample)["reference_plot"] is FileState.OUTDATED


def test_a_rendered_file_that_could_not_be_drawn_is_missing(project):
    """E.g. no crossdating file: drawn from these inputs, no file."""
    sample = segmented(project)
    sample.built({"reference_plot": files.REFERENCE_PLOT.inputs(sample)})
    assert state_of(sample)["reference_plot"] is FileState.MISSING

    sample.set({Key.REFERENCE_SERIES: "RAL16A"})
    assert state_of(sample)["reference_plot"] is FileState.REDRAWN


def test_rendered_files_without_a_record_are_redrawn(project):
    sample = segmented(project)
    (project / f"tree{Suffix.ANNOTATED_IMAGE.value}").write_bytes(b"")
    as_saved(sample)
    assert state_of(sample)["annotated_image"] is FileState.REDRAWN
    assert detail_of(sample, "annotated_image") == (
        "not known what it was drawn from"
    )


def test_a_rendered_file_is_redrawn_with_what_it_was_drawn_without(project):
    sample = segmented(project)
    sample.set_content(files.CELLS, None)
    sample.built({"annotated_image": files.ANNOTATED_IMAGE.inputs(sample)})
    (project / f"tree{Suffix.ANNOTATED_IMAGE.value}").write_bytes(b"")
    assert state_of(sample)["annotated_image"] is FileState.SAVED

    sample.set_content(files.CELLS, CELLS)
    assert state_of(sample)["annotated_image"] is FileState.REDRAWN
    assert detail_of(sample, "annotated_image") == "the cells changed"


def test_the_annotated_image_needs_the_scan_and_cells_or_rings(project):
    sample = segmented(project)
    sample.set_content(files.RINGS, None)
    assert state_of(sample)["annotated_image"] is FileState.REDRAWN

    sample.set_content(files.CELLS, None)
    assert state_of(sample)["annotated_image"] is FileState.MISSING
    sample.set_content(files.CELLS, CELLS)
    sample.set_content(files.SCAN, None)
    assert state_of(sample)["annotated_image"] is FileState.MISSING


# -- Workspace --


def write_scan(project, stem):
    file = project / f"{stem}{SCAN_SUFFIX}.png"
    file.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(file)


def test_open_reads_the_layers_of_one_sample(
    project, make_napari_viewer, sync_runner
):
    write_metadata(project, "site/tree", sample_name="tree")
    write_scan(project, "site/tree")
    write_scan(project, "site/other")
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    assert Workspace.of(viewer) is ws
    assert ws.sample is None

    ws.open(SamplePaths("site/tree"))

    sample = ws.sample
    assert sample.metadata[Key.SAMPLE_NAME] == "tree"
    assert [layer.name for layer in viewer.layers] == ["tree.scan"]
    # Found by its kind, whatever its name
    viewer.layers[0].name = "renamed"
    assert ws.find(Kind.SCAN) is viewer.layers[0]
    assert ws.find(Kind.CELLS) is None
    with pytest.raises(RuntimeError):
        ws.open(SamplePaths("site/other"))

    # Closed with its last layer, not with another one
    plain = viewer.add_labels(np.zeros((4, 4), dtype=np.uint8))
    viewer.layers.remove(plain)
    assert ws.sample is sample
    viewer.layers.remove("renamed")
    assert ws.sample is None
    ws.open(SamplePaths("site/other"))
    assert ws.sample.paths.stem == "site/other"


def test_closing_the_sample_removes_what_shows_it(
    project, make_napari_viewer, qtbot
):
    """Closing lets go of what the sample holds: its layers (the CWT
    circles too) go, and the ring years drawn from them with them."""
    from napari_roxas_ai._edition import RingsLayerEditorWidget

    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    ws.show(run_to_end(Sample.read(SamplePaths("tree"))))
    show(viewer, files.SCAN, np.zeros((40, 40), dtype=np.uint8))
    show(
        viewer,
        files.RINGS,
        files.Rings([[[10.0, 0.0], [10.0, 39.0]]], (40, 40)),
    )
    circle = {
        "cell_id": 1,
        "wall": "pith",
        "center_yx": [10.0, 20.0],
        "radius_px": 5.0,
        "radius_um": 2.5,
        "status": "included",
        "reason": "",
    }
    ws.sample.set_content(files.CWT, {"circles": [circle]})
    # Kept: its layer listeners are weak, a collected editor would leave
    # the ring years behind
    editor = RingsLayerEditorWidget(viewer)  # draws the ring years
    qtbot.wait_until(lambda: ws.find(Kind.RINGS_YEARS) is not None)
    assert ws.find(Kind.CWT_CIRCLES) is not None
    sample = ws.sample

    ws.close()
    qtbot.wait_until(lambda: len(viewer.layers) == 0, timeout=2000)
    del editor  # alive until the years went

    assert ws.sample is None
    assert sample.content(files.SCAN) is None


def test_read_layers_are_saved_and_show_the_samples_changes(
    project, make_napari_viewer, sync_runner
):
    measured_sample(project)
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
        project / f"tree{Suffix.CELLS.value}"
    )
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    ws.open(SamplePaths("tree"))
    sample = ws.sample
    assert not ws.is_unsaved

    cells = ws.find(Kind.CELLS)
    original = sample.content(files.CELLS)
    sample.set_content(files.CELLS, np.ones((4, 4), dtype=int))

    assert unsaved(sample) == {files.CELLS}
    assert cells.data.all()  # the layer shows them
    # The measurements are kept
    assert sample.content(files.CELLS_TABLE) is not None
    assert sample.content(files.CWT) is not None
    assert sample.content(files.RINGS_TABLE) is not None

    # The same cells again: saved
    sample.set_content(files.CELLS, original.copy())
    assert not sample.is_unsaved
    assert not cells.data.any()


def test_ring_years_are_no_change_of_the_rings(project, make_napari_viewer):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    sample = measured_sample(project)
    ws.show(sample)
    rings = show(viewer, files.RINGS, files.Rings.of(rings_of(), (4, 4)))
    as_saved(sample)

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})
    # The tables are renumbered, the rings are the same
    assert files.RINGS not in unsaved(sample)
    assert rings.features["YEAR"].max() == 2010  # redrawn with its years

    sample.set_content(
        files.RINGS, files.Rings.of(rings_of([[2.0, 0.0], [2.0, 3.0]]), (4, 4))
    )
    assert files.RINGS in unsaved(sample)


def test_out_of_date_measurements_stay_so_after_saving_and_reloading(
    project, make_napari_viewer, sync_runner
):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)

    def reopen():
        viewer.layers.clear()
        assert ws.sample is None
        ws.open(SamplePaths("tree"))
        return ws.sample

    def save_open_sample():
        ws.sample.saved(save(ws.snapshot()))

    sample = measured_sample(project)
    ws.show(sample)
    show(viewer, files.CELLS, CELLS)
    # Rings as the plugin makes them (completed to the image's edges)
    features, _, _ = update_rings_geometries(rings_of(), 2000, (4, 4))
    show(viewer, files.RINGS, files.Rings.of(features, (4, 4)))
    # As segmentation records them
    sample.built(
        {
            **built_from(files.CELLS, {files.SCAN: "scan-1"}),
            **built_from(files.RINGS, {files.SCAN: "scan-1"}),
        }
    )
    measure(sample, "cells_table", "cwt", "rings_table")
    save_open_sample()
    assert not sample.is_unsaved

    # Read back: the same fingerprints
    sample = reopen()
    assert ws.find(Kind.CELLS) is not None and ws.find(Kind.RINGS) is not None
    assert not sample.is_unsaved
    assert states(ws)["cells_table"] is FileState.SAVED

    edited = CELLS.copy()
    edited[3, 3] = 1
    ws.sample.set_content(files.CELLS, edited)
    assert states(ws)["cells_table"] is FileState.OUTDATED
    save_open_sample()
    # The out of date files are kept
    assert (project / f"tree{Suffix.CELLS_TABLE.value}").exists()
    assert (project / f"tree{Suffix.RINGS_TABLE.value}").exists()
    assert (project / f"tree{Suffix.CWT.value}").exists()

    reopen()
    assert states(ws)["cells_table"] is FileState.OUTDATED
    assert states(ws)["rings_table"] is FileState.OUTDATED


def test_data_layers_are_drawn_in_their_order(make_napari_viewer):
    """Scan, cells, rings from the bottom, whatever order they come in:
    a removed layer comes back at its place, not on top."""
    viewer = make_napari_viewer()
    cells = np.zeros((4, 4), dtype=np.uint8)
    show(viewer, files.RINGS, files.Rings([], (4, 4)))
    cells_layer = show(viewer, files.CELLS, cells)
    show(viewer, files.SCAN, cells)
    viewer.add_points(name="other")  # e.g. the CWT circles
    as_saved(Workspace.of(viewer).sample)  # removing a layer asks nothing

    def kinds():
        return [kind_of(layer) for layer in viewer.layers]

    assert kinds() == [Kind.SCAN, Kind.CELLS, Kind.RINGS, None]

    viewer.layers.remove(cells_layer)
    Workspace.of(viewer).sample.set_content(files.CELLS, cells.copy() + 1)

    assert kinds() == [Kind.SCAN, Kind.CELLS, Kind.RINGS, None]


def test_unapplied_edits_are_unsaved_until_their_layer_goes(
    make_napari_viewer,
):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    edit = ws.add_labels(Kind.CELLS_EDIT, np.zeros((4, 4), dtype=np.uint8))
    ws.editing = edit
    assert ws.is_unsaved

    viewer.layers.remove(edit)

    assert ws.editing is None and not ws.is_unsaved


def test_view_only_layers_can_be_selected_but_not_edited(make_napari_viewer):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    cells = show(viewer, files.CELLS, np.zeros((4, 4), dtype=np.uint8))
    edit = ws.add_labels(Kind.CELLS_EDIT, np.zeros((4, 4), dtype=np.uint8))

    assert not cells.editable
    cells.mode = "paint"
    assert cells.mode == "pan_zoom"
    # napari makes layers editable again, e.g. back in 2D
    cells.editable = True
    assert not cells.editable

    viewer.layers.selection.active = cells
    cells.opacity = 0.3
    assert cells.opacity == 0.3

    # The editors' working layers are edited
    edit.mode = "paint"
    assert edit.editable and edit.mode == "paint"


def test_the_workspace_guards_the_removal_of_unsaved_layers(
    make_napari_viewer,
):
    viewer = make_napari_viewer()
    remove_selected = viewer.layers.remove_selected

    Workspace.of(viewer)

    assert viewer.layers.remove_selected is not remove_selected
    assert viewer.layers.remove_selected._unsaved_changes_guard


def test_a_sample_without_files_is_closed_again(
    project, make_napari_viewer, sync_runner
):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)

    ws.open(SamplePaths("missing"))

    assert ws.sample is None
    assert len(viewer.layers) == 0


# -- What a run changes --


def test_a_run_changes_what_it_makes_and_redraws_what_is_drawn_from_it():
    changes = dict(files.file_changes({files.RINGS: "segmented"}))

    assert changes[files.RINGS] == files.FileChange(True, "segmented")
    assert changes[files.METADATA].changes
    assert changes[files.REFERENCE_PLOT] == files.FileChange(
        True, "redrawn: the rings change"
    )
    # Made from the rings, it isn't made again: out of date afterwards
    assert not changes[files.RINGS_TABLE].changes
    assert "out of date afterwards" in changes[files.RINGS_TABLE].detail
    assert not changes[files.SCAN].changes
    assert not changes[files.CELLS].changes


def test_a_run_that_makes_nothing_only_syncs():
    changes = dict(files.file_changes({}))

    # What may change, changes: the rendered files out of date are redrawn
    changed = [file for file, change in changes.items() if change.changes]
    assert changed == [
        files.METADATA,
        files.ANNOTATED_IMAGE,
        files.REFERENCE_PLOT,
    ]
    assert changes[files.REFERENCE_PLOT].detail == "redrawn if out of date"
