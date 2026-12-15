import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._settings import DEFAULT_SETTINGS, SettingsManager
from napari_roxas_ai._jobs import Job, JobStatus, run_job_sync
from napari_roxas_ai._saving._operations import save_sample
from napari_roxas_ai._utils._rings_geometry import update_rings_geometries
from napari_roxas_ai._workspace import (
    CELLS_TABLE,
    RINGS_TABLE,
    Key,
    Kind,
    Measurements,
    Output,
    Part,
    Sample,
    SampleMetadata,
    SamplePaths,
    Workspace,
    cells_fingerprint,
    measurement_sources,
    rings_fingerprint,
)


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
    file = project / f"{stem}.metadata.json"
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(json.dumps(values), encoding="utf-8")
    return file


# -- SamplePaths --


def test_paths_come_from_the_stem(project):
    paths = SamplePaths("site/tree.01")
    assert paths.name == "tree.01"
    assert paths.base == project / "site" / "tree.01"
    assert paths.metadata == project / "site" / "tree.01.metadata.json"
    assert paths.cells == project / "site" / "tree.01.cells.png"
    assert paths.cells_table == project / "site" / "tree.01.cells_table.csv"
    assert paths.rings == project / "site" / "tree.01.rings.svg"
    assert paths.rings_table == project / "site" / "tree.01.rings_table.csv"
    assert paths.cwt == project / "site" / "tree.01.cwt.json"
    assert paths.annotated_image == project / "site" / "tree.01_annotated.jpg"
    assert paths.reference_plot == (
        project / "site" / "tree.01_ReferenceSeries.jpg"
    )


def test_stem_is_derived_from_where_the_file_is(project):
    for name in (
        "tree.01.scan.jpg",
        "tree.01.cells.png",
        "tree.01.rings.svg",
        "tree.01.rings_table.csv",
        "tree.01.cells_table.csv",
        "tree.01.metadata.json",
    ):
        assert SamplePaths.of_file(project / "site" / name).stem == (
            "site/tree.01"
        )
    # A stale stem stored in the metadata plays no part
    write_metadata(project, "site/tree.01", sample_stem_path="old/place")
    assert SamplePaths.of_file(project / "site" / "tree.01.scan.jpg").stem == (
        "site/tree.01"
    )
    for name in ("tree.01.txt", "tree.01.scan.txt"):
        with pytest.raises(ValueError):
            SamplePaths.of_file(project / name)


def test_stem_spelling_is_normalized(project):
    assert SamplePaths("site\\tree").stem == "site/tree"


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
    (project / "tree.other.scan.png").write_bytes(b"")  # another sample
    assert SamplePaths("tree").scan is None
    (project / "tree.scan.TIFF").write_bytes(b"")
    assert SamplePaths("tree").scan == project / "tree.scan.TIFF"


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
    SampleMetadata.load(paths).with_values(
        {Key.REFERENCE_SERIES: "REF1"}
    ).save(paths)
    saved = json.loads(file.read_text(encoding="utf-8"))
    assert saved == {
        "by_hand": "kept",
        "sample_scale": 2.5,  # a legacy name is no key: left as it is
        "sample_name": "tree",
        "reference_series": "REF1",
    }


def test_whole_json_numbers_of_float_keys_are_floats(project):
    write_metadata(project, "tree", spatial_resolution=2)
    value = SampleMetadata.load(SamplePaths("tree"))[Key.SPATIAL_RESOLUTION]
    assert type(value) is float and value == 2.0


def test_floats_are_written_rounded(project):
    paths = SamplePaths("tree")
    SampleMetadata(
        {
            Key.SPATIAL_RESOLUTION: 2.2675741234,
            Key.CLUSTER_DBL_CWT_THRESHOLD: 3.14159,
        }
    ).save(paths)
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
    metadata = SampleMetadata.load(paths)
    assert metadata.custom == {"site": "Davos"}
    with pytest.raises(KeyError):
        metadata.with_custom({"not_a_field": 1})
    metadata.with_custom({"site": "Bern"}).save(paths)
    assert SampleMetadata.load(paths).custom == {"site": "Bern"}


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
    sample = Sample(SamplePaths("tree"))
    assert sample.name == "tree"
    sample.stale.clear()
    reported = []
    sample.changed.connect(lambda keys, part: reported.append((keys, part)))

    assert sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2000}) == frozenset()
    assert not sample.is_unsaved and reported == []

    sample.set({Key.SAMPLE_TYPE: "conifer"})
    assert sample.dirty == {Part.METADATA}
    assert sample.stale == set()  # no output is drawn from the sample type

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2001})
    assert sample.stale == {Output.ANNOTATED_IMAGE, Output.REFERENCE_PLOT}
    assert reported == [
        (frozenset({Key.SAMPLE_TYPE}), Part.METADATA),
        (frozenset({Key.RINGS_OUTMOST_COMPLETE_YEAR}), Part.METADATA),
    ]
    assert sample.revision == 2


def test_outputs_without_a_file_start_stale(project):
    write_metadata(project, "tree")
    assert Sample(SamplePaths("tree")).stale == {
        Output.ANNOTATED_IMAGE,
        Output.REFERENCE_PLOT,
    }
    (project / "tree_annotated.jpg").write_bytes(b"")
    (project / "tree_ReferenceSeries.jpg").write_bytes(b"")
    sample = Sample(SamplePaths("tree"))
    assert sample.stale == set() and not sample.is_unsaved


def measured_sample(project, year=2000):
    """A sample with its three measurement files."""
    write_metadata(project, "tree", rings_outmost_complete_year=year)
    pd.DataFrame({"CID": [1, 2], "YEAR": [1999, 2000]}).to_csv(
        project / "tree.cells_table.csv", sep=";", index=False
    )
    pd.DataFrame({"ID": ["tree"] * 2, "YEAR": [1999, 2000]}).to_csv(
        project / "tree.rings_table.csv", sep=";", index=False
    )
    (project / "tree.cwt.json").write_text(json.dumps({"circles": []}))
    return Sample(SamplePaths("tree"))


def test_measurements_are_read_with_the_sample(project):
    sample = measured_sample(project)
    assert list(sample.measurements.cells["CID"]) == [1, 2]
    assert list(sample.measurements.rings["YEAR"]) == [1999, 2000]
    assert sample.measurements.cwt == {"circles": []}
    assert Sample(SamplePaths("other")).measurements == Measurements()


def test_a_new_outmost_year_renumbers_the_measured_years(project):
    sample = measured_sample(project)

    sample.set({Key.RINGS_OUTMOST_COMPLETE_YEAR: 2010})

    assert list(sample.measurements.rings["YEAR"]) == [2009, 2010]
    assert list(sample.measurements.cells["YEAR"]) == [2009, 2010]
    assert sample.measurements.cwt == {"circles": []}
    assert sample.dirty == {Part.METADATA, Part.MEASUREMENTS}


CELLS = np.zeros((4, 4), dtype=np.uint8)
CELLS[1, 1] = 1
BOUNDARY = [[1.23456, 0.0], [1.23456, 3.0]]


def rings_of(boundary=BOUNDARY, year=2000):
    return pd.DataFrame({"RBXY": [boundary], "YEAR": [year]})


def measured_from(sample, measurement, cells=CELLS, rings=None):
    """Measure (as far as fingerprints go) ``cells`` and ``rings``, the
    sample's current ones."""
    rings = rings_of() if rings is None else rings
    sample.set({Key.MEASURED_FROM: measurement_sources(measurement, cells, rings)})
    sample.set_fingerprint(Part.CELLS, cells_fingerprint(cells))
    sample.set_fingerprint(Part.RINGS, rings_fingerprint(rings))


def test_changed_cells_or_rings_make_their_measurements_out_of_date(project):
    sample = measured_sample(project)
    measured = sample.measurements
    assert sample.out_of_date == frozenset()  # never measured with them
    measured_from(sample, "both")
    assert sample.out_of_date == frozenset()

    # Measured both: each table depends on the cells and the rings
    other = CELLS.copy()
    other[2, 2] = 1
    sample.set_fingerprint(Part.CELLS, cells_fingerprint(other))
    sample.layer_changed(Part.CELLS)
    assert sample.out_of_date == {CELLS_TABLE, RINGS_TABLE}
    # Kept: only measuring again replaces them
    assert sample.measurements is measured
    assert sample.dirty == {Part.METADATA, Part.CELLS}

    # Changed back: up to date again
    sample.set_fingerprint(Part.CELLS, cells_fingerprint(CELLS * 255))
    assert sample.out_of_date == frozenset()


def test_measurements_depend_on_what_was_measured(project):
    sample = measured_sample(project)
    measured_from(sample, "rings")
    other = CELLS.copy()
    other[2, 2] = 1

    sample.set_fingerprint(Part.CELLS, cells_fingerprint(other))
    assert sample.out_of_date == frozenset()

    # Other years, the same boundaries
    sample.set_fingerprint(Part.RINGS, rings_fingerprint(rings_of(year=2010)))
    assert sample.out_of_date == frozenset()

    moved = [[2.0, 0.0], [2.0, 3.0]]
    sample.set_fingerprint(Part.RINGS, rings_fingerprint(rings_of(moved)))
    assert sample.out_of_date == {RINGS_TABLE}

    # Without a layer, unknown: not out of date
    sample.set_fingerprint(Part.RINGS, None)
    assert sample.out_of_date == frozenset()


def test_a_sample_is_saved_unless_it_changed_meanwhile(project):
    write_metadata(project, "tree")
    sample = Sample(SamplePaths("tree"))
    sample.set({Key.SAMPLE_TYPE: "conifer"})
    snapshot = sample.snapshot()

    sample.set({Key.SAMPLE_TYPE: "broadleaf"})
    sample.saved(snapshot)
    assert sample.dirty == {Part.METADATA}

    snapshot = sample.snapshot()
    reported = []
    sample.changed.connect(lambda keys, part: reported.append(keys))
    # Found while saving: set, but not unsaved
    sample.saved(snapshot, {Key.REFERENCE_SERIES: "RAL16A"})
    assert not sample.is_unsaved and sample.stale == set()
    assert sample.metadata[Key.REFERENCE_SERIES] == "RAL16A"
    assert reported == [frozenset({Key.REFERENCE_SERIES})]


# -- Workspace --


def write_scan(project, stem):
    file = project / f"{stem}.scan.png"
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


def test_values_set_on_the_sample_are_mirrored_into_its_layers(
    project, make_napari_viewer
):
    """Before anyone else hears of the change, and only into the sample's
    data layers."""
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    sample = ws.sample = Sample(SamplePaths("tree"))
    own = ws.add_labels(Kind.CELLS, np.zeros((4, 4), dtype=np.uint8))
    other = ws.add_labels(Kind.CELLS_EDIT, np.zeros((4, 4), dtype=np.uint8))
    seen = []
    sample.changed.connect(
        lambda keys: seen.append(own.metadata.get("reference_series"))
    )

    sample.set({Key.REFERENCE_SERIES: "RAL16A"})

    assert own.metadata["reference_series"] == "RAL16A"
    assert "reference_series" not in other.metadata
    assert seen == ["RAL16A"]

    # A closed sample's changes go nowhere
    ws.sample = None
    sample.set({Key.REFERENCE_SERIES: "OTHER"})
    assert own.metadata["reference_series"] == "RAL16A"


def test_closing_the_sample_removes_its_generated_layers(
    project, make_napari_viewer
):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    ws.sample = Sample(SamplePaths("tree"))
    rings = ws.add_labels(Kind.RINGS, np.zeros((4, 4), dtype=np.uint8))
    ws.add_points(Kind.RINGS_YEARS, name="years")
    ws.add_shapes(Kind.CWT_CIRCLES, name="circles")
    # The editors' working layers are not generated: theirs to remove
    edit = ws.add_labels(Kind.CELLS_EDIT, np.zeros((4, 4), dtype=np.uint8))

    viewer.layers.remove(rings)

    assert ws.sample is None
    assert list(viewer.layers) == [edit]


def test_read_layers_start_saved_and_their_changes_are_the_samples(
    project, make_napari_viewer, sync_runner
):
    measured_sample(project)
    Image.fromarray(np.zeros((4, 4), dtype=np.uint8)).save(
        project / "tree.cells.png"
    )
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    ws.open(SamplePaths("tree"))
    sample = ws.sample
    sample.stale.clear()
    assert not ws.is_unsaved

    cells = ws.find(Kind.CELLS)
    cells.data = np.ones((4, 4), dtype=int)

    assert sample.dirty == {Part.CELLS}
    assert sample.stale == {Output.ANNOTATED_IMAGE}
    # The measurements are kept
    assert sample.measurements.cells is not None
    assert sample.measurements.cwt is not None
    assert sample.measurements.rings is not None


def test_ring_years_keep_the_rings_measured_their_boundaries_not(
    project, make_napari_viewer
):
    viewer = make_napari_viewer()
    ws = Workspace.of(viewer)
    sample = ws.sample = measured_sample(project)
    rings = ws.add_labels(
        Kind.RINGS, np.zeros((4, 4), dtype=np.uint8), features=rings_of()
    )
    table = sample.measurements.rings
    sample.set(
        {Key.MEASURED_FROM: measurement_sources("rings", rings=rings.features)}
    )

    rings.features = rings_of(year=2010)
    assert sample.out_of_date == frozenset()

    rings.features = rings_of([[2.0, 0.0], [2.0, 3.0]], year=2010)
    assert sample.out_of_date == {RINGS_TABLE}
    assert sample.measurements.rings is table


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

    def save():
        sample = ws.sample
        snapshot = ws.snapshot()
        outcome = run_job_sync(Job("save", save_sample, args=(snapshot,)))
        assert outcome.status is JobStatus.SUCCEEDED, outcome.error
        sample.saved(snapshot, outcome.result)

    sample = ws.sample = measured_sample(project)
    cells = ws.add_labels(Kind.CELLS, CELLS)
    # Rings as the plugin makes them (completed to the image's edges)
    features, _, _ = update_rings_geometries(rings_of(), 2000, (4, 4))
    rings = ws.add_labels(
        Kind.RINGS, np.zeros((4, 4), dtype=np.uint8), features=features
    )
    sample.set(
        {
            Key.MEASURED_FROM: measurement_sources(
                "both", cells.data, rings.features
            )
        }
    )
    save()

    # Read back: the same fingerprints
    sample = reopen()
    assert ws.find(Kind.CELLS) is not None and ws.find(Kind.RINGS) is not None
    assert sample.out_of_date == frozenset()

    edited = CELLS.copy()
    edited[3, 3] = 1
    ws.find(Kind.CELLS).data = edited
    assert sample.out_of_date == {CELLS_TABLE, RINGS_TABLE}
    save()
    # The out of date files are kept
    assert (project / "tree.cells_table.csv").exists()
    assert (project / "tree.rings_table.csv").exists()
    assert (project / "tree.cwt.json").exists()

    sample = reopen()
    assert sample.out_of_date == {CELLS_TABLE, RINGS_TABLE}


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
    cells = ws.add_labels(Kind.CELLS, np.zeros((4, 4), dtype=np.uint8))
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
