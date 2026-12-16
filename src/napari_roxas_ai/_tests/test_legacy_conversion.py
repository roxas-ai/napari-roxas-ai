"""Projects made by an older version are converted to today's files."""

import json
import zipfile

import numpy as np
import pandas as pd
import pytest
from PIL import Image

from napari_roxas_ai._jobs import run_to_end
from napari_roxas_ai._legacy_projects import (
    LegacyNames,
    convert_project,
    samples_to_convert,
)
from napari_roxas_ai._legacy_projects import _dialog
from napari_roxas_ai._utils._rings_geometry import rings_features
from napari_roxas_ai._settings import DEFAULT_SETTINGS, SettingsManager
from napari_roxas_ai import __version__
from napari_roxas_ai._workspace import (
    METADATA,
    RINGS,
    RINGS_TABLE,
    Key,
    Sample,
    SampleMetadata,
    SamplePaths,
    file_states,
    files,
)
from napari_roxas_ai._workspace.file_names import CROSSDATING, SCAN_SUFFIX
from napari_roxas_ai._workspace.files import FileState

HEIGHT, WIDTH = 60, 80
# Rows, columns: across the image
BOUNDARIES = [
    [[20, 0], [20, WIDTH - 1]],
    [[40, 0], [40, WIDTH - 1]],
]


def old_sample(directory, name="sample", rings=".rings.tif",
               rings_table=".rings_table.csv", measured=True, cells=".cells.png"):
    """A sample as an older version saved it."""
    base = directory / name
    Image.fromarray(np.zeros((HEIGHT, WIDTH, 3), np.uint8)).save(
        f"{base}.scan.jpg"
    )
    cells_image = np.zeros((HEIGHT, WIDTH), np.uint8)
    cells_image[5:10, 5:10] = 255
    Image.fromarray(cells_image).save(f"{base}{cells}")
    Image.fromarray(np.zeros((HEIGHT, WIDTH), np.uint8)).save(f"{base}{rings}")
    table = {"RBXY": [str(b) for b in BOUNDARIES], "YEAR": [2001, 2002]}
    if measured:
        table["MRW"] = [10.0, 20.0]
    pd.DataFrame(table).to_csv(
        f"{base}{rings_table}", sep=";", index=False, encoding="utf-8-sig"
    )
    # Measured: the cells table and CWT circles (old default names)
    pd.DataFrame({"ID": [name, name], "CID": [1, 2], "LA": [5.0, 6.0]}).to_csv(
        f"{base}.cells_table.csv", sep=";", index=False, encoding="utf-8-sig"
    )
    (directory / f"{name}.cwt.json").write_text(
        json.dumps({"sample_name": name, "circles": []})
    )
    metadata = {
        "sample_name": name,
        "sample_type": "conifer",
        "sample_scale": 2.0,
        "sample_geometry": "linear",
        "sample_stem_path": str(base),
    }
    (directory / f"{name}.metadata.json").write_text(json.dumps(metadata))
    return base


def converted(directory, names=None):
    return run_to_end(convert_project(directory, names))


def backed_up(result):
    with zipfile.ZipFile(result.backup) as archive:
        return set(archive.namelist())


def test_an_old_sample_is_found_and_a_current_project_is_not(tmp_path):
    # Current: stamped by a current version
    old_sample(tmp_path)
    current = tmp_path / "current"
    current.mkdir()
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(
        current / "s.scan.jpg"
    )
    (current / "s.metadata.json").write_text(
        json.dumps({"files_version": __version__})
    )

    assert [b.name for b in samples_to_convert(tmp_path, LegacyNames())] == [
        "sample"
    ]
    assert samples_to_convert(current, LegacyNames()) == []


def test_an_old_sample_is_converted(tmp_path):
    base = old_sample(tmp_path)
    # Drawn by the older version: kept as they are, recorded
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(
        tmp_path / "sample_annotated.jpg"
    )
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(
        tmp_path / "sample_ReferenceSeries.jpg"
    )

    result = converted(tmp_path)

    assert [name for name, _ in result.converted] == ["sample"]
    assert result.failed == []
    paths = SamplePaths(base.as_posix())
    rings = RINGS.read(paths)
    # Normalized, as every rings file is kept (completed to the edges)
    expected = rings_features(
        pd.DataFrame({"RBXY": BOUNDARIES}), 2002, (HEIGHT, WIDTH)
    )["RBXY"].tolist()
    assert [np.asarray(b).tolist() for b in rings.boundaries] == expected
    table = RINGS_TABLE.read(paths)
    assert "RBXY" not in table.columns
    assert table["MRW"].tolist() == [10.0, 20.0]
    assert not (tmp_path / "sample.rings.tif").exists()
    assert {
        "sample.rings.tif",
        "sample.metadata.json",
        "sample.rings_table.csv",
    } <= backed_up(result)

    metadata = json.loads(paths.metadata.read_text(encoding="utf-8-sig"))
    assert metadata["spatial_resolution"] == 2.0
    assert metadata["meas_geometry"] == "linear"
    assert "sample_stem_path" not in metadata
    assert "sample_scale" not in metadata

    sample = run_to_end(Sample.read(paths))
    states = {
        file.name: status.state
        for file, status in file_states(sample.snapshot())
    }
    for name in (
        "cells",
        "rings",
        "cells_table",
        "cwt",
        "rings_table",
        "annotated_image",
        "reference_plot",
    ):
        assert states[name] is FileState.SAVED, (name, states)

    assert samples_to_convert(tmp_path, LegacyNames()) == []


def test_a_sample_never_measured_keeps_no_rings_table(tmp_path):
    base = old_sample(tmp_path, measured=False)

    result = converted(tmp_path)

    assert result.failed == []
    assert not SamplePaths(base.as_posix()).rings_table.exists()
    assert RINGS.read(SamplePaths(base.as_posix())) is not None


def test_the_tab_separated_rings_table_is_converted(tmp_path):
    base = old_sample(tmp_path)
    (tmp_path / "sample.rings_table.csv").unlink()
    pd.DataFrame(
        {
            "boundary_coordinates": [str(b) for b in BOUNDARIES],
            "ring_year": [2001, 2002],
            "ring_angle_width": [1.0, 2.0],
        }
    ).to_csv(f"{base}.rings_table.txt", sep="\t", index=False)

    result = converted(tmp_path)

    assert result.failed == []
    paths = SamplePaths(base.as_posix())
    assert len(RINGS.read(paths).boundaries) == 2
    assert RINGS_TABLE.read(paths)["MRW"].tolist() == [1.0, 2.0]
    assert not (tmp_path / "sample.rings_table.txt").exists()


def test_files_under_other_names_are_renamed(tmp_path):
    base = old_sample(
        tmp_path,
        rings=".myrings.tif",
        rings_table=".myrings.csv",
        cells=".mycells.png",
    )
    names = LegacyNames(
        rings=".myrings.tif", rings_table=".myrings.csv", cells=".mycells.png"
    )
    assert samples_to_convert(tmp_path, LegacyNames()) != []

    result = converted(tmp_path, names)

    assert result.failed == []
    paths = SamplePaths(base.as_posix())
    assert paths.cells.exists() and RINGS.read(paths) is not None
    assert not (tmp_path / "sample.mycells.png").exists()
    assert not (tmp_path / "sample.myrings.tif").exists()
    assert samples_to_convert(tmp_path, names) == []


def test_a_failing_sample_is_reported_and_the_others_converted(tmp_path):
    old_sample(tmp_path, name="good")
    old_sample(tmp_path, name="bad")
    (tmp_path / "bad.rings_table.csv").write_text("RBXY\nnot a list\n")
    before = {
        path.name: path.read_bytes()
        for path in tmp_path.glob("bad.*")
    }

    result = converted(tmp_path)

    assert [name for name, _ in result.converted] == ["good"]
    assert [name for name, _ in result.failed] == ["bad"]
    after = {
        path.name: path.read_bytes()
        for path in tmp_path.glob("bad.*")
    }
    assert after == before


# -- The dialog --


@pytest.fixture
def settings(tmp_path, monkeypatch):
    path = tmp_path / "settings.json"
    path.write_text(json.dumps(DEFAULT_SETTINGS), encoding="utf-8")
    monkeypatch.setattr(SettingsManager, "_instance", None)
    monkeypatch.setattr(SettingsManager, "_settings_file", path)
    manager = SettingsManager()
    manager.add_listener("project_directory", _dialog.convert_if_old)
    return manager


@pytest.fixture
def shown(monkeypatch):
    """The dialogs shown (``dialogs``), each answered by ``answer`` instead
    of a user."""

    class Shown:
        dialogs = []

        @staticmethod
        def answer(dialog):
            return None

    def exec_(dialog):
        Shown.dialogs.append(dialog)
        return Shown.answer(dialog)

    monkeypatch.setattr(_dialog.ConversionDialog, "exec", exec_)
    return Shown


def test_setting_an_old_project_converts_it(
    qapp, tmp_path, settings, shown, sync_runner
):
    project = tmp_path / "project"
    project.mkdir()
    old_sample(project)
    shown.answer = lambda dialog: dialog._convert_button.press()

    settings.set("project_directory", str(project))

    assert len(shown.dialogs) == 1
    assert shown.dialogs[0].result_ is not None
    assert [n for n, _ in shown.dialogs[0].result_.converted] == ["sample"]
    assert not (project / "sample.rings.tif").exists()


def test_setting_the_same_directory_again_asks_nothing(
    qapp, tmp_path, settings, shown
):
    # Only a new project directory is converted
    project = tmp_path / "project"
    project.mkdir()
    old_sample(project)

    settings.set("project_directory", str(project))
    settings.set("project_directory", str(project))

    assert len(shown.dialogs) == 1


@pytest.mark.parametrize(
    "leave",
    [
        lambda dialog: dialog._other_button.click(),
        # The window's close button (Qt rejects a shown dialog)
        lambda dialog: (dialog.show(), dialog.close()),
    ],
    ids=["choose another directory", "close"],
)
def test_leaving_the_dialog_leaves_the_project_and_asks_for_another(
    qapp, tmp_path, settings, shown, monkeypatch, leave
):
    project = tmp_path / "project"
    project.mkdir()
    old_sample(project)
    deferred = []
    monkeypatch.setattr(
        _dialog.QTimer, "singleShot", lambda _ms, call: deferred.append(call)
    )
    shown.answer = leave

    settings.set("project_directory", str(project))

    assert len(shown.dialogs) == 1
    assert [call.__name__ for call in deferred] == [
        "open_project_directory_dialog"
    ]
    assert (project / "sample.rings.tif").exists()
    assert not (project / "roxas_backup").exists()


def test_closing_after_converting_asks_for_nothing(
    qapp, tmp_path, settings, shown, monkeypatch, sync_runner
):
    project = tmp_path / "project"
    project.mkdir()
    old_sample(project)
    deferred = []
    monkeypatch.setattr(
        _dialog.QTimer, "singleShot", lambda _ms, call: deferred.append(call)
    )

    def convert_then_close(dialog):
        dialog.show()
        dialog._convert_button.press()
        dialog.close()

    shown.answer = convert_then_close

    settings.set("project_directory", str(project))

    assert "open_project_directory_dialog" not in [
        call.__name__ for call in deferred
    ]
    assert not (project / "sample.rings.tif").exists()


def test_a_current_project_shows_no_dialog(qapp, tmp_path, settings, shown):
    project = tmp_path / "project"
    project.mkdir()
    (project / "s.metadata.json").write_text(
        json.dumps({"files_version": __version__})
    )

    settings.set("project_directory", str(project))

    assert shown.dialogs == []


def test_a_failing_sample_leaves_a_sample_named_like_it_converted(tmp_path):
    # Converted at the same time: s1's cleanup must not touch s10's files
    old_sample(tmp_path, name="s1")
    old_sample(tmp_path, name="s10")
    (tmp_path / "s1.rings_table.csv").write_text("RBXY\nnot a list\n")

    result = converted(tmp_path)

    assert [name for name, _ in result.converted] == ["s10"]
    assert [name for name, _ in result.failed] == ["s1"]
    paths = SamplePaths((tmp_path / "s10").as_posix())
    assert paths.rings.exists() and paths.rings_table.exists()
    assert (tmp_path / "s1.rings.tif").exists()


def test_a_converted_sample_is_stamped_and_skipped_from_then_on(tmp_path):
    base = old_sample(tmp_path)
    converted(tmp_path)
    metadata_path = SamplePaths(base.as_posix()).metadata
    metadata = json.loads(metadata_path.read_text(encoding="utf-8-sig"))
    assert metadata["files_version"] == __version__

    # Stamped: its files are not looked at (an old-looking file is left)
    Image.fromarray(np.zeros((4, 4), np.uint8)).save(f"{base}.rings.tif")
    assert samples_to_convert(tmp_path, LegacyNames()) == []

    # Stamped by an older version: looked at
    metadata["files_version"] = "0.2.2"
    metadata_path.write_text(json.dumps(metadata))
    assert samples_to_convert(tmp_path, LegacyNames()) != []


def test_the_stamp_is_not_part_of_the_sample(tmp_path):
    # Written with the file: the saved sample doesn't differ from its file
    paths = SamplePaths((tmp_path / "s").as_posix())
    metadata = SampleMetadata.from_json({"sample_name": "s"})
    METADATA.write(paths, metadata)

    read = METADATA.read(paths)
    assert read.get(Key.FILES_VERSION) == __version__
    assert read.fingerprint() == metadata.fingerprint()


def test_an_unstamped_sample_without_old_files_is_only_stamped(tmp_path):
    (tmp_path / "s.metadata.json").write_text(json.dumps({"sample_name": "s"}))
    Image.fromarray(np.zeros((4, 4, 3), np.uint8)).save(tmp_path / "s.scan.jpg")

    result = converted(tmp_path)

    assert [name for name, _ in result.converted] == ["s"]
    metadata = json.loads((tmp_path / "s.metadata.json").read_text())
    assert metadata == {"sample_name": "s", "files_version": __version__}
    assert samples_to_convert(tmp_path, LegacyNames()) == []


def test_files_get_todays_names(tmp_path):
    base = old_sample(tmp_path)
    (tmp_path / "sample_ReferenceSeries.jpg").write_bytes(b"old plot")
    (tmp_path / "ref.crossdating.txt").write_text("YEAR\tA\n2000\t1\n")

    result = converted(tmp_path)

    paths = SamplePaths(base.as_posix())
    assert paths.rings_table.exists()  # renamed, then rewritten
    assert list(tmp_path.glob(f"sample{SCAN_SUFFIX}.*"))
    assert not (tmp_path / "sample.scan.jpg").exists()
    assert not (tmp_path / "sample_ReferenceSeries.jpg").exists()
    assert paths.reference_plot.read_bytes() == b"old plot"
    assert (tmp_path / f"ref{CROSSDATING}").exists()
    assert result.project_files == [f"ref.crossdating.txt → ref{CROSSDATING}"]
    # The plot is recorded against the crossdating files as renamed
    record = json.loads(paths.metadata.read_text())["built_from"]
    assert record["reference_plot"]["crossdating"] == (
        files.CROSSDATING_FILES.fingerprint(paths)
    )
    assert {"sample_ReferenceSeries.jpg", "ref.crossdating.txt"} <= (
        backed_up(result)
    )
