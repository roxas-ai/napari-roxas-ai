import pytest


@pytest.fixture(autouse=True)
def settings_without_patched_methods():
    """
    Undo what patching the settings singleton's methods leaves behind.

    ``monkeypatch.setattr(settings, "get", ...)`` on the instance restores,
    on undo, the bound method as an instance attribute: it then hides any
    later patch of ``SettingsManager.get`` on the class (other tests' order
    decided whether those patches worked).
    """
    yield
    from napari_roxas_ai._settings._settings_manager import SettingsManager

    instance = SettingsManager._instance
    if instance is None:
        return
    for name, value in list(vars(instance).items()):
        if getattr(value, "__self__", None) is instance and hasattr(
            SettingsManager, name
        ):
            delattr(instance, name)


@pytest.fixture(autouse=True)
def no_unanswered_dialogs(monkeypatch):
    """
    A message box no test answers would wait for a click and hang the run:
    it fails the test instead. Tests expecting one patch it themselves.
    """
    from qtpy.QtWidgets import QMessageBox

    def unanswered(*args, **kwargs):
        texts = [a for a in args if isinstance(a, str)]
        if args and isinstance(args[0], QMessageBox):
            texts.append(args[0].text())
        pytest.fail(f"Unanswered message box: {texts}", pytrace=False)

    for name in ("exec", "warning", "information", "question", "critical"):
        monkeypatch.setattr(QMessageBox, name, unanswered)

    # Setting the project directory doesn't convert it: test projects are
    # not stamped as current (test_legacy_conversion converts on purpose)
    import napari_roxas_ai._legacy_projects as legacy_projects

    monkeypatch.setattr(legacy_projects, "convert_if_old", lambda _dir: None)



@pytest.fixture(autouse=True)
def layers_drawn_from_the_sample(monkeypatch):
    """
    The scan, cells and rings layers show the sample: changing one but
    through the sample (``set_content`` / ``set``) fails the test.
    """
    from napari_roxas_ai._workspace import workspace

    changed = []
    monkeypatch.setattr(workspace, "_changed_outside", changed.append)
    yield
    if changed:
        names = sorted({layer.name for layer in changed})
        pytest.fail(
            f"Data layers changed outside the sample: {names}", pytrace=False
        )


@pytest.fixture
def sync_runner(monkeypatch):
    """
    Run background jobs inline (in the test thread) for the whole test.

    Widgets submitting jobs then behave synchronously: when the submitting
    call returns, the job and all its callbacks have run.
    """
    from napari_roxas_ai._job_runner import JobRunner, _runner

    runner = JobRunner(synchronous=True)
    monkeypatch.setattr(_runner, "_runner", runner)
    return runner


@pytest.fixture
def sample_data_dir(qapp):
    """
    The sample data directory, downloaded first if missing (it is an asset,
    no longer part of the repository).
    """
    from napari_roxas_ai._assets_files import SAMPLE_DATA, wait_for_assets

    assert wait_for_assets([SAMPLE_DATA]), "The sample data could not be downloaded"
    tables = SAMPLE_DATA.directory / "conifer_sample"
    if not (tables / "conifer_sample.rings.svg").exists():
        pytest.skip("The sample data archive still has the legacy layout")
    return SAMPLE_DATA.directory
