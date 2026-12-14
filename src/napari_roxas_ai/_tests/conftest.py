import pytest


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
