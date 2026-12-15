from napari.utils.notifications import show_info

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._workspace import Workspace, files_to_save

from ._operations import save_sample


def start_saving(viewer) -> JobHandle | None:
    """
    Save the open sample in the background: the files that Save writes or
    draws (see ``_workspace.files``).

    Returns the running save, or None when there is nothing to save.
    """
    workspace = Workspace.of(viewer)
    sample = workspace.sample
    if sample is None:
        show_info("No image is open.")
        return None
    snapshot = workspace.snapshot()
    if not files_to_save(snapshot):
        show_info("Nothing to save.")
        return None

    def on_saved(result) -> None:
        sample.saved(result)
        show_info(f"Saved {sample.name}.")

    return get_runner().submit(
        Job("Saving", save_sample, args=(snapshot,), tags={JobTag.SAVING}),
        on_result=on_saved,
    )
