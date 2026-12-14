from napari.utils.notifications import show_info

from napari_roxas_ai._job_runner import JobHandle, get_runner
from napari_roxas_ai._jobs import Job, JobTag
from napari_roxas_ai._workspace import Workspace

from ._operations import save_sample


def start_saving(viewer) -> JobHandle | None:
    """
    Save the open sample in the background: what is unsaved, and the
    outputs that are stale.

    Returns the running save, or None when there is nothing to save.
    """
    workspace = Workspace.of(viewer)
    sample = workspace.sample
    if sample is None:
        show_info("No image is open.")
        return None
    if not sample.dirty and not sample.stale:
        show_info("Nothing to save.")
        return None

    snapshot = workspace.snapshot()

    def on_saved(values) -> None:
        sample.saved(snapshot, values)
        show_info(f"Saved {sample.name}.")

    return get_runner().submit(
        Job("Saving", save_sample, args=(snapshot,), tags={JobTag.SAVING}),
        on_result=on_saved,
    )
