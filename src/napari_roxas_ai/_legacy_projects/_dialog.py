"""
Converting a project made by an older version, when it is set as the project
directory: a modal dialog asks for the old file names (as older versions
let them be changed), converts the samples and tells what it did.

It is not optional: the dialog converts the project, or lets the user choose
another directory (the old project is then not converted, and is offered
for conversion again once the project directory changes to it).
"""

from pathlib import Path

from qtpy.QtCore import Qt, QTimer
from qtpy.QtWidgets import (
    QDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)
from superqt import QCollapsible

from napari_roxas_ai._job_runner import JobButton, JobHandle, get_runner
from napari_roxas_ai._saving._samples_saving_widget import SAVE_BUTTON_STYLE
from napari_roxas_ai._jobs import Job
from napari_roxas_ai._utils._project_files_events import (
    notify_project_files_changed,
)

from ._operations import (
    BACKUP_DIRECTORY,
    ConversionResult,
    LegacyNames,
    convert_project,
    samples_to_convert,
)

TITLE = "Convert a project from an older version"
INTRO = (
    "This project was made by an older version of ROXAS AI. Its samples "
    "are converted to today's files before it can be used.\n\n"
    "If your version used other file names, enter them under "
    "\"Old file names\".\nIf you don't know what this is, leave the defaults."
)


def convert_if_old(directory) -> None:
    """Convert the project ``directory`` if it holds samples of an older
    version (the settings listener on ``project_directory``)."""
    if not directory or not Path(directory).is_dir():
        return
    if not samples_to_convert(directory, LegacyNames()):
        return
    ConversionDialog(directory, parent=_main_window()).exec()


def _main_window():
    """The napari window, the parent of the dialog: it takes napari's style
    from it (None without viewer)."""
    import napari

    viewer = napari.current_viewer()
    return viewer.window._qt_window if viewer is not None else None


class ConversionDialog(QDialog):
    def __init__(self, directory, parent=None):
        super().__init__(parent)
        self.directory = Path(directory)
        self.result_: ConversionResult | None = None
        self._running = False
        self._done = False
        self.setWindowTitle(TITLE)
        self.setModal(True)
        self.setMinimumWidth(450)

        layout = QVBoxLayout(self)
        self._intro = QLabel(INTRO)
        self._intro.setWordWrap(True)
        layout.addWidget(self._intro)

        # Collapsed: by default nobody changes them
        body = QWidget()
        form = QFormLayout(body)
        defaults = LegacyNames()
        self._fields: dict[str, QLineEdit] = {}
        for name, suffix in defaults.as_dict().items():
            field = QLineEdit(suffix)
            field.textChanged.connect(self._recount)
            form.addRow(defaults.labels[name], field)
            self._fields[name] = field
        self._names = QCollapsible("Old file names")
        self._names.setDuration(0)
        self._names.addWidget(body)
        # Opened, the dialog grows by itself; closed again, it shrinks back
        self._names.toggled.connect(self._fit_if_collapsed)
        layout.addWidget(self._names)

        self._count = QLabel()
        layout.addWidget(self._count)
        backup = self.directory / BACKUP_DIRECTORY
        self._backup = QLabel(
            f"The files it replaces are kept in a zip in {backup}."
        )
        self._backup.setWordWrap(True)
        layout.addWidget(self._backup)

        self._summary = QLabel()
        self._summary.setWordWrap(False)
        self._summary.setTextInteractionFlags(Qt.TextSelectableByMouse)
        self._summary.setVisible(False)
        layout.addWidget(self._summary)
        # The failures: scrolled, so the dialog doesn't grow with them
        self._errors = QPlainTextEdit()
        self._errors.setReadOnly(True)
        self._errors.setLineWrapMode(QPlainTextEdit.NoWrap)
        self._errors.setMaximumHeight(150)
        self._errors.setVisible(False)
        layout.addWidget(self._errors)

        # Below each other: the convert button shows the progress in its
        # place, as all the job buttons
        self._convert_button = JobButton(
            start=self._convert, text="Convert", cancellable=False
        )
        self._convert_button._button.native.setStyleSheet(SAVE_BUTTON_STYLE)
        layout.addWidget(self._convert_button.native)
        self._other_button = QPushButton("Choose another directory")
        # Closing the dialog is choosing another directory too (reject)
        self._other_button.clicked.connect(self.reject)
        layout.addWidget(self._other_button)
        self._close_button = QPushButton("Close")
        self._close_button.clicked.connect(self.accept)
        self._close_button.setVisible(False)
        layout.addWidget(self._close_button)

        self._recount()

    @property
    def names(self) -> LegacyNames:
        return LegacyNames(
            **{name: field.text() for name, field in self._fields.items()}
        )

    def _recount(self, _text=None) -> None:
        if not all(field.text() for field in self._fields.values()):
            self._count.setText("Enter every file name.")
            self._convert_button.enabled = False
            return
        count = len(samples_to_convert(self.directory, self.names))
        self._count.setText(
            f"{count} sample(s) of {self.directory} to convert."
        )
        self._convert_button.enabled = count > 0

    def _convert(self) -> JobHandle:
        self._running = True
        for widget in (self._names, self._other_button):
            widget.setEnabled(False)
        handle = get_runner().submit(
            Job(
                "Converting project",
                convert_project,
                args=(self.directory, self.names),
            )
        )
        handle.connect(
            on_result=self._on_converted,
            on_error=self._on_failed,
            on_finished=self._on_finished,
        )
        return handle

    def _fit_if_collapsed(self, *_args) -> None:
        # Not when opened: resizing then asked Windows for the height before
        # the opening (a geometry warning on some screens)
        if not self._names.isExpanded():
            self._fit()

    def _fit(self) -> None:
        # Once the layout took the change
        QTimer.singleShot(0, self.adjustSize)

    def _on_converted(self, result: ConversionResult) -> None:
        self.result_ = result
        self._show_summary(summary_text(result), errors_text(result))

    def _on_failed(self, error: BaseException) -> None:
        self._show_summary("The conversion failed.", str(error))

    def _on_finished(self, _handle) -> None:
        self._running = False
        notify_project_files_changed(self.directory, source=self)

    def _show_summary(self, text: str, errors: str = "") -> None:
        self._intro.setVisible(False)
        self._names.setVisible(False)
        self._count.setVisible(False)
        self._backup.setVisible(False)
        self._summary.setText(text)
        self._summary.setVisible(True)
        self._errors.setPlainText(errors)
        self._errors.setVisible(bool(errors))
        self._convert_button.visible = False
        self._other_button.setVisible(False)
        self._close_button.setVisible(True)
        self._done = True
        self._fit()

    def reject(self) -> None:
        """Closing (Escape, the window's close button, "Choose another
        directory"): before converting, the project isn't used and another
        directory is chosen; while converting, nothing (it can't be
        interrupted); afterwards, it closes."""
        if self._running:
            return
        super().reject()
        if not self._done:
            # Deferred: the directory dialog opens once this one is closed
            from napari_roxas_ai._project_directory import (
                open_project_directory_dialog,
            )

            QTimer.singleShot(0, open_project_directory_dialog)


def summary_text(result: ConversionResult) -> str:
    text = f"{len(result.converted)} sample(s) converted"
    if result.failed:
        text += f", {len(result.failed)} failed (left as they were)"
    text += "."
    if result.project_files:
        text += f"\n{len(result.project_files)} crossdating file(s) renamed."
    if result.backup is not None:
        text += (
            f"\nThe replaced files are in {BACKUP_DIRECTORY}/"
            f"{result.backup.name}."
        )
    return text


def errors_text(result: ConversionResult) -> str:
    return "\n".join(f"{name}: {why}" for name, why in result.failed)
