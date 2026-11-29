"""Tags and notes editor for the displayed file."""
from __future__ import annotations

from PySide6.QtCore import QStringListModel, Qt, QTimer, Signal
from PySide6.QtWidgets import QCompleter, QLabel, QLineEdit, QPlainTextEdit, QVBoxLayout, QWidget

_SAVE_DELAY_MS = 600


def parse_tags(text: str) -> list[str]:
    """Comma-separated tags, trimmed, without blanks or repeats."""
    tags = []
    for t in text.split(","):
        t = t.strip()
        if t and t.lower() not in (x.lower() for x in tags):
            tags.append(t)
    return tags


class _TagCompleter(QCompleter):
    """Completes the tag being typed after the last comma."""

    def splitPath(self, path: str) -> list[str]:
        return [path.split(",")[-1].strip()]

    def pathFromIndex(self, index) -> str:
        done = [t.strip() for t in self.widget().text().split(",")[:-1] if t.strip()]
        return ", ".join(done + [super().pathFromIndex(index)]) + ", "


class FileNotesPanel(QWidget):
    """Edits one file's tags and note. `changed(file, tags, note)` fires
    shortly after an edit, or at once on `flush()` if one is pending."""

    changed = Signal(str, list, str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._file: str | None = None
        layout = QVBoxLayout(self)
        layout.setContentsMargins(4, 4, 4, 4)
        self.title = QLabel()
        layout.addWidget(self.title)

        self.tags_edit = QLineEdit()
        self.tags_edit.setPlaceholderText("Tags, comma-separated (e.g. good, hippocampus)")
        self._tag_model = QStringListModel()
        completer = _TagCompleter(self._tag_model, self)
        completer.setCaseSensitivity(Qt.CaseInsensitive)
        self.tags_edit.setCompleter(completer)
        layout.addWidget(self.tags_edit)

        self.note_edit = QPlainTextEdit()
        self.note_edit.setPlaceholderText("Notes about this section…")
        layout.addWidget(self.note_edit, 1)

        self._timer = QTimer(self)
        self._timer.setSingleShot(True)
        self._timer.setInterval(_SAVE_DELAY_MS)
        self._timer.timeout.connect(self._emit)
        # textChanged (not textEdited) so picking a completion counts too.
        self.tags_edit.textChanged.connect(lambda _: self._timer.start())
        self.tags_edit.editingFinished.connect(self.flush)
        self.note_edit.textChanged.connect(self._timer.start)
        self.set_file(None, [], "", [])

    def set_file(self, fname: str | None, tags: list[str], note: str, known_tags: list[str]):
        """Show `fname`'s tags and note, saving any pending edit first."""
        self.flush()
        self._file = fname
        self.title.setText(f"<b>{fname}</b>" if fname else "No file")
        self._tag_model.setStringList(sorted(known_tags, key=str.lower))
        for w in (self.tags_edit, self.note_edit):
            w.blockSignals(True)
            w.setEnabled(fname is not None)
        self.tags_edit.setText(", ".join(tags))
        self.note_edit.setPlainText(note)
        for w in (self.tags_edit, self.note_edit):
            w.blockSignals(False)

    def flush(self):
        if self._timer.isActive():
            self._timer.stop()
            self._emit()

    def _emit(self):
        if self._file is not None:
            self.changed.emit(self._file, parse_tags(self.tags_edit.text()), self.note_edit.toPlainText())
