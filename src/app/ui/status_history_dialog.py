from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime

from PySide6.QtCore import Signal
from PySide6.QtGui import QColor, QFont, QTextCharFormat, QTextCursor
from PySide6.QtWidgets import (
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QStatusBar,
    QTextEdit,
    QVBoxLayout,
)

from app.ui.responsive import fit_dialog_size, scaled_px

__all__ = [
    "STATUS_MESSAGE_COLORS",
    "StatusHistoryDialog",
    "StatusMessageEntry",
    "StatusMessageLog",
    "classify_status_message",
    "deserialize_status_entries",
    "serialize_status_entries",
]

STATUS_MESSAGE_COLORS = {
    "error": "#f87171",
    "warning": "#facc15",
    "info": "#ffffff",
}

ERROR_MARKERS = (
    "error",
    "failed",
    "failure",
    "cannot",
    "invalid",
    "not found",
    "missing",
    "corrupt",
    "conflict",
    "unavailable",
    "could not",
    "problem",
)

WARNING_MARKERS = (
    "warning",
    "warn",
    "skipped",
    "nothing to",
    "no events",
    "no shot events",
    "no detections",
    "not in this project",
    "select an event",
    "cancelled",
    "already",
    "not available",
    "busy",
    "require",
    "multiple ",
)


def classify_status_message(message: str) -> str:
    lowered = message.lower()
    if any(marker in lowered for marker in ERROR_MARKERS):
        return "error"
    if lowered.startswith("no ") or any(marker in lowered for marker in WARNING_MARKERS):
        return "warning"
    return "info"


@dataclass(frozen=True, slots=True)
class StatusMessageEntry:
    timestamp: datetime
    message: str


def serialize_status_entries(
    entries: tuple[StatusMessageEntry, ...] | list[StatusMessageEntry],
) -> list[dict[str, str]]:
    return [
        {"timestamp": entry.timestamp.isoformat(timespec="seconds"), "message": entry.message}
        for entry in entries
    ]


def deserialize_status_entries(records: object) -> list[StatusMessageEntry]:
    entries: list[StatusMessageEntry] = []
    if not isinstance(records, list):
        return entries
    for item in records:
        if not isinstance(item, dict):
            continue
        timestamp = item.get("timestamp")
        message = item.get("message")
        if not isinstance(timestamp, str) or not isinstance(message, str) or not message.strip():
            continue
        try:
            parsed = datetime.fromisoformat(timestamp)
        except ValueError:
            continue
        if parsed.tzinfo is not None:
            parsed = parsed.astimezone().replace(tzinfo=None)
        entries.append(StatusMessageEntry(timestamp=parsed, message=message))
    return entries


class StatusMessageLog(QStatusBar):
    messageRecorded = Signal(object)
    historyCleared = Signal()
    historyReplaced = Signal()

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self._entries: list[StatusMessageEntry] = []

    @property
    def entries(self) -> tuple[StatusMessageEntry, ...]:
        return tuple(self._entries)

    def showMessage(self, message: str, timeout: int = 0) -> None:
        text = str(message)
        if text.strip():
            entry = StatusMessageEntry(timestamp=datetime.now(), message=text)
            self._entries.append(entry)
            self.messageRecorded.emit(entry)
        super().showMessage(message, timeout)

    def set_entries(self, entries: list[StatusMessageEntry]) -> None:
        self._entries = list(entries)
        self.historyReplaced.emit()

    def clear_history(self) -> None:
        if not self._entries:
            return
        self._entries.clear()
        self.historyCleared.emit()


class StatusHistoryDialog(QDialog):
    def __init__(self, log: StatusMessageLog, parent=None) -> None:
        super().__init__(parent)
        self._log = log
        self.setWindowTitle("Status Message History")
        fit_dialog_size(self, 820, 460, minimum_width=640, minimum_height=360)

        layout = QVBoxLayout(self)
        self.info_label = QLabel(
            "Messages shown in the bottom-left status bar are recorded here for this session.",
            self,
        )
        self.info_label.setWordWrap(True)
        layout.addWidget(self.info_label)

        self.summary_label = QLabel(self)
        layout.addWidget(self.summary_label)

        self.log_view = QTextEdit(self)
        self.log_view.setReadOnly(True)
        self.log_view.setLineWrapMode(QTextEdit.LineWrapMode.WidgetWidth)
        radius = max(4, scaled_px(6, self))
        self.log_view.setStyleSheet(
            "QTextEdit { background-color: #111827; color: #ffffff; "
            f"border: 1px solid #334155; border-radius: {radius}px; }}"
        )
        layout.addWidget(self.log_view, 1)

        buttons = QHBoxLayout()
        self.clear_button = QPushButton("Clear History", self)
        self.clear_button.setToolTip("Remove all recorded status messages from this session")
        self.close_button = QPushButton("Close", self)
        buttons.addWidget(self.clear_button)
        buttons.addStretch(1)
        buttons.addWidget(self.close_button)
        layout.addLayout(buttons)

        self.clear_button.clicked.connect(self._log.clear_history)
        self.close_button.clicked.connect(self.close)
        self._log.messageRecorded.connect(self._append_entry)
        self._log.historyCleared.connect(self._clear_view)
        self._log.historyReplaced.connect(self._rebuild_view)
        for entry in self._log.entries:
            self._append_entry(entry)
        self._update_summary()

    @property
    def messages(self) -> tuple[StatusMessageEntry, ...]:
        return self._log.entries

    def _append_entry(self, entry: StatusMessageEntry) -> None:
        severity = classify_status_message(entry.message)
        text_format = QTextCharFormat()
        text_format.setForeground(QColor(STATUS_MESSAGE_COLORS[severity]))
        if severity == "error":
            text_format.setFontWeight(QFont.Weight.Bold)
        timestamp = entry.timestamp.strftime("%Y-%m-%d %H:%M:%S")
        line = f"[{timestamp}] {entry.message}"
        cursor = self.log_view.textCursor()
        cursor.movePosition(QTextCursor.MoveOperation.End)
        if not self.log_view.document().isEmpty():
            cursor.insertBlock()
        cursor.insertText(line, text_format)
        self.log_view.setTextCursor(cursor)
        self.log_view.ensureCursorVisible()
        self._update_summary()

    def _rebuild_view(self) -> None:
        self.log_view.clear()
        for entry in self._log.entries:
            self._append_entry(entry)
        self._update_summary()

    def _clear_view(self) -> None:
        self.log_view.clear()
        self._update_summary()

    def _update_summary(self) -> None:
        count = len(self._log.entries)
        suffix = "message" if count == 1 else "messages"
        self.summary_label.setText(f"{count} {suffix} recorded.")
        self.clear_button.setEnabled(count > 0)
