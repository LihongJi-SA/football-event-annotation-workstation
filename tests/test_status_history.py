from __future__ import annotations

import re
import shutil
from datetime import datetime
from pathlib import Path

from PySide6.QtWidgets import QApplication, QTextEdit

from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from app.ui.status_history_dialog import (
    STATUS_MESSAGE_COLORS,
    StatusHistoryDialog,
    StatusMessageEntry,
    StatusMessageLog,
    classify_status_message,
    deserialize_status_entries,
    serialize_status_entries,
)
from tests.test_main_window_events import open_project, wait_idle


def view_lines(dialog: StatusHistoryDialog) -> list[str]:
    return dialog.log_view.toPlainText().splitlines()


def line_messages(dialog: StatusHistoryDialog) -> list[str]:
    return [line.split("] ", 1)[1] for line in view_lines(dialog)]


def line_color(dialog: StatusHistoryDialog, index: int) -> str:
    block = dialog.log_view.document().findBlockByNumber(index)
    fragment = block.begin().fragment()
    return fragment.charFormat().foreground().color().name()


def test_status_message_log_records_nonempty_messages_and_clears(qtbot) -> None:
    log = StatusMessageLog()
    qtbot.addWidget(log)
    recorded: list[object] = []
    cleared: list[bool] = []
    log.messageRecorded.connect(recorded.append)
    log.historyCleared.connect(lambda: cleared.append(True))

    log.showMessage("First notice", 3000)
    log.showMessage("")
    log.showMessage("Second notice", 6000)

    assert log.currentMessage() == "Second notice"
    assert [entry.message for entry in log.entries] == ["First notice", "Second notice"]
    assert [entry.message for entry in recorded] == ["First notice", "Second notice"]
    assert all(entry.timestamp is not None for entry in log.entries)
    assert cleared == []

    log.clear_history()
    assert log.entries == ()
    assert cleared == [True]

    log.showMessage("After clear", 1000)
    assert [entry.message for entry in log.entries] == ["After clear"]


def test_status_history_dialog_uses_colored_newline_lines_and_full_timestamps(qtbot) -> None:
    assert classify_status_message("Save failed: disk full") == "error"
    assert classify_status_message("Cannot save: To coordinates: is required") == "error"
    assert classify_status_message("No events to save.") == "warning"
    assert classify_status_message("Live processing is already running.") == "warning"
    assert classify_status_message("Saved event #1 (pass, 00:01).") == "info"

    log = StatusMessageLog()
    qtbot.addWidget(log)
    log.showMessage("Saved event #1.", 2000)
    dialog = StatusHistoryDialog(log)
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()

    assert dialog.windowTitle() == "Status Message History"
    assert isinstance(dialog.log_view, QTextEdit)
    assert dialog.log_view.isReadOnly() is True
    assert not hasattr(dialog, "table")
    assert dialog.summary_label.text() == "1 message recorded."
    assert dialog.clear_button.isEnabled() is True
    lines = view_lines(dialog)
    assert len(lines) == 1
    assert lines[0].endswith("Saved event #1.")
    assert re.match(r"^\[\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}\] ", lines[0])
    assert "..." not in lines[0]
    assert line_color(dialog, 0) == STATUS_MESSAGE_COLORS["info"]

    log.showMessage("Save failed: disk full", 8000)
    log.showMessage("No events to save.", 4000)
    QApplication.processEvents()
    lines = view_lines(dialog)
    assert len(lines) == 3
    assert line_messages(dialog) == [
        "Saved event #1.",
        "Save failed: disk full",
        "No events to save.",
    ]
    assert all("..." not in line for line in lines)
    assert line_color(dialog, 1) == STATUS_MESSAGE_COLORS["error"]
    assert line_color(dialog, 2) == STATUS_MESSAGE_COLORS["warning"]
    assert dialog.summary_label.text() == "3 messages recorded."
    assert [entry.message for entry in dialog.messages] == [
        "Saved event #1.",
        "Save failed: disk full",
        "No events to save.",
    ]

    dialog.clear_button.click()
    QApplication.processEvents()
    assert view_lines(dialog) == []
    assert dialog.summary_label.text() == "0 messages recorded."
    assert dialog.clear_button.isEnabled() is False
    assert log.entries == ()

    log.showMessage("Replacement message", 2000)
    QApplication.processEvents()
    assert line_messages(dialog) == ["Replacement message"]


def test_main_window_toolbar_opens_status_history_dialog_with_recorded_messages(
    qtbot, tmp_path: Path
) -> None:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        actions = window.main_toolbar.actions()
        assert window.status_history_action not in actions
        assert window.status_history_action in window.tools_menu.actions()
        assert window.status_history_action.text() == "Status Log..."
        assert actions[3] is window.config_action
        assert actions[4] is window.match_queue_action
        assert window.tools_button.menu() is window.tools_menu
        assert window.statusBar() is window.status_message_log
        assert "Not connected to a project." in [
            entry.message for entry in window.status_message_log.entries
        ]

        window.statusBar().showMessage("First toolbar message", 4000)
        window.statusBar().showMessage("Second toolbar message", 8000)
        window.status_history_action.trigger()
        QApplication.processEvents()
        dialog = window.status_history_dialog
        assert dialog is not None
        assert dialog.isVisible() is True
        messages = line_messages(dialog)
        assert "Not connected to a project." in messages
        assert messages[-2:] == ["First toolbar message", "Second toolbar message"]

        window.statusBar().showMessage("Live status update", 5000)
        QApplication.processEvents()
        assert line_messages(dialog)[-1] == "Live status update"

        dialog.close()
        QApplication.processEvents()
        assert window.status_history_dialog is None

        window.statusBar().showMessage("Third toolbar message", 5000)
        window.status_history_action.trigger()
        QApplication.processEvents()
        reopened = window.status_history_dialog
        assert reopened is not None
        reopened_messages = line_messages(reopened)
        assert reopened_messages[-1] == "Third toolbar message"
        assert "Live status update" in reopened_messages

        reopened.clear_button.click()
        QApplication.processEvents()
        assert view_lines(reopened) == []
        reopened.close()
        QApplication.processEvents()
    finally:
        window.close()
        QApplication.processEvents()


def test_status_entry_serialization_roundtrip_skips_invalid_records() -> None:
    entries = [
        StatusMessageEntry(timestamp=datetime(2026, 12, 24, 9, 8, 7), message="Saved event #1."),
        StatusMessageEntry(timestamp=datetime(2026, 12, 24, 9, 9, 0), message="Save failed: disk"),
    ]
    records = serialize_status_entries(entries)
    assert records == [
        {"timestamp": "2026-12-24T09:08:07", "message": "Saved event #1."},
        {"timestamp": "2026-12-24T09:09:00", "message": "Save failed: disk"},
    ]
    assert deserialize_status_entries(records) == entries
    assert deserialize_status_entries("bad") == []
    assert deserialize_status_entries(
        [
            "bad",
            {"timestamp": "not-a-time", "message": "Bad"},
            {"timestamp": "2026-12-24T09:08:07", "message": "   "},
            {"timestamp": "2026-12-24T09:08:07", "message": "Valid"},
        ]
    ) == [StatusMessageEntry(timestamp=datetime(2026, 12, 24, 9, 8, 7), message="Valid")]


def test_status_history_dialog_rebuilds_when_entries_are_replaced(qtbot) -> None:
    log = StatusMessageLog()
    qtbot.addWidget(log)
    log.showMessage("Old message", 2000)
    dialog = StatusHistoryDialog(log)
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()
    assert line_messages(dialog) == ["Old message"]

    log.set_entries(
        [StatusMessageEntry(timestamp=datetime(2026, 12, 24, 10, 30, 0), message="Loaded message")]
    )
    QApplication.processEvents()
    assert line_messages(dialog) == ["Loaded message"]
    assert view_lines(dialog)[0].startswith("[2026-12-24 10:30:00] ")
    assert dialog.summary_label.text() == "1 message recorded."


def _open_status_window(qtbot, tmp_path: Path) -> MainWindow:
    templates_path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", templates_path)
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    return window


def test_status_history_persists_per_project_across_reloads(qtbot, tmp_path: Path) -> None:
    db_a = tmp_path / "project_a.sqlite"
    db_b = tmp_path / "project_b.sqlite"

    window_a = _open_status_window(qtbot, tmp_path)
    try:
        open_project(qtbot, window_a, db_a, "Alpha")
        window_a.statusBar().showMessage("Alpha notice", 4000)
        window_a.statusBar().showMessage("No events to save.", 4000)
    finally:
        window_a.close()
        QApplication.processEvents()

    window_b = _open_status_window(qtbot, tmp_path)
    try:
        open_project(qtbot, window_b, db_b, "Beta")
        window_b.statusBar().showMessage("Beta notice", 4000)
    finally:
        window_b.close()
        QApplication.processEvents()

    reopened_a = _open_status_window(qtbot, tmp_path)
    try:
        open_project(qtbot, reopened_a, db_a, "Alpha")
        wait_idle(qtbot, reopened_a)
        messages = [entry.message for entry in reopened_a.status_message_log.entries]
        assert "Alpha notice" in messages
        assert "No events to save." in messages
        assert "Beta notice" not in messages
        reopened_a.status_history_action.trigger()
        QApplication.processEvents()
        dialog = reopened_a.status_history_dialog
        assert dialog is not None
        dialog_messages = line_messages(dialog)
        assert "Alpha notice" in dialog_messages
        assert "Beta notice" not in dialog_messages
        opened_index = dialog_messages.index("Alpha notice")
        assert line_color(dialog, opened_index) == STATUS_MESSAGE_COLORS["info"]
        warning_index = dialog_messages.index("No events to save.")
        assert line_color(dialog, warning_index) == STATUS_MESSAGE_COLORS["warning"]
        dialog.clear_button.click()
        QApplication.processEvents()
        assert view_lines(dialog) == []
        dialog.close()
        QApplication.processEvents()
    finally:
        reopened_a.close()
        QApplication.processEvents()

    reopened_b = _open_status_window(qtbot, tmp_path)
    try:
        open_project(qtbot, reopened_b, db_b, "Beta")
        wait_idle(qtbot, reopened_b)
        messages = [entry.message for entry in reopened_b.status_message_log.entries]
        assert "Beta notice" in messages
        assert "Alpha notice" not in messages
    finally:
        reopened_b.close()
        QApplication.processEvents()

    reopened_a_again = _open_status_window(qtbot, tmp_path)
    try:
        open_project(qtbot, reopened_a_again, db_a, "Alpha")
        wait_idle(qtbot, reopened_a_again)
        messages = [entry.message for entry in reopened_a_again.status_message_log.entries]
        assert "Alpha notice" not in messages
        assert "No events to save." not in messages
    finally:
        reopened_a_again.close()
        QApplication.processEvents()
