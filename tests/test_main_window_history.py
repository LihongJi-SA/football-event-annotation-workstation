from __future__ import annotations

import shutil
from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from tests.test_main_window_detection import write_synthetic_detections
from tests.test_main_window_events import (
    fill_pass,
    open_project,
    wait_for_saved_event,
    wait_idle,
)


@pytest.fixture
def templates_path(tmp_path: Path) -> Path:
    path = tmp_path / "event_templates.json"
    shutil.copy(CONFIG_DIR / "event_templates.json", path)
    return path


@pytest.fixture
def app_window(qtbot, templates_path: Path):
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    yield window
    window.close()
    QApplication.processEvents()


def create_pass_via_ui(
    qtbot,
    window: MainWindow,
    *,
    time: str = "00:15",
    from_player: str = "7",
    expect_count: int,
    expect_id: int | None = None,
) -> None:
    editor = window.event_editor
    window.new_event_action.trigger()
    fill_pass(editor, time=time, from_player=from_player)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, expect_id, expect_count=expect_count)


def select_history_row(dialog, history_id: int) -> None:
    for row in range(dialog.table.rowCount()):
        item = dialog.table.item(row, 0)
        if item is not None and item.data(Qt.ItemDataRole.UserRole) == history_id:
            dialog.table.selectRow(row)
            QApplication.processEvents()
            assert dialog.selected_history_id() == history_id
            return
    raise AssertionError(f"history row {history_id} not found")


def test_undo_redo_actions_follow_persistent_history_and_invalidate_redo(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.undo_action.isEnabled() is False
    assert window.redo_action.isEnabled() is False
    assert window.history_action.isEnabled() is False
    assert window.backup_action.isEnabled() is False

    db_path = tmp_path / "history_ui.sqlite"
    open_project(qtbot, window, db_path, "History UI")
    service = window.event_service
    assert service is not None
    assert window.undo_action.isEnabled() is False
    assert window.redo_action.isEnabled() is False
    assert window.history_action.isEnabled() is True
    assert window.backup_action.isEnabled() is True

    editor = window.event_editor
    create_pass_via_ui(
        qtbot,
        window,
        expect_count=1,
        expect_id=1,
    )
    assert window.undo_action.isEnabled() is True
    assert window.redo_action.isEnabled() is False
    assert service.events[0].id == 1 and service.events[0].from_player == 7

    window.undo_action.trigger()
    wait_idle(qtbot, window, lambda: service.event_count() == 0)
    assert "Undid create event #1" in window.statusBar().currentMessage()
    assert window.undo_action.isEnabled() is False
    assert window.redo_action.isEnabled() is True
    assert editor.mode == "new"
    assert window.event_table.rowCount() == 0

    window.redo_action.trigger()
    wait_idle(qtbot, window, lambda: service.event_count() == 1)
    assert "Redid create event #1" in window.statusBar().currentMessage()
    assert service.events[0].id == 1
    assert editor.mode == "edit" and editor.current_record().id == 1
    assert window.undo_action.isEnabled() is True
    assert window.redo_action.isEnabled() is False

    window._on_event_selected(1)
    QApplication.processEvents()
    assert editor.mode == "edit"
    editor.field_widget("from").setText("11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1, expect_count=1)
    assert service.events[0].from_player == 11
    assert editor.mode == "new"
    window._on_event_selected(1)
    QApplication.processEvents()
    window.confirm_delete = False
    window.delete_event_action.trigger()
    qtbot.waitUntil(
        lambda: (
            service.event_count() == 0 and "Event deleted" in window.statusBar().currentMessage()
        ),
        timeout=5000,
    )
    assert [entry.operation for entry in service.history()] == [
        "create",
        "update",
        "delete",
    ]

    window.undo_action.trigger()
    wait_idle(qtbot, window, lambda: service.event_count() == 1)
    assert service.events[0].id == 1 and service.events[0].from_player == 11
    assert editor.mode == "edit" and editor.current_record().id == 1
    assert editor.current_record().from_player == 11

    window.undo_action.trigger()
    wait_idle(qtbot, window, lambda: service.events[0].from_player == 7)
    assert service.events[0].id == 1
    assert window.redo_action.isEnabled() is True
    window.redo_action.trigger()
    wait_idle(qtbot, window, lambda: service.events[0].from_player == 11)
    assert service.events[0].id == 1

    window.undo_action.trigger()
    wait_idle(qtbot, window, lambda: service.events[0].from_player == 7)
    assert window.redo_action.isEnabled() is True
    editor.field_widget("from").setText("9")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1, expect_count=1)
    assert service.events[0].from_player == 9
    assert window.redo_action.isEnabled() is False
    entries = service.history()
    assert any(entry.operation == "update" and entry.superseded for entry in entries)
    assert entries[0].operation == "create" and entries[0].superseded is False


def test_history_dialog_recovers_deleted_and_edited_events(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "recovery.sqlite", "Recovery")
    service = window.event_service
    assert service is not None
    editor = window.event_editor

    create_pass_via_ui(qtbot, window, time="00:15", from_player="7", expect_count=1, expect_id=1)
    window._on_event_selected(1)
    QApplication.processEvents()
    editor.field_widget("from").setText("11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1, expect_count=1)
    assert service.events[0].from_player == 11
    window._on_event_selected(1)
    QApplication.processEvents()
    window.confirm_delete = False
    window.delete_event_action.trigger()
    qtbot.waitUntil(lambda: service.event_count() == 0, timeout=5000)
    create_pass_via_ui(qtbot, window, time="00:20", from_player="12", expect_count=1, expect_id=2)
    assert [entry.operation for entry in service.history()] == [
        "create",
        "update",
        "delete",
        "create",
    ]

    window.history_action.trigger()
    dialog = window.history_dialog
    assert dialog is not None
    wait_idle(qtbot, window, lambda: dialog.table.rowCount() == 4)
    assert dialog.undo_button.isEnabled() is True
    assert dialog.redo_button.isEnabled() is False
    assert [entry.status for entry in dialog.entries] == ["active"] * 4
    delete_entry = next(entry for entry in dialog.entries if entry.operation == "delete")

    select_history_row(dialog, delete_entry.id)
    assert dialog.restore_button.isEnabled() is True
    dialog.restore_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.event_count() == 2
            and dialog.table.rowCount() == 5
            and "Restore" not in window.statusBar().currentMessage()
        ),
    )
    recovered_first = service.get_event(1)
    assert recovered_first is not None and recovered_first.from_player == 11
    assert "Recovered event #1" in window.statusBar().currentMessage()
    assert dialog.entries[-1].operation == "restore"
    assert editor.mode == "edit" and editor.current_record().id == 1
    assert editor.is_busy() is False

    update_entry = next(
        entry for entry in dialog.entries if entry.operation == "update" and entry.event_id == 1
    )
    select_history_row(dialog, update_entry.id)
    dialog.restore_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.get_event(1) is not None
            and service.get_event(1).from_player == 7
            and dialog.table.rowCount() == 6
        ),
    )
    assert dialog.entries[-1].operation == "update"
    assert dialog.entries[-1].before is not None
    assert dialog.entries[-1].before.from_player == 11
    assert dialog.entries[-1].after is not None
    assert dialog.entries[-1].after.from_player == 7

    dialog.undo_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.get_event(1) is not None
            and service.get_event(1).from_player == 11
            and dialog.table.rowCount() == 6
        ),
    )
    assert dialog.redo_button.isEnabled() is True
    assert dialog.entries[-1].status == "undone"
    dialog.redo_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.get_event(1) is not None
            and service.get_event(1).from_player == 7
            and dialog.entries[-1].status == "active"
        ),
    )

    dialog.close_button.click()
    qtbot.waitUntil(lambda: window.history_dialog is None, timeout=3000)


def test_history_dialog_sorts_entries_by_event_match_time(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "sort_history.sqlite", "Sort History")
    create_pass_via_ui(qtbot, window, time="00:20", from_player="7", expect_count=1, expect_id=1)
    create_pass_via_ui(qtbot, window, time="00:10", from_player="8", expect_count=2, expect_id=2)

    window.history_action.trigger()
    dialog = window.history_dialog
    assert dialog is not None
    wait_idle(qtbot, window, lambda: dialog.table.rowCount() == 2)
    operation_order = [entry.id for entry in dialog.entries]
    displayed_before = [
        dialog.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        for row in range(dialog.table.rowCount())
    ]
    assert displayed_before == operation_order

    dialog.sort_button.click()
    assert dialog.sort_by_time is True
    displayed_sorted = [
        dialog.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        for row in range(dialog.table.rowCount())
    ]
    sorted_ids = [
        entry.id
        for entry in sorted(
            dialog.entries,
            key=lambda entry: (
                (entry.after or entry.before).half,
                (entry.after or entry.before).match_time_ms,
            ),
        )
    ]
    assert displayed_sorted == sorted_ids
    assert displayed_sorted != operation_order
    assert [entry.id for entry in dialog.entries] == operation_order

    first_row_id = displayed_sorted[0]
    dialog.table.selectRow(0)
    QApplication.processEvents()
    assert dialog.selected_history_id() == first_row_id
    assert dialog.restore_button.isEnabled() is True

    dialog.undo_button.click()
    wait_idle(qtbot, window, lambda: dialog.entries[-1].status == "undone")
    assert dialog.sort_by_time is True
    assert [
        dialog.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        for row in range(dialog.table.rowCount())
    ] == sorted_ids

    dialog.sort_button.click()
    assert [
        dialog.table.item(row, 0).data(Qt.ItemDataRole.UserRole)
        for row in range(dialog.table.rowCount())
    ] == operation_order
    dialog.close_button.click()
    qtbot.waitUntil(lambda: window.history_dialog is None, timeout=3000)


def test_backup_action_creates_independent_restorable_database(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "live.sqlite", "Backup Source")
    service = window.event_service
    assert service is not None
    create_pass_via_ui(qtbot, window, time="00:15", from_player="7", expect_count=1, expect_id=1)

    backup_path = tmp_path / "backups" / "snapshot.sqlite"
    window.backup_project_path(backup_path)
    wait_idle(
        qtbot,
        window,
        lambda: "Backup saved to snapshot.sqlite." in window.statusBar().currentMessage(),
    )
    assert backup_path.is_file()
    restored = EventService.open(backup_path)
    assert restored.event_count() == 1
    assert restored.events[0].from_player == 7
    assert [entry.operation for entry in restored.history()] == ["create"]

    create_pass_via_ui(qtbot, window, time="00:20", from_player="9", expect_count=2, expect_id=2)
    assert EventService.open(backup_path).event_count() == 1

    window.backup_project_path(window.active_project_path)
    wait_idle(
        qtbot,
        window,
        lambda: "Backup failed" in window.statusBar().currentMessage(),
    )
    assert "must differ" in window.statusBar().currentMessage()
    assert service.event_count() == 2


def test_workspace_state_restores_video_frame_timeline_editor_and_reports_missing_files(
    qtbot, templates_path: Path, tmp_path: Path, synthetic_video: Path
) -> None:
    db_path = tmp_path / "workspace.sqlite"
    detection_path = write_synthetic_detections(tmp_path)

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        open_project(qtbot, window, db_path, "Workspace")
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window.load_detection_path(str(detection_path))
        qtbot.waitUntil(lambda: window.detection_index is not None, timeout=5000)
        window.controller.seek_to_frame(30)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        window.set_half(2)
        window.set_anchor_ms(2_700_000)
        window.main_splitter.setSizes([700, 500])
        QApplication.processEvents()
        saved_sizes = window.main_splitter.sizes()
        window.editor_toggle_action.setChecked(False)
        QApplication.processEvents()
        window.flush_workspace_state()
        if window.event_service is not None:
            stored = window.event_service.workspace_state()
            assert stored is not None
            assert stored["video_path"] == str(synthetic_video)
            assert stored["detection_path"] == str(detection_path)
            assert stored["video_half"] == 2
            assert stored["anchor_ms"] == 2_700_000
            assert stored["frame_index"] == 30
            assert stored["elapsed_ms"] == 1000
            assert stored["editor_visible"] is False
            assert stored["splitter_sizes"] == list(saved_sizes)
    finally:
        window.close()
        QApplication.processEvents()

    reopened = MainWindow(templates_path=templates_path)
    qtbot.addWidget(reopened)
    reopened.show()
    try:
        reopened.open_project_path(db_path)
        wait_idle(qtbot, reopened, lambda: reopened.event_service is not None)
        assert reopened.workspace_warnings == ()
        assert reopened.half_combo.currentText() == "2"
        assert reopened.half_label.text() == "Half 2"
        assert reopened.anchor_edit.text() == "45:00"
        assert reopened.controller.timeline.half == 2
        assert reopened.controller.timeline.anchor_ms == 2_700_000
        assert reopened.editor_toggle_action.isChecked() is False
        assert reopened.event_editor.isVisible() is False
        qtbot.waitUntil(lambda: reopened.frame_label.text() == "Frame 30", timeout=5000)
        assert reopened._current_presentation is not None
        assert reopened._current_presentation.frame.index == 30
        qtbot.waitUntil(lambda: reopened.detection_index is not None, timeout=5000)
        assert reopened.detection_dataset is not None
        assert str(reopened.detection_dataset.source_path) == str(detection_path)
        reopened.editor_toggle_action.setChecked(True)
        QApplication.processEvents()
        QApplication.processEvents()
        sizes = reopened.main_splitter.sizes()
        assert sizes[0] > 0 and sizes[1] > 0
        assert sizes[1] == pytest.approx(reopened.formation_panel.preferred_aspect_width(), abs=1)
        reopened.editor_toggle_action.setChecked(False)
        QApplication.processEvents()
    finally:
        reopened.close()
        QApplication.processEvents()

    synthetic_video.unlink()
    detection_path.unlink()
    missing = MainWindow(templates_path=templates_path)
    qtbot.addWidget(missing)
    missing.show()
    try:
        missing.open_project_path(db_path)
        wait_idle(qtbot, missing, lambda: missing.event_service is not None)
        assert missing.event_service is not None
        assert missing.event_service.event_count() == 0
        assert len(missing.workspace_warnings) == 2
        assert any("Last video not found" in item for item in missing.workspace_warnings)
        assert any("Last detection file not found" in item for item in missing.workspace_warnings)
        assert "Recovery notice" in missing.statusBar().currentMessage()
        assert missing.detection_index is None
        assert missing.frame_label.text() == "Frame -"
        assert missing.half_combo.currentText() == "2"
        assert missing.anchor_edit.text() == "45:00"
        assert missing.editor_toggle_action.isChecked() is False
    finally:
        missing.close()
        QApplication.processEvents()


def test_malformed_workspace_state_is_ignored_safely(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "malformed.sqlite"
    service = EventService.open(db_path, project_name="Malformed")
    service.save_project_state(
        {
            "version": 1,
            "video_path": 123,
            "video_half": 99,
            "anchor_ms": "bad",
            "frame_index": "not-a-frame",
            "elapsed_ms": True,
            "detection_path": None,
            "editor_visible": "no",
            "splitter_sizes": ["wide", 500],
        }
    )

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(qtbot, window, lambda: window.event_service is not None)
        assert window.event_service is not None
        assert window.event_service.project.name == "Malformed"
        assert window.workspace_warnings == ()
        assert window.half_combo.currentText() == "1"
        assert window.anchor_edit.text() == "00:00"
        assert window.editor_toggle_action.isChecked() is True
        assert "Project open failed" not in window.statusBar().currentMessage()
    finally:
        window.close()
        QApplication.processEvents()


def test_workspace_restores_negative_anchor_and_half_state(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "negative_anchor.sqlite"
    service = EventService.open(db_path, project_name="Negative Anchor")
    service.save_project_state(
        {
            "version": 1,
            "video_half": 1,
            "anchor_ms": -11000,
            "half_states": {"2": {"anchor_ms": -5000}},
        }
    )

    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(qtbot, window, lambda: window.event_service is not None)
        assert window.anchor_edit.text() == "-00:11"
        assert window.match_time_label.text() == "-00:11"
        window.set_half(2)
        assert window.anchor_edit.text() == "-00:05"
        assert window.match_time_label.text() == "-00:05"
    finally:
        window.close()
        QApplication.processEvents()
