from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6.QtCore import QMimeData, QPoint, Qt
from PySide6.QtGui import QColor, QPalette
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QFrame, QLineEdit, QToolButton

from app.annotation.event_model import EventRecord
from app.annotation.event_service import EventService
from app.annotation.schema import load_event_schema
from app.annotation.templates import TemplateManager
from app.core.paths import CONFIG_DIR
from app.detection.coordinate_service import DETECTION_MIME_TYPE, DetectionDragPayload
from app.main_window import APP_TITLE, EVENT_TABLE_HEIGHT_RATIO, MainWindow
from app.ui.formation_panel import FORMATION_CARD_ASPECT_RATIO
from app.ui.shortcuts_dialog import SHORTCUT_GROUPS
from tests.test_main_window_detection import click_video, write_synthetic_detections

HEADER = "half,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"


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


def wait_idle(qtbot, window: MainWindow, condition=lambda: True) -> None:
    qtbot.waitUntil(lambda: window.event_runner.pending_count() == 0 and condition(), timeout=5000)


def open_project(qtbot, window: MainWindow, path: Path, name: str = "Match") -> None:
    window.new_project_path(path, project_name=name)
    wait_idle(qtbot, window, lambda: window.event_service is not None)


def set_combo(editor, name: str, value: object) -> None:
    widget = editor.field_widget(name)
    assert isinstance(widget, QComboBox)
    index = widget.findData(value)
    assert index >= 0
    widget.setCurrentIndex(index)


def set_text(editor, name: str, text: str) -> None:
    widget = editor.field_widget(name)
    assert isinstance(widget, QLineEdit)
    widget.setText(text)


def set_combo_value(editor, name: str) -> object:
    widget = editor.field_widget(name)
    assert isinstance(widget, QComboBox)
    return widget.currentData()


def set_coords(editor, name: str, x: str, y: str) -> None:
    widget = editor.coordinate_widget(name)
    assert widget is not None
    widget.x_edit.setText(x)
    widget.y_edit.setText(y)


def fill_pass(
    editor,
    *,
    half: int = 1,
    time: str = "00:15",
    team: int = 2,
    from_player: str = "7",
    x: str = "12.5",
    y: str = "30",
    to_player: str | None = None,
    score: int | None = 0,
) -> None:
    set_combo(editor, "half", half)
    set_text(editor, "time", time)
    set_combo(editor, "team", team)
    set_text(editor, "from", from_player)
    set_coords(editor, "from_coordinates", x, y)
    if score is not None:
        set_combo(editor, "score", score)
    if to_player is not None:
        set_text(editor, "to", to_player)


def wait_for_saved_event(
    qtbot,
    window: MainWindow,
    event_id: int | None = None,
    *,
    expect_count: int | None = None,
) -> None:

    def ready() -> bool:
        service = window.event_service
        if service is None:
            return False
        events = service.events
        if expect_count is not None and len(events) != expect_count:
            return False
        if event_id is not None and not any(item.id == event_id for item in events):
            return False
        editor = window.event_editor
        return (
            editor.mode == "new"
            and editor.is_busy() is False
            and window.event_table.selected_event_id() is None
            and window.event_table.rowCount() == len(events)
        )

    wait_idle(qtbot, window, ready)


def payload_mime(
    pitch: tuple[float, float], *, source_id: str = "7", kind: str = "player"
) -> QMimeData:
    payload = DetectionDragPayload(
        frame_index=0,
        detection_id=f"{kind}:{source_id}",
        kind=kind,
        source_id=source_id,
        bbox=(8.0, 8.0, 24.0, 32.0),
        confidence=0.9,
        pitch_coordinates=pitch,
        image_bottom_center=(16.0, 32.0),
        half=1,
        match_time_ms=0,
    )
    mime = QMimeData()
    mime.setData(DETECTION_MIME_TYPE, payload.to_json_bytes())
    return mime


def test_initial_controls_disabled_and_project_open_enables_workstation(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.windowTitle() == APP_TITLE
    assert window.statusBar().currentMessage() == "Not connected to a project."
    assert window.event_table.rowCount() == 0
    assert window.event_table.isEnabled() is False
    assert window.event_editor.isEnabled() is True
    assert window.event_editor.is_project_enabled() is False
    assert window.event_editor.event_type_combo.isEnabled() is False
    assert window.event_editor.save_button.isEnabled() is False
    assert window.play_button.isEnabled() is True
    assert window.new_event_action.isEnabled() is False
    assert window.import_events_action.isEnabled() is False
    assert window.export_events_action.isEnabled() is False
    assert window.save_events_action.isEnabled() is False
    assert window.templates_action.isEnabled() is True

    db_path = tmp_path / "match.sqlite"
    open_project(qtbot, window, db_path, "Match A")
    assert window.event_service is not None
    assert window.event_service.project.name == "Match A"
    assert window.active_project_path == db_path
    assert window.windowTitle().startswith(APP_TITLE)
    assert "Match A" in window.windowTitle()
    assert window.event_table.isEnabled() is True
    assert window.event_editor.is_project_enabled() is True
    assert window.event_editor.event_type_combo.isEnabled() is True
    assert window.event_editor.save_button.isEnabled() is True
    assert window.new_event_action.isEnabled() is True
    assert window.import_events_action.isEnabled() is True
    assert window.export_events_action.isEnabled() is True
    assert window.save_events_action.isEnabled() is True
    assert window.event_table.rowCount() == 0
    assert window.event_table.selected_event_id() is None
    assert window.event_editor.mode == "new"
    assert window.event_editor.current_record().event_type == "pass"
    assert window.event_editor.current_record().score == 1
    assert "Project: Match A" in window.statusBar().currentMessage()
    assert "0 event(s)" in window.statusBar().currentMessage()

    window.editor_toggle_action.setChecked(False)
    assert window.event_editor.isVisible() is False
    window.editor_toggle_action.setChecked(True)
    assert window.event_editor.isVisible() is True


def test_navigation_panel_sits_under_editor_without_resizing_window(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "layout.sqlite", "Layout")
    QApplication.processEvents()
    editor = window.event_editor
    navigation = window.navigation_panel
    for removed in (
        "prev_frame_button",
        "next_frame_button",
        "match_time_input",
        "go_button",
        "jump_buttons",
    ):
        assert not hasattr(window, removed)
    assert navigation.isAncestorOf(window.half_combo)
    assert navigation.isAncestorOf(window.anchor_edit)
    assert not navigation.isAncestorOf(window.play_button)
    assert not navigation.isAncestorOf(window.timeline_widget)
    assert navigation.geometry().top() >= editor.geometry().bottom() - 1
    assert navigation.geometry().left() == editor.geometry().left()

    assert isinstance(window.navigation_separator, QFrame)
    assert window.navigation_separator.frameShape() == QFrame.Shape.HLine
    assert navigation.isAncestorOf(window.navigation_separator)
    assert window.navigation_separator.isVisible() is True
    separator_bottom = window.navigation_separator.mapTo(
        navigation, window.navigation_separator.rect().bottomLeft()
    ).y()
    half_top = window.half_combo.mapTo(navigation, window.half_combo.rect().topLeft()).y()
    assert separator_bottom <= half_top

    assert window.play_button.parent() is window.timeline_widget.parent()
    assert window.play_button.geometry().right() < window.timeline_widget.geometry().left()
    assert window.half_combo.geometry().left() < window.anchor_edit.geometry().left()
    assert (
        abs(window.half_combo.geometry().center().y() - window.anchor_edit.geometry().center().y())
        <= 2
    )

    assert not editor.scroll_area.isAncestorOf(editor.action_buttons_widget)
    assert editor.layout().indexOf(editor.action_buttons_widget) == (editor.layout().count() - 1)
    assert editor.action_buttons_widget.geometry().bottom() >= editor.height() - 6

    window.resize(1200, 700)
    qtbot.wait(50)
    QApplication.processEvents()
    size_before = window.size()
    splitter_before = window.main_splitter.sizes()
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("shot"))
    qtbot.wait(50)
    QApplication.processEvents()
    assert window.size() == size_before
    assert window.main_splitter.sizes() == splitter_before
    assert editor.scroll_area.verticalScrollBar().maximum() > 0
    assert editor.scroll_area.horizontalScrollBar().maximum() == 0

    window.editor_toggle_action.setChecked(False)
    QApplication.processEvents()
    assert window.event_editor.isVisible() is False
    assert navigation.isVisible() is False
    window.editor_toggle_action.setChecked(True)
    QApplication.processEvents()
    assert window.event_editor.isVisible() is True
    assert navigation.isVisible() is True


def test_fit_video_column_preserves_formation_aspect_ratio(qtbot, app_window: MainWindow) -> None:
    window = app_window
    window.resize(1600, 900)
    QApplication.processEvents()
    window.main_splitter.setSizes([1300, 300])
    canvas_height = window.video_canvas.height()
    assert canvas_height > 0
    window._fit_video_column_to_canvas()
    QApplication.processEvents()
    after_sizes = window.main_splitter.sizes()
    panel = window.formation_panel
    assert after_sizes[0] > 0
    assert after_sizes[1] == pytest.approx(panel.preferred_aspect_width(), abs=1)
    card = panel.team1_card
    assert card.height() > 0
    assert card.width() == pytest.approx(card.height() * FORMATION_CARD_ASPECT_RATIO, abs=2)
    assert window.video_canvas.height() == canvas_height


def test_editor_toggle_is_rightmost_toolbar_action_and_editor_has_no_new_event_button(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.menuBar().isVisible() is False
    assert [action.menu().title() for action in window.menuBar().actions()] == [
        "&Project",
        "&Edit",
        "&View",
    ]
    actions = window.main_toolbar.actions()
    assert actions[-1] is window.editor_toggle_action
    assert window.editor_toggle_action in actions
    assert window.templates_action in actions
    assert window.templates_action.text() == "Templates..."
    assert [actions.index(action) for action in actions if action.isSeparator()] == [13]
    assert window.main_toolbar.widgetForAction(actions[0]) is window.projects_button
    assert window.main_toolbar.widgetForAction(actions[1]) is window.events_csv_button
    assert window.main_toolbar.widgetForAction(actions[2]) is window.tools_button
    assert not hasattr(window, "metrics_button")
    assert window.process_match_action not in actions
    assert actions[3] is window.config_action
    assert actions[4] is window.match_queue_action
    assert window.match_queue_action.text() == "Match Panel..."
    assert actions[5] is window.report_action
    assert window.report_action.text() == "Match Report..."
    assert window.main_toolbar.widgetForAction(actions[6]) is not None
    assert actions[7] is window.templates_action
    assert actions[8] is window.show_detections_action
    assert actions[9] is window.show_ids_action
    assert actions[10] is window.show_coords_action
    assert actions[11] is window.show_pitch_lines_action
    assert actions[12] is window.show_keypoints_action
    assert actions[14] is window.editor_toggle_action
    assert len(actions) == 15
    assert window.process_match_action.text() == "Process Match"
    assert window.process_match_action.isEnabled() is False
    assert not hasattr(window, "process_match_button")
    assert window.frame_nav_edit.parent() is window.timeline_widget.parent()
    assert window.frame_nav_edit.geometry().top() >= window.timeline_widget.geometry().bottom()
    assert window.match_time_nav_edit.parent() is window.timeline_widget.parent()
    assert window.match_time_nav_edit.geometry().top() >= window.timeline_widget.geometry().bottom()
    assert window.frame_nav_go_button.parent() is window.timeline_widget.parent()
    assert window.match_time_nav_go_button.parent() is window.timeline_widget.parent()
    assert window.frame_nav_edit.toolTip()
    assert window.match_time_nav_edit.toolTip()
    assert window.play_button.parent() is window.timeline_widget.parent()
    assert window.play_button.geometry().right() < window.timeline_widget.geometry().left()
    assert window.play_button.text() == "Play"
    assert not hasattr(window, "events_button")
    assert not hasattr(window, "events_menu")
    assert window.shortcuts_action.text() == "Shortcuts..."
    assert window.projects_button.text() == "Projects"
    assert window.projects_button.menu() is window.projects_menu
    assert window.projects_menu.actions() == [window.new_project_action, window.open_project_action]
    assert window.events_csv_button.text() == "Events CSV"
    assert window.events_csv_button.menu() is window.events_csv_menu
    csv_menu_actions = window.events_csv_menu.actions()
    assert csv_menu_actions[0] is window.import_events_action
    assert csv_menu_actions[1] is window.export_events_action
    assert csv_menu_actions[2].isSeparator()
    assert csv_menu_actions[3] is window.save_events_action
    assert csv_menu_actions[4] is window.autosave_action
    assert window.tools_button.text() == "Tools"
    assert window.tools_button.menu() is window.tools_menu
    tools_menu_actions = window.tools_menu.actions()
    assert len(tools_menu_actions) == 4
    assert tools_menu_actions[0].menu() is window.metrics_menu
    assert tools_menu_actions[1].isSeparator()
    assert tools_menu_actions[2] is window.shortcuts_action
    assert tools_menu_actions[3] is window.status_history_action
    assert window.status_history_action.text() == "Status Log..."
    assert window.status_history_action not in actions
    metrics_menu_actions = window.metrics_menu.actions()
    assert [action.text() for action in metrics_menu_actions[:4]] == [
        "CPU",
        "GPU",
        "DRAM",
        "FPS",
    ]
    assert metrics_menu_actions[4].isSeparator()
    assert metrics_menu_actions[5] is window.fps_limit_action
    assert window.fps_limit_action.defaultWidget() is window.fps_limit_row
    assert window.fps_limit_spin.parent() is window.fps_limit_row
    assert window.fps_limit_label.text() == "FPS limit"
    assert list(window.metric_actions) == ["cpu", "gpu", "dram", "fps"]
    assert all(
        action.isCheckable() and action.isChecked() for action in window.metric_actions.values()
    )
    assert window.fps_limit_spin.minimum() == 1
    assert window.fps_limit_spin.maximum() == 240
    assert window.fps_limit_spin.value() == 30
    assert window.fps_limit_spin.prefix() == ""
    assert window.fps_limit_spin.suffix() == " fps"
    assert window.fps_limit_spin not in [
        window.main_toolbar.widgetForAction(action) for action in actions
    ]
    for button in (window.projects_button, window.events_csv_button, window.tools_button):
        assert isinstance(button, QToolButton)
        assert button.popupMode() == QToolButton.ToolButtonPopupMode.InstantPopup
        assert button.toolButtonStyle() == Qt.ToolButtonStyle.ToolButtonTextOnly
    assert window.projects_button.isEnabled() is True
    assert window.events_csv_button.isEnabled() is False

    open_project(qtbot, window, tmp_path / "editor_button.sqlite", "Editor Button")
    assert window.projects_button.isEnabled() is True
    assert window.events_csv_button.isEnabled() is True
    editor = window.event_editor
    assert not hasattr(editor, "new_event_button")
    assert not hasattr(editor, "newEventRequested")
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("shot"))
    assert editor.current_event_type() == "shot"
    window.new_event_action.trigger()
    QApplication.processEvents()
    assert editor.mode == "new"
    assert editor.current_event_type() == "pass"
    assert window.event_table.selected_event_id() is None
    assert "New event draft" in window.statusBar().currentMessage()


def test_shortcut_actions_and_shortcut_book_dialog(qtbot, app_window: MainWindow) -> None:
    window = app_window
    assert window.save_event_action.shortcut().toString() == "Ctrl+S"
    assert window.delete_event_action.shortcut().toString() == "Ctrl+D"
    assert window.load_detections_action.shortcut().toString() == "Ctrl+Shift+D"
    assert window.history_action.shortcut().toString() == "Ctrl+H"
    assert window.templates_action.shortcut().toString() == "Ctrl+T"
    assert window.shortcuts_action.shortcut().toString() == "F1"
    assert window.event_editor.save_button.shortcut().isEmpty()
    assert not hasattr(window.event_editor, "delete_button")

    window.shortcuts_action.trigger()
    QApplication.processEvents()
    dialog = window.shortcut_dialog
    assert dialog is not None
    assert dialog.isVisible() is True
    assert dialog.windowTitle() == "Keyboard Shortcuts"
    expected = tuple(
        (group, shortcut, action) for group, items in SHORTCUT_GROUPS for shortcut, action in items
    )
    assert dialog.entries == expected
    assert dialog.table.rowCount() == len(expected)
    for row, (group, shortcut, action) in enumerate(expected):
        assert dialog.table.item(row, 0).text() == group
        assert dialog.table.item(row, 1).text() == ""
        assert dialog.table.cellWidget(row, 1).text() == (shortcut or "Unassigned")
        assert dialog.table.item(row, 2).text() == action
    assert ("Playback", "Space", "Play / pause") in expected
    assert ("Playback", "G", "Align editor time to video") in expected
    assert ("Playback", "→", "Jump forward 1 second") in expected
    assert ("Events", "Ctrl+S", "Save event") in expected
    assert ("Events", "Ctrl+D", "Delete event") in expected
    assert ("Project and files", "Ctrl+Shift+D", "Load detections...") in expected
    dialog.close()
    qtbot.waitUntil(lambda: window.shortcut_dialog is None, timeout=3000)


def test_ctrl_s_saves_and_ctrl_d_deletes_editor_event(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    window.show()
    window.activateWindow()
    QApplication.processEvents()
    open_project(qtbot, window, tmp_path / "shortcuts.sqlite", "Shortcuts")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    window.new_event_action.trigger()
    QApplication.processEvents()
    window.confirm_delete = False

    fill_pass(editor, to_player="11")
    from_edit = editor.field_widget("from")
    assert isinstance(from_edit, QLineEdit)
    from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    QTest.keyClick(from_edit, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
    wait_for_saved_event(qtbot, window, 1)
    assert service.event_count() == 1
    assert service.events[0].from_player == 7

    window.event_table.clear_selection()
    QApplication.processEvents()
    from_edit = editor.field_widget("from")
    assert isinstance(from_edit, QLineEdit)
    from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    QTest.keyClick(from_edit, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    QApplication.processEvents()
    assert "Select an event to delete first" in window.statusBar().currentMessage()

    window._on_event_selected(1)
    QApplication.processEvents()
    assert editor.mode == "edit"
    from_edit = editor.field_widget("from")
    assert isinstance(from_edit, QLineEdit)
    from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    QTest.keyClick(from_edit, Qt.Key.Key_D, Qt.KeyboardModifier.ControlModifier)
    wait_idle(
        qtbot,
        window,
        lambda: service.event_count() == 0 and editor.mode == "new",
    )
    assert window.event_table.rowCount() == 0
    assert "Event deleted" in window.statusBar().currentMessage()


def test_escape_clears_selected_row_and_resets_editor(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    window.show()
    window.activateWindow()
    QApplication.processEvents()
    open_project(qtbot, window, tmp_path / "escape.sqlite", "Escape")
    editor = window.event_editor
    table = window.event_table
    assert window.event_service is not None

    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    QApplication.processEvents()

    from_edit = editor.field_widget("from")
    assert isinstance(from_edit, QLineEdit)
    from_edit.setText("9")
    from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    QTest.keyClick(from_edit, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert editor.mode == "new"
    assert editor.current_record().from_player == 9
    assert table.selected_event_id() is None

    item = table.item(0, 0)
    assert item is not None
    rect = table.visualItemRect(item)
    qtbot.mouseClick(table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    QApplication.processEvents()
    assert table.selected_event_id() == 1
    assert editor.mode == "edit"
    assert editor.current_record().id == 1

    focus = QApplication.focusWidget()
    assert focus is not None and focus.window() is window
    QTest.keyClick(focus, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert table.selected_event_id() is None
    assert table.current_row() == -1
    assert editor.mode == "new"
    assert editor.current_record().id is None
    assert editor.current_record().event_type == "pass"
    assert editor.current_record().from_player is None
    assert window.statusBar().currentMessage() == "Selection cleared — new event form."


def test_project_open_failure_is_reported_without_enabling_actions(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    directory_as_db = tmp_path / "not-a-database.sqlite"
    directory_as_db.mkdir()
    window.open_project_path(directory_as_db)
    wait_idle(qtbot, window, lambda: "Project open failed" in window.statusBar().currentMessage())
    assert window.event_service is None
    assert window.event_table.isEnabled() is False
    assert window.event_editor.is_project_enabled() is False
    assert window.event_editor.save_button.isEnabled() is False
    assert window.play_button.isEnabled() is True
    assert window.new_event_action.isEnabled() is False


def test_create_edit_and_validation_through_main_window(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "project.sqlite", "Edit Test")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    window.new_event_action.trigger()
    assert editor.mode == "new"
    editor.save_button.click()
    QApplication.processEvents()
    assert service.event_count() == 0
    message = window.statusBar().currentMessage()
    assert message.startswith("Cannot save: ")
    assert "validation issue(s)" not in message
    assert "Team: is required" in message
    assert "is required" in editor.field_error_text("team")
    assert editor.is_busy() is False

    fill_pass(editor, to_player="11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    saved = service.events[0]
    assert saved.id == 1 and saved.record_version == 1
    assert saved.team == 2 and saved.from_player == 7 and saved.to_player == 11
    assert saved.template_version == 3 and saved.template_snapshot is not None
    assert service.event_count() == 1
    assert window.event_table.rowCount() == 1
    assert window.event_table.selected_event_id() is None
    assert window.event_table.row_texts(0) == [
        "1",
        "1",
        "",
        "00:15",
        "2",
        "7",
        "12.50",
        "30.00",
        "11",
        "",
        "",
        "pass",
        "0",
    ]
    assert "Saved event #1" in window.statusBar().currentMessage()

    assert editor.mode == "new"
    assert editor.current_event_type() == "pass"
    next_draft = editor.current_record()
    assert next_draft.score == 1
    assert set_combo_value(editor, "score") == 1
    assert next_draft.team == 1
    assert set_combo_value(editor, "team") == 1
    assert next_draft.from_player == 11
    assert editor.field_widget("from").text() == "11"
    assert next_draft.to_player is None
    assert editor.field_widget("to").text() == ""
    assert editor.coordinate_widget("from_coordinates").texts() == ("", "")
    assert editor.coordinate_widget("to_coordinates").texts() == ("", "")
    assert editor.field_widget("half").currentData() == 1
    assert editor.field_widget("time").text() == ""
    assert editor.field_widget("frame").text() == ""

    window._on_event_selected(1)
    QApplication.processEvents()
    assert editor.mode == "edit"
    set_combo(editor, "team", 1)
    set_text(editor, "from", "8")
    set_coords(editor, "to_coordinates", "40", "22")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    updated = service.events[0]
    assert updated.id == 1 and updated.team == 1 and updated.from_player == 8
    assert updated.to_x == 40.0 and updated.to_y == 22.0
    assert updated.record_version == 2
    assert window.event_table.row_texts(0)[4] == "1"
    assert window.event_table.row_texts(0)[5] == "8"

    window._on_event_selected(1)
    QApplication.processEvents()
    set_text(editor, "from", "oops")
    editor.save_button.click()
    QApplication.processEvents()
    message = window.statusBar().currentMessage()
    assert message == "Cannot save: From player number: must be a whole number"
    assert "whole number" in editor.field_error_text("from")
    assert service.events[0].record_version == 2
    assert service.events[0].from_player == 8

    set_text(editor, "from", "9")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.events[0].record_version == 3
    assert service.events[0].from_player == 9


def test_duplicate_new_event_save_is_blocked(qtbot, app_window: MainWindow, tmp_path: Path) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "duplicate-add.sqlite", "Duplicate Add")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    fill_pass(editor, half=1, time="00:15", team=2, from_player="7", score=0)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.event_count() == 1
    saved = service.events[0]
    history_count = len(service.history())

    window.new_event_action.trigger()
    assert editor.mode == "new"
    fill_pass(editor, half=1, time="00:15", team=2, from_player="8", score=0)
    editor.save_button.click()
    QApplication.processEvents()
    message = window.statusBar().currentMessage()
    assert message.startswith("Cannot save: Duplicate event:")
    assert "existing event #1" in message
    assert service.event_count() == 1
    assert len(service.history()) == history_count
    assert service.get_event(1) == saved
    assert editor.mode == "new"
    assert editor.is_busy() is False
    assert editor.current_record().id is None

    set_text(editor, "frame", "1")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 2, expect_count=2)
    assert service.events[1].frame_index == 1


def test_dribble_save_reason_and_success_without_to_player(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "dribble.sqlite", "Dribble")
    editor = window.event_editor
    service = window.event_service
    assert service is not None
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("dribble"))
    assert "to" not in editor.field_names_visible()
    fill_pass(editor, score=None)
    editor.save_button.click()
    QApplication.processEvents()
    assert window.statusBar().currentMessage() == "Cannot save: To coordinates: is required"
    assert service.event_count() == 0

    set_coords(editor, "to_coordinates", "40.5", "22.1")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    saved = service.events[0]
    assert saved.event_type == "dribble"
    assert saved.score == 1
    assert saved.to_player is None
    assert saved.to_x == 40.5 and saved.to_y == 22.1
    assert "Saved event #1" in window.statusBar().currentMessage()


def test_save_event_focuses_video_canvas_for_space_playback(
    qtbot, synthetic_video: Path, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    window.open_video_path(str(synthetic_video), half=1)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    open_project(qtbot, window, tmp_path / "focus.sqlite", "Focus")
    editor = window.event_editor
    fill_pass(editor, to_player="11")
    window.activateWindow()
    frame_edit = editor.field_widget("frame")
    assert isinstance(frame_edit, QLineEdit)
    frame_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    assert QApplication.focusWidget() is frame_edit

    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    QApplication.processEvents()
    assert QApplication.focusWidget() is window.video_canvas
    assert editor.field_widget("frame").hasFocus() is False
    next_draft = editor.current_record()
    assert next_draft.team == 1 and next_draft.from_player == 11
    assert next_draft.half == 1 and next_draft.match_time_ms is None
    assert next_draft.frame_index is None
    assert editor.field_widget("time").text() == ""
    assert editor.field_widget("frame").text() == ""
    assert editor.field_widget("from").text() == "11"
    assert editor.coordinate_widget("from_coordinates").texts() == ("", "")

    QTest.keyClick(window.video_canvas, Qt.Key.Key_Space)
    qtbot.waitUntil(
        lambda: window.controller.playing and window.play_button.text() == "Pause",
        timeout=5000,
    )
    QTest.keyClick(window.video_canvas, Qt.Key.Key_Space)
    qtbot.waitUntil(
        lambda: not window.controller.playing and window.play_button.text() == "Play",
        timeout=5000,
    )


def test_new_event_defaults_to_pass_without_inheriting_values(qtbot, templates_path: Path) -> None:
    window = MainWindow(templates_path=templates_path)
    window.show()
    try:
        db_path = templates_path.parent / "reopen.sqlite"
        open_project(qtbot, window, db_path, "Remember")
        editor = window.event_editor
        service = window.event_service
        assert service is not None

        combo = editor.event_type_combo
        combo.setCurrentIndex(combo.findData("shot"))
        fill_pass(editor, time="00:20", team=1, from_player="9", x="100", y="34")
        set_combo(editor, "score", 1)
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 1)
        assert service.last_used_event_type == "shot"
        assert service.events[0].event_type == "shot"
        assert service.events[0].score == 1

        assert editor.mode == "new"
        assert editor.current_event_type() == "pass"
        next_draft = editor.current_record()
        assert next_draft.event_type == "pass"
        assert next_draft.half == 1 and next_draft.match_time_ms is None
        assert next_draft.frame_index is None
        assert next_draft.team == 1 and next_draft.from_player is None
        assert next_draft.from_x is None and next_draft.from_y is None
        assert next_draft.score == 1

        window.new_event_action.trigger()
        assert editor.mode == "new"
        assert editor.current_event_type() == "pass"
        fresh = editor.current_record()
        assert fresh.event_type == "pass"
        assert fresh.team == 1 and fresh.from_player is None
        assert fresh.from_x is None and fresh.from_y is None
        assert fresh.score == 1
        assert window.event_table.selected_event_id() is None

        fill_pass(editor, time="00:25", team=2, from_player="11", x="20", y="30", to_player="14")
        editor.save_button.click()
        wait_for_saved_event(qtbot, window, 2, expect_count=2)
        assert service.event_count() == 2
        assert sorted(event.event_type for event in service.events) == ["pass", "shot"]
        assert editor.mode == "new"
        next_pass = editor.current_record()
        assert next_pass.team == 1
        assert next_pass.from_player == 14
        assert next_pass.to_player is None
        assert next_pass.from_x is None
        assert next_pass.from_y is None
        assert next_pass.score == 1
        assert next_pass.half == 1
        assert next_pass.match_time_ms is None
        assert next_pass.frame_index is None
        assert editor.field_widget("time").text() == ""
        assert editor.field_widget("frame").text() == ""
        assert editor.field_widget("team").currentData() == 1

        editor.clear_button.click()
        QApplication.processEvents()
        assert editor.mode == "new"
        assert editor.current_event_type() == "pass"
        assert editor.current_record().score == 1
        assert editor.current_record().team == 1
        assert editor.current_record().from_player is None
        assert window.event_table.selected_event_id() is None

        window.close()
        QApplication.processEvents()

        reopened = MainWindow(templates_path=templates_path)
        qtbot.addWidget(reopened)
        reopened.show()
        try:
            reopened.open_project_path(db_path)
            wait_idle(qtbot, reopened, lambda: reopened.event_service is not None)
            assert reopened.event_service.event_count() == 2
            assert reopened.event_table.rowCount() == 2
            assert reopened.event_editor.current_event_type() == "pass"
            assert reopened.event_editor.mode == "new"
            assert reopened.event_service.project.name == "Remember"
        finally:
            reopened.close()
            QApplication.processEvents()
    finally:
        if window.isVisible():
            window.close()
            QApplication.processEvents()


def test_existing_rows_load_into_editor_and_new_row_starts_draft(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, templates_path)
    db_path = tmp_path / "seeded.sqlite"
    service = EventService.open(db_path, schema=schema, templates=manager, project_name="Seeded")
    service.create_event(
        EventRecord(
            half=1,
            match_time_ms=15_000,
            event_type="pass",
            team=2,
            from_player=7,
            from_x=12.5,
            from_y=30.0,
            to_player=11,
        )
    )
    service.create_event(
        EventRecord(
            half=2,
            match_time_ms=95_000,
            event_type="shot",
            team=1,
            from_player=9,
            from_x=100.0,
            from_y=34.0,
            score=1,
        )
    )

    window = app_window
    window.open_project_path(db_path)
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    assert window.event_service.event_count() == 2
    assert window.event_table.rowCount() == 2
    assert window.event_table.selected_event_id() is None
    editor = window.event_editor
    assert editor.mode == "new"

    item = window.event_table.item(0, 0)
    rect = window.event_table.visualItemRect(item)
    qtbot.mouseClick(window.event_table.viewport(), Qt.MouseButton.LeftButton, pos=rect.center())
    QApplication.processEvents()
    assert editor.mode == "edit"
    record = editor.current_record()
    assert record.id == 2 and record.event_type == "shot"
    assert record.score == 1
    assert "score" in editor.field_names_visible()
    assert not hasattr(editor, "delete_button")
    assert editor._can_delete_current() is True

    item2 = window.event_table.item(1, 0)
    qtbot.mouseClick(
        window.event_table.viewport(),
        Qt.MouseButton.LeftButton,
        pos=window.event_table.visualItemRect(item2).center(),
    )
    QApplication.processEvents()
    assert editor.current_record().id == 1
    assert editor.current_record().team == 2 and editor.current_record().from_player == 7
    assert editor.field_widget("to").text() == "11"

    window.new_event_action.trigger()
    QApplication.processEvents()
    assert editor.mode == "new"
    assert editor.current_record().event_type == "pass"
    assert editor.current_record().score == 1
    assert editor.current_record().team == 2
    assert window.event_table.selected_event_id() is None
    assert window.event_service.event_count() == 2


def test_saving_event_scrolls_table_to_top_newest_row(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, templates_path)
    db_path = tmp_path / "scroll.sqlite"
    service = EventService.open(db_path, schema=schema, templates=manager, project_name="Scroll")
    for index in range(1, 13):
        service.create_event(
            EventRecord(
                half=1,
                match_time_ms=index * 1000,
                event_type="pass",
                team=2,
                from_player=7,
                from_x=12.5,
                from_y=30.0,
                to_player=11,
                to_x=40.0,
                to_y=22.0,
                score=1,
            )
        )
    window = app_window
    window.open_project_path(db_path)
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    QApplication.processEvents()
    table = window.event_table
    assert table.rowCount() == 12
    scrollbar = table.verticalScrollBar()
    assert scrollbar.maximum() > 0
    scrollbar.setValue(scrollbar.maximum())
    QApplication.processEvents()
    assert scrollbar.value() > 0

    window.new_event_action.trigger()
    fill_pass(window.event_editor)
    window.event_editor.save_button.click()
    wait_for_saved_event(qtbot, window, 13, expect_count=13)
    QApplication.processEvents()
    assert table.row_for_event(13) == 0
    assert scrollbar.value() == 0
    assert table.row_texts(0)[11] == "pass"
    assert table.selected_event_id() is None
    item = table.item(0, 0)
    assert item is not None
    assert table.viewport().rect().intersects(table.visualItemRect(item))


def test_conflict_error_then_reload_and_delete(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "conflict.sqlite", "Conflict")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    original = service.events[0]
    assert original.record_version == 1

    window._on_event_selected(1)
    QApplication.processEvents()
    external = service.update_event(original.with_metadata(team=1), expected_record_version=1)
    assert external.record_version == 2

    set_text(editor, "from", "12")
    editor.save_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: editor.is_busy() is False and "Save failed" in window.statusBar().currentMessage(),
    )
    assert "version" in window.statusBar().currentMessage()
    assert service.events[0].record_version == 2
    assert service.events[0].team == 1
    assert service.events[0].from_player == 7
    assert editor.mode == "edit" and editor.current_record().record_version == 1

    window.event_table.clear_selection()
    QApplication.processEvents()
    window.event_table._on_current_cell_changed(0, 0, -1, -1)
    QApplication.processEvents()
    assert editor.current_record().record_version == 2
    assert editor.current_record().team == 1
    set_text(editor, "from", "12")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.events[0].from_player == 12
    assert service.events[0].record_version == 3

    window._on_event_selected(1)
    QApplication.processEvents()
    window.confirm_delete = False
    window.delete_event_action.trigger()
    wait_idle(
        qtbot,
        window,
        lambda: service.event_count() == 0 and editor.mode == "new",
    )
    assert window.event_table.rowCount() == 0
    assert window.event_table.selected_event_id() is None
    assert editor.current_record().id is None
    assert "Event deleted" in window.statusBar().currentMessage()


def test_video_context_tracks_seeks_without_aligning_editor_draft(
    qtbot, app_window: MainWindow, tmp_path: Path, synthetic_video: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "video.sqlite", "Video Test")
    window.open_video_path(str(synthetic_video))
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    editor = window.event_editor

    window.new_event_action.trigger()
    assert editor.current_record().half == 1
    assert editor.current_record().match_time_ms == 0
    assert editor.current_record().frame_index == 0
    assert editor.field_widget("time").text() == "00:00"
    assert editor.field_widget("frame").text() == "0"
    set_text(editor, "from", "7")

    window.controller.seek_to_frame(30)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
    context = editor.video_context
    assert context is not None and context.frame_index == 30
    assert editor.current_record().frame_index == 0
    assert editor.current_record().match_time_ms == 0
    assert editor.field_widget("time").text() == "00:00"
    assert editor.field_widget("frame").text() == "0"
    assert editor.field_widget("from").text() == "7"
    assert editor.badge_text("time") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"

    set_text(editor, "time", "05:00")
    set_text(editor, "frame", "999")
    assert editor.badge_text("time") == "auto · video (manual override)"
    assert "manual override" in editor.badge_text("frame")
    window.controller.seek_to_frame(15)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 15", timeout=5000)
    context = editor.video_context
    assert context is not None and context.frame_index == 15
    assert editor.current_record().match_time_ms == 300_000
    assert editor.current_record().frame_index == 999
    assert editor.field_widget("time").text() == "05:00"
    assert editor.field_widget("frame").text() == "999"
    assert editor.badge_text("time") == "auto · video (manual override)"
    assert "manual override" in editor.badge_text("frame")
    assert editor.field_widget("from").text() == "7"

    window._sync_editor_to_video_context()
    assert editor.current_record().match_time_ms == context.match_time_ms
    assert editor.current_record().frame_index == 15
    assert editor.field_widget("frame").text() == "15"
    assert editor.badge_text("time") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"
    assert editor.field_widget("from").text() == "7"


def test_pause_keeps_editor_draft_and_g_syncs_to_video(
    qtbot, app_window: MainWindow, tmp_path: Path, synthetic_video: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "pause.sqlite", "Pause Test")
    window.open_video_path(str(synthetic_video))
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    editor = window.event_editor
    window.new_event_action.trigger()
    set_combo(editor, "half", 2)
    set_text(editor, "time", "10:00")
    set_text(editor, "frame", "999")
    set_text(editor, "from", "7")
    overlay = window.detection_overlay
    window.activateWindow()
    overlay.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    QTest.keyClick(overlay, Qt.Key.Key_Space)
    qtbot.waitUntil(
        lambda: window.controller.playing and window.frame_label.text() != "Frame 0",
        timeout=5000,
    )
    QTest.keyClick(overlay, Qt.Key.Key_Space)
    qtbot.waitUntil(
        lambda: not window.controller.playing and window.play_button.text() == "Play",
        timeout=5000,
    )
    context = editor.video_context
    assert context is not None and context.frame_index > 0
    assert editor.current_record().half == 2
    assert editor.current_record().match_time_ms == 600_000
    assert editor.current_record().frame_index == 999
    assert editor.field_widget("time").text() == "10:00"
    assert editor.field_widget("frame").text() == "999"
    assert editor.field_widget("from").text() == "7"
    assert editor.badge_text("time") == "auto · video (manual override)"
    assert "manual override" in editor.badge_text("frame")

    QTest.keyClick(overlay, Qt.Key.Key_G)
    qtbot.waitUntil(
        lambda: editor.current_record().frame_index == context.frame_index, timeout=5000
    )
    assert editor.current_record().half == 1
    assert editor.current_record().match_time_ms == context.match_time_ms
    assert editor.current_record().frame_index == context.frame_index
    assert editor.field_widget("half").currentData() == 1
    assert editor.field_widget("frame").text() == str(context.frame_index)
    assert editor.field_widget("from").text() == "7"
    assert editor.badge_text("half") == "auto · video"
    assert editor.badge_text("time") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"
    time_widget = editor.field_widget("time")
    frame_widget = editor.field_widget("frame")
    assert time_widget.styleSheet() == ""
    assert frame_widget.styleSheet() == ""
    assert time_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")
    assert time_widget.palette().color(QPalette.ColorRole.Text) == QColor("#111827")
    assert frame_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")
    assert frame_widget.palette().color(QPalette.ColorRole.Text) == QColor("#111827")
    assert editor.field_widget("half").styleSheet() == ""


def test_frame_step_shortcuts_do_not_align_editor_draft(
    qtbot, app_window: MainWindow, tmp_path: Path, synthetic_video: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "step.sqlite", "Step Test")
    window.open_video_path(str(synthetic_video))
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    editor = window.event_editor
    window.new_event_action.trigger()
    set_combo(editor, "half", 2)
    set_text(editor, "time", "10:00")
    set_text(editor, "frame", "999")
    set_text(editor, "from", "7")
    overlay = window.detection_overlay
    window.activateWindow()
    overlay.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    QTest.keyClick(overlay, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)
    record = editor.current_record()
    assert record.half == 2
    assert record.match_time_ms == 600_000
    assert record.frame_index == 999
    assert editor.field_widget("time").text() == "10:00"
    assert editor.field_widget("frame").text() == "999"
    assert editor.field_widget("from").text() == "7"
    assert "manual override" in editor.badge_text("frame")

    QTest.keyClick(overlay, Qt.Key.Key_Up)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    assert editor.current_record().frame_index == 999
    assert editor.field_widget("frame").text() == "999"

    QTest.keyClick(overlay, Qt.Key.Key_Down)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)
    assert editor.current_record().frame_index == 999
    QTest.keyClick(overlay, Qt.Key.Key_Right)
    qtbot.waitUntil(
        lambda: editor.video_context is not None and editor.video_context.frame_index > 1,
        timeout=5000,
    )
    right_index = editor.video_context.frame_index
    assert editor.current_record().frame_index == 999
    assert editor.current_record().match_time_ms == 600_000
    assert editor.field_widget("frame").text() == "999"
    assert editor.field_widget("time").text() == "10:00"
    QTest.keyClick(overlay, Qt.Key.Key_Left)
    qtbot.waitUntil(
        lambda: editor.video_context is not None and editor.video_context.frame_index < right_index,
        timeout=5000,
    )
    assert editor.current_record().frame_index == 999
    assert editor.current_record().match_time_ms == 600_000
    window._on_timeline_seek(500)
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 15", timeout=5000)
    assert editor.current_record().frame_index == 999
    assert editor.current_record().match_time_ms == 600_000
    context = editor.video_context
    assert context is not None and context.frame_index == 15
    QTest.keyClick(overlay, Qt.Key.Key_G)
    qtbot.waitUntil(lambda: editor.current_record().frame_index == 15, timeout=5000)
    assert editor.current_record().half == 1
    assert editor.current_record().match_time_ms == context.match_time_ms
    assert editor.field_widget("frame").text() == "15"
    assert editor.badge_text("frame") == "auto · video"


def test_detection_click_autofill_drag_drop_and_edit_mode(
    qtbot, app_window: MainWindow, tmp_path: Path, synthetic_video: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "detection.sqlite", "Detection Test")
    json_path = write_synthetic_detections(tmp_path)
    window.open_video_path(str(synthetic_video))
    qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    window.load_detection_path(str(json_path))
    qtbot.waitUntil(
        lambda: window.detection_index is not None and window.detection_overlay.frame_index == 0,
        timeout=5000,
    )
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    window.new_event_action.trigger()
    assert editor.current_record().half == 1
    assert editor.current_record().match_time_ms == 0
    assert editor.current_record().frame_index == 0
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    assert widget.texts() == ("", "")
    to_widget = editor.coordinate_widget("to_coordinates")
    assert to_widget is not None
    assert to_widget.texts() == ("", "")

    click_video(qtbot, window, 16, 20)
    QApplication.processEvents()
    assert window.detection_overlay.selected_detection_id == "player:0"
    assert widget.texts() == ("52.5", "31")
    assert editor.current_record().from_x == 52.5
    assert editor.current_record().from_y == 31.0
    assert editor.badge_text("from_coordinates") == "auto · detection"
    assert "auto-filled" in window.statusBar().currentMessage()
    assert to_widget.texts() == ("", "")

    click_video(qtbot, window, 2, 2)
    QApplication.processEvents()
    assert widget.texts() == ("52.5", "31")
    assert to_widget.texts() == ("48.2", "22.9")
    assert editor.current_record().to_x == 48.2 and editor.current_record().to_y == 22.9
    assert editor.badge_text("to_coordinates") == "auto · detection"

    click_video(qtbot, window, 38, 22)
    QApplication.processEvents()
    assert window.detection_overlay.selected_detection_id == "player:1"
    assert widget.texts() == ("52.5", "31")
    assert to_widget.texts() == ("48.2", "22.9")
    assert "no pitch coordinates" in window.statusBar().currentMessage()

    widget.x_edit.setText("10")
    assert "manual override" in editor.badge_text("from_coordinates")
    click_video(qtbot, window, 16, 20)
    QApplication.processEvents()
    assert widget.texts() == ("10", "31")
    assert to_widget.texts() == ("48.2", "22.9")
    assert "already filled" in window.statusBar().currentMessage()
    assert "drag" in window.statusBar().currentMessage()

    assert widget.handle_mime(payload_mime((52.5, 31.0))) is True
    assert widget.texts() == ("52.5", "31")
    assert editor.current_record().from_x == 52.5
    assert "manual override" in editor.badge_text("from_coordinates")
    assert "drag-and-drop" in window.statusBar().currentMessage()

    assert to_widget.handle_mime(payload_mime((40.0, 22.0), source_id="11")) is True
    assert to_widget.texts() == ("40", "22")

    set_combo(editor, "team", 2)
    set_text(editor, "from", "7")
    set_combo(editor, "score", 0)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    saved = service.events[0]
    assert saved.from_x == 52.5 and saved.from_y == 31.0
    assert saved.to_x == 40.0 and saved.to_y == 22.0
    assert editor.mode == "new"
    assert editor.coordinate_widget("from_coordinates").texts() == ("", "")
    assert editor.coordinate_widget("to_coordinates").texts() == ("", "")

    window._on_event_selected(1)
    QApplication.processEvents()
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    assert widget.texts() == ("52.5", "31")
    click_video(qtbot, window, 2, 2)
    QApplication.processEvents()
    assert window.detection_overlay.selected_detection_id == "ball:0"
    assert widget.texts() == ("52.5", "31")
    assert editor.current_record().from_x == 52.5

    assert widget.handle_mime(payload_mime((55.0, 25.0))) is True
    assert widget.texts() == ("55", "25")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.events[0].record_version == 2
    assert service.events[0].from_x == 55.0 and service.events[0].from_y == 25.0
    assert editor.mode == "new"


def test_import_export_replace_and_import_errors(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "csv.sqlite", "CSV Test")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    csv_path = tmp_path / "events.csv"
    csv_path.write_bytes(
        (HEADER + "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n1,45,1,9,105,0,,,,shot,1\r\n").encode(
            "utf-8"
        )
    )
    window.import_events_csv_path(csv_path)
    wait_idle(qtbot, window, lambda: service.event_count() == 2)
    assert window.event_table.rowCount() == 2
    assert window.event_table.row_texts(0)[11] == "shot"
    assert window.event_table.row_texts(1)[:6] == ["1", "1", "", "15:20", "2", "7"]
    assert service.events[0].match_time_ms == 920_000
    assert service.events[1].score == 1
    assert editor.mode == "new"
    assert window.event_table.selected_event_id() is None
    assert "Imported 2 event(s)" in window.statusBar().currentMessage()

    export_path = tmp_path / "exported.csv"
    window.export_events_csv_path(export_path)
    wait_idle(
        qtbot,
        window,
        lambda: (
            export_path.exists() and "Exported 2 event(s)" in window.statusBar().currentMessage()
        ),
    )
    raw = export_path.read_bytes()
    lines = raw.split(b"\r\n")
    assert lines[0] == b"half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score"
    assert lines[1] == b"1,,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,"
    assert lines[2] == b"1,,45,1,9,105,0,,,,shot,1"
    assert "exported.csv" in window.statusBar().currentMessage()

    bad_csv = tmp_path / "bad.csv"
    bad_csv.write_bytes((HEADER + "1,bad,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n").encode("utf-8"))
    window.import_events_csv_path(bad_csv, confirm_append=False)
    wait_idle(
        qtbot,
        window,
        lambda: "Import failed" in window.statusBar().currentMessage(),
    )
    assert service.event_count() == 2
    assert window.event_table.rowCount() == 2
    assert "match time" in window.statusBar().currentMessage()

    append_csv = tmp_path / "append.csv"
    append_csv.write_bytes((HEADER + "1,20,1,3,10,20,,,,set-piece,\r\n").encode("utf-8"))
    window.import_events_csv_path(append_csv, confirm_append=False)
    wait_idle(qtbot, window, lambda: service.event_count() == 3)
    assert window.event_table.rowCount() == 3

    replace_csv = tmp_path / "replace.csv"
    replace_csv.write_bytes((HEADER + "2,50,2,4,5,6,,,,dribble,\r\n").encode("utf-8"))
    window.import_events_csv_path(replace_csv, replace_existing=True)
    wait_idle(qtbot, window, lambda: service.event_count() == 1)
    assert window.event_table.rowCount() == 1
    assert service.events[0].event_type == "dribble"
    assert service.events[0].half == 2
    assert "Imported 1 event(s)" in window.statusBar().currentMessage()

    open_project(qtbot, window, tmp_path / "empty.sqlite", "Empty")
    empty_out = tmp_path / "empty.csv"
    window.export_events_csv_path(empty_out)
    QApplication.processEvents()
    assert "No events to export" in window.statusBar().currentMessage()
    assert not empty_out.exists()


def test_template_editor_save_rejects_bad_edit_reloads_and_keeps_old_snapshot(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "templates.sqlite", "Template Test")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    fill_pass(editor, to_player="11")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    original = service.events[0]
    assert original.template_version == 3
    assert original.template_snapshot["version"] == 3

    window.templates_action.trigger()
    dialog = window.template_dialog
    assert dialog is not None
    assert dialog.current_template_type() == "pass"
    dialog.set_label("Pass revised")
    dialog.set_visible("to", False)
    dialog.save()
    wait_idle(
        qtbot,
        window,
        lambda: not dialog.is_saving() and "Saved Pass revised" in dialog.status_text(),
    )
    assert service.active_template("pass").version == 4
    assert service.active_template("pass").label == "Pass revised"
    assert service.active_template("pass").field("to").visible is False
    assert "Version 4" in dialog.version_text()
    assert "Saved template Pass revised (pass) v4." in window.statusBar().currentMessage()

    window.new_event_action.trigger()
    QApplication.processEvents()
    assert editor.mode == "new"
    assert editor.template.version == 4
    assert "to" not in editor.field_names_visible()
    assert "Pass revised" in editor.event_type_combo.currentText()

    window.event_table.setCurrentCell(0, 0)
    QApplication.processEvents()
    assert editor.mode == "edit"
    assert editor.template.version == 3
    assert "to" in editor.field_names_visible()
    assert editor.field_widget("to").text() == "11"
    assert editor.current_record().template_version == 3
    set_text(editor, "from", "8")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.events[0].record_version == 2
    assert service.events[0].template_version == 3
    assert service.events[0].template_snapshot["version"] == 3
    assert service.events[0].from_player == 8

    dialog.select_template("shot")
    dialog.set_order("from", dialog.order_spin("time").value())
    dialog.save()
    wait_idle(
        qtbot,
        window,
        lambda: not dialog.is_saving() and dialog.error_text() != "",
    )
    assert "field orders must be unique" in dialog.error_text()
    assert service.active_template("shot").version == 2

    raw = json.loads(templates_path.read_text(encoding="utf-8"))
    for template in raw["templates"]:
        if template["event_type"] == "pass":
            template["label"] = "Pass Reloaded"
    templates_path.write_text(json.dumps(raw, indent=2), encoding="utf-8")
    dialog.select_template("pass")
    dialog.reload_button.click()
    wait_idle(
        qtbot,
        window,
        lambda: not dialog.is_saving() and "Reloaded" in dialog.status_text(),
    )
    assert dialog.label_edit.text() == "Pass Reloaded"
    assert service.active_template("pass").label == "Pass Reloaded"
    assert service.events[0].template_snapshot["label"] == "Pass"
    assert service.events[0].template_snapshot["version"] == 3

    dialog.close()
    QApplication.processEvents()
    assert window.template_dialog is None


def test_template_editor_saves_without_open_project(qtbot, app_window: MainWindow) -> None:
    window = app_window
    assert window.event_service is None
    window.templates_action.trigger()
    dialog = window.template_dialog
    assert dialog is not None
    dialog.set_label("Pass Offline")
    dialog.save()
    wait_idle(
        qtbot,
        window,
        lambda: not dialog.is_saving() and "Saved Pass Offline" in dialog.status_text(),
    )
    assert window.event_service is None
    assert window.event_editor.event_type_combo.currentText() == "Pass Offline"
    dialog.close()
    QApplication.processEvents()
    assert window.template_dialog is None


def test_shot_json_actions_export_and_import_in_app(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.import_shot_json_action.isEnabled() is False
    assert window.export_shot_json_action.isEnabled() is False
    open_project(qtbot, window, tmp_path / "shots.sqlite", "Shot Match")
    assert window.import_shot_json_action.isEnabled() is True
    assert window.export_shot_json_action.isEnabled() is True
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    no_shots = tmp_path / "no-shots.json"
    window.export_shot_json_path(no_shots)
    QApplication.processEvents()
    assert "No events to export" in window.statusBar().currentMessage()
    assert not no_shots.exists()

    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("shot"))
    QApplication.processEvents()
    assert "goalkeeper_coordinates" in editor.field_names_visible()
    set_combo(editor, "half", 1)
    set_text(editor, "time", "23:15")
    set_combo(editor, "team", 2)
    set_text(editor, "from", "11")
    set_coords(editor, "from_coordinates", "20", "41.8")
    set_combo(editor, "score", 1)
    set_coords(editor, "goalkeeper_coordinates", "3.5", "36.1")
    defenders = editor.coordinate_list_widget("defenders")
    assert defenders is not None
    defenders.add_row("18.3", "45.3")
    defenders.add_row("14.6", "42.1")
    defenders.add_row("", "")
    teammates = editor.coordinate_list_widget("teammates")
    assert teammates is not None
    teammates.add_row("25", "30")
    set_combo(editor, "shot_body_part", "Right Foot")
    set_combo(editor, "play_pattern", "Regular Play")
    set_combo(editor, "shot_technique", "Normal")
    set_combo(editor, "shot_first_time", True)
    set_combo(editor, "under_pressure", False)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.event_count() == 1
    assert service.events[0].get_value("defenders") == [[18.3, 45.3], [14.6, 42.1]]

    exported = tmp_path / "shot.json"
    window.export_shot_json_path(exported)
    wait_idle(
        qtbot,
        window,
        lambda: exported.exists() and "Exported 1 shot(s)" in window.statusBar().currentMessage(),
    )
    raw = exported.read_bytes()
    assert b"\r\n" in raw and not raw.startswith(b"\xef\xbb\xbf")
    document = json.loads(raw.decode("utf-8"))
    assert list(document) == ["shots"]
    entry = document["shots"][0]
    assert entry["time"] == "23:15"
    assert entry["team"] == "team2"
    assert entry["score"] == 1
    assert entry["shot"] == [20, 41.8]
    assert entry["goalkeeper"] == [3.5, 36.1]
    assert entry["defenders"] == [[18.3, 45.3], [14.6, 42.1]]
    assert entry["teammates"] == [[25, 30]]
    assert entry["shot_body_part"] == "Right Foot"
    assert entry["shot_first_time"] is True
    assert entry["under_pressure"] is False

    incoming = tmp_path / "incoming-shot.json"
    incoming.write_text(
        json.dumps(
            {
                "shots": [
                    {
                        "time": "23:15",
                        "team": "team2",
                        "score": 0,
                        "shot": [21.0, 40.5],
                        "goalkeeper": [2.0, 34.0],
                        "defenders": [[17.0, 44.0]],
                        "teammates": [],
                        "shot_body_part": "Left Foot",
                        "play_pattern": "From Counter",
                        "shot_technique": "",
                        "shot_first_time": False,
                        "under_pressure": True,
                    },
                    {"time": "61:12", "team": "team2", "shot": [90.0, 40.0]},
                ]
            }
        ),
        encoding="utf-8",
    )
    window.import_shot_json_path(incoming)
    wait_idle(qtbot, window, lambda: window.last_shot_import_result is not None)
    result = window.last_shot_import_result
    assert result is not None
    assert result.updated_count == 1
    assert result.unchanged_count == 0
    assert len(result.unmatched) == 1
    message = window.statusBar().currentMessage()
    assert "Shot JSON import: 1 updated, 0 unchanged, 1 unmatched, 0 ambiguous" in message
    assert "61:12 team2" in message
    assert editor.mode == "new"
    assert window.event_table.rowCount() == 1
    updated = service.events[0]
    assert updated.from_x == 21.0 and updated.from_y == 40.5
    assert updated.score == 1
    assert updated.get_value("goalkeeper_coordinates") == (2.0, 34.0)
    assert updated.get_value("defenders") == [[17.0, 44.0]]
    assert updated.get_value("teammates") == [[25.0, 30.0]]
    assert updated.get_value("shot_body_part") == "Left Foot"
    assert updated.get_value("play_pattern") == "From Counter"
    assert updated.get_value("shot_technique") == "Normal"
    assert updated.get_value("shot_first_time") is False
    assert updated.get_value("under_pressure") is True

    bad = tmp_path / "bad-shot.json"
    bad.write_text('{"shots": [{"time": "bad", "team": "team2"}]}', encoding="utf-8")
    window.import_shot_json_path(bad)
    wait_idle(qtbot, window, lambda: "Import failed" in window.statusBar().currentMessage())
    assert "time:" in window.statusBar().currentMessage()
    assert service.event_count() == 1
    assert service.events[0].from_x == 21.0

    window.new_event_action.trigger()
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("pass"))
    QApplication.processEvents()
    open_project(qtbot, window, tmp_path / "pass-only.sqlite", "Passes")
    assert window.last_shot_import_result is None
    editor = window.event_editor
    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    pass_only = tmp_path / "pass-only.json"
    window.export_shot_json_path(pass_only)
    QApplication.processEvents()
    assert "No shot events to export" in window.statusBar().currentMessage()
    assert not pass_only.exists()


def test_event_table_inline_edit_updates_record_and_reverts_invalid_values(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "table-edit.sqlite", "Table Edit")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    assert service.events[0].from_player == 7

    window.event_table.item(0, 5).setText("9")
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.events[0].from_player == 9
            and "Updated event #1" in window.statusBar().currentMessage()
        ),
    )
    updated = service.events[0]
    assert updated.from_player == 9
    assert updated.record_version == 2
    assert window.event_table.row_texts(0)[5] == "9"
    assert window.event_table.selected_event_id() == 1
    assert editor.mode == "new"
    assert service.templates.get("pass").version == 3

    window.event_table.item(0, 4).setText("1")
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.events[0].team == 1
            and "Updated event #1" in window.statusBar().currentMessage()
        ),
    )
    assert service.events[0].team == 1
    assert service.events[0].record_version == 3
    assert window.event_table.row_texts(0)[4] == "1"

    window._on_event_selected(1)
    QApplication.processEvents()
    assert editor.mode == "edit" and editor.current_record().team == 1
    window.event_table.item(0, 4).setText("2")
    wait_idle(
        qtbot,
        window,
        lambda: (
            service.events[0].team == 2
            and editor.current_record().team == 2
            and "Updated event #1" in window.statusBar().currentMessage()
        ),
    )
    assert editor.mode == "edit"
    assert editor.field_widget("team").currentData() == 2

    version_before = service.events[0].record_version
    window.event_table.item(0, 5).setText("oops")
    QApplication.processEvents()
    assert "Invalid From player" in window.statusBar().currentMessage()
    assert service.events[0].from_player == 9
    assert service.events[0].record_version == version_before
    assert window.event_table.row_texts(0)[5] == "9"
    assert window.event_table.selected_event_id() == 1


def test_event_table_inline_edit_failure_restores_table(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "table-failure.sqlite", "Table Failure")
    editor = window.event_editor
    service = window.event_service
    assert service is not None

    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)

    window.event_table.item(0, 5).setText("0")
    wait_idle(
        qtbot,
        window,
        lambda: (
            "Update failed" in window.statusBar().currentMessage()
            and window.event_runner.pending_count() == 0
        ),
    )
    assert "from: must be at least 1" in window.statusBar().currentMessage()
    assert service.events[0].from_player == 7
    assert service.events[0].record_version == 1
    assert window.event_table.row_texts(0)[5] == "7"
    assert window.event_table.selected_event_id() == 1


def test_event_table_context_menu_delete_removes_row(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "table-delete.sqlite", "Table Delete")
    editor = window.event_editor
    service = window.event_service
    assert service is not None
    window.confirm_delete = False

    fill_pass(editor)
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 1)
    window.new_event_action.trigger()
    fill_pass(editor, time="00:20", team=1, from_player="9", x="100", y="34")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, 2, expect_count=2)
    assert window.event_table.rowCount() == 2

    menu = window.event_table.context_menu_for_row(1)
    assert menu is not None
    assert [action.text() for action in menu.actions()] == ["Delete event #1"]
    menu.actions()[0].trigger()
    wait_idle(
        qtbot,
        window,
        lambda: service.event_count() == 1 and editor.mode == "new",
    )
    assert window.event_table.rowCount() == 1
    assert window.event_table.row_texts(0)[5] == "9"
    assert window.event_table.selected_event_id() is None
    assert editor.current_record().id is None
    assert "Event deleted" in window.statusBar().currentMessage()

    window.event_table.deleteRequested.emit(2)
    wait_idle(qtbot, window, lambda: service.event_count() == 0)
    assert window.event_table.rowCount() == 0
    assert window.event_table.selected_event_id() is None
    assert "Event deleted" in window.statusBar().currentMessage()


def test_sort_by_frame_button_orders_display_and_keeps_storage_order(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, templates_path)
    db_path = tmp_path / "frame-sort.sqlite"
    service = EventService.open(db_path, schema=schema, templates=manager, project_name="Sort")
    service.create_event(
        EventRecord(
            half=1,
            frame_index=300,
            match_time_ms=15_000,
            event_type="pass",
            team=2,
            from_player=7,
            from_x=12.5,
            from_y=30.0,
            to_player=11,
            to_x=40.0,
            to_y=22.0,
            score=1,
        )
    )
    service.create_event(
        EventRecord(
            half=1,
            frame_index=100,
            match_time_ms=5_000,
            event_type="pass",
            team=2,
            from_player=7,
            from_x=12.5,
            from_y=30.0,
            to_player=11,
            to_x=40.0,
            to_y=22.0,
            score=1,
        )
    )
    service.create_event(
        EventRecord(
            half=2,
            frame_index=50,
            match_time_ms=91_000,
            event_type="shot",
            team=1,
            from_player=9,
            from_x=100.0,
            from_y=34.0,
            score=1,
        )
    )
    window = app_window
    assert window.sort_by_frame_button.isEnabled() is False
    window.open_project_path(db_path)
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    assert window.sort_by_frame_button.isEnabled() is True
    table = window.event_table
    assert [table.event_id_for_row(row) for row in range(3)] == [3, 2, 1]
    assert table.select_event_id(1)

    window.sort_by_frame_button.click()
    QApplication.processEvents()
    assert [table.event_id_for_row(row) for row in range(3)] == [3, 1, 2]
    assert [table.item(row, 0).text() for row in range(3)] == ["3", "1", "2"]
    assert table.selected_event_id() == 1
    assert "Events sorted by frame (3)." in window.statusBar().currentMessage()
    assert [record.id for record in window.event_service.events] == [2, 1, 3]


def test_hide_events_button_filters_selected_event_types(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, templates_path)
    db_path = tmp_path / "hide-events.sqlite"
    service = EventService.open(db_path, schema=schema, templates=manager, project_name="Hide")
    pass_record = EventRecord(
        half=1,
        frame_index=10,
        match_time_ms=1_000,
        event_type="pass",
        team=1,
        from_player=7,
        from_x=12.5,
        from_y=30.0,
        to_player=11,
        to_x=40.0,
        to_y=22.0,
        score=1,
    )
    sub_record = EventRecord(
        half=1,
        frame_index=20,
        match_time_ms=2_000,
        event_type="substitution",
        team=1,
        from_player=66,
        to_player=88,
    )
    dribble_record = EventRecord(
        half=1,
        frame_index=30,
        match_time_ms=3_000,
        event_type="dribble",
        team=2,
        from_player=5,
        from_x=50.0,
        from_y=10.0,
        to_x=55.0,
        to_y=12.0,
        score=1,
    )
    created = [
        service.create_event(pass_record),
        service.create_event(sub_record),
        service.create_event(dribble_record),
    ]
    pass_id, sub_id, dribble_id = [record.id for record in created]
    window = app_window
    button = window.hide_events_button
    table = window.event_table
    assert button.isEnabled() is True
    assert button.x() < window.sort_by_frame_button.x()
    assert abs(button.y() - window.sort_by_frame_button.y()) <= 2
    window.open_project_path(db_path)
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    assert table.event_count() == 3
    assert table.isVisible() is True
    assert table.select_event_id(sub_id)

    menu = window._build_hide_events_menu()
    actions = {action.text(): action for action in menu.actions() if action.isCheckable()}
    assert set(actions) == set(schema.event_types)
    assert all(action.isChecked() is False for action in actions.values())
    show_all = next(
        action for action in menu.actions() if action.objectName() == "show_all_events_action"
    )
    assert show_all.isEnabled() is False

    actions["substitution"].setChecked(True)
    QApplication.processEvents()
    assert table.event_count() == 2
    visible_ids = [table.event_id_for_row(row) for row in range(table.event_count())]
    assert sub_id not in visible_ids
    assert set(visible_ids) == {pass_id, dribble_id}
    assert table.selected_event_id() is None
    assert [record.id for record in window.event_service.events] == [
        pass_id,
        sub_id,
        dribble_id,
    ]
    assert "substitution events hidden." in window.statusBar().currentMessage()
    menu.close()
    menu.deleteLater()

    window._on_show_all_events()
    QApplication.processEvents()
    assert table.event_count() == 3
    assert "All event types shown." in window.statusBar().currentMessage()


def test_hide_events_menu_stays_open_for_multiple_toggles(
    qtbot, app_window: MainWindow, templates_path: Path, tmp_path: Path
) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, templates_path)
    db_path = tmp_path / "hide-events-multi.sqlite"
    service = EventService.open(db_path, schema=schema, templates=manager, project_name="Hide")
    pass_id = service.create_event(
        EventRecord(
            half=1,
            frame_index=10,
            match_time_ms=1_000,
            event_type="pass",
            team=1,
            from_player=7,
            from_x=12.5,
            from_y=30.0,
            to_player=11,
            to_x=40.0,
            to_y=22.0,
            score=1,
        )
    ).id
    sub_id = service.create_event(
        EventRecord(
            half=1,
            frame_index=20,
            match_time_ms=2_000,
            event_type="substitution",
            team=1,
            from_player=66,
            to_player=88,
        )
    ).id
    shot_id = service.create_event(
        EventRecord(
            half=1,
            frame_index=30,
            match_time_ms=3_000,
            event_type="shot",
            team=1,
            from_player=9,
            from_x=100.0,
            from_y=34.0,
            score=1,
        )
    ).id
    window = app_window
    window.open_project_path(db_path)
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    menu = window._build_hide_events_menu()
    actions = {action.text(): action for action in menu.actions() if action.isCheckable()}
    menu.popup(QPoint(0, 0))
    QApplication.processEvents()
    assert menu.isVisible() is True

    QTest.mouseClick(
        menu,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        menu.actionGeometry(actions["substitution"]).center(),
    )
    QApplication.processEvents()
    assert actions["substitution"].isChecked() is True
    assert menu.isVisible() is True
    assert window.event_table.event_count() == 2

    QTest.mouseClick(
        menu,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
        menu.actionGeometry(actions["shot"]).center(),
    )
    QApplication.processEvents()
    assert actions["shot"].isChecked() is True
    assert menu.isVisible() is True
    visible_ids = [
        window.event_table.event_id_for_row(row) for row in range(window.event_table.event_count())
    ]
    assert visible_ids == [pass_id]
    assert set(window.event_table.hidden_event_types()) == {"substitution", "shot"}
    assert sub_id not in visible_ids
    assert shot_id not in visible_ids
    menu.close()
    menu.deleteLater()


def test_event_table_resize_handle_and_reset_size(
    qtbot, app_window: MainWindow, templates_path: Path
) -> None:
    window = app_window
    table = window.event_table
    handle = window.event_table_resize_handle
    canvas = window.video_canvas
    reset_button = window.reset_event_table_button
    assert window.sort_by_frame_button.x() < reset_button.x()
    assert abs(window.sort_by_frame_button.y() - reset_button.y()) <= 2
    assert handle.isVisible() is True
    assert handle.y() + handle.height() <= window.hide_events_button.y()

    QApplication.processEvents()
    default_height = table.default_panel_height(
        window.main_splitter.height(), ratio=EVENT_TABLE_HEIGHT_RATIO
    )
    assert table.height() == default_height
    canvas_height_before = canvas.height()

    window._on_event_table_drag_started()
    window._on_event_table_drag_moved(-120)
    window._on_event_table_drag_finished()
    QApplication.processEvents()
    assert table.height() == default_height + 120
    assert canvas.height() < canvas_height_before

    window._on_event_table_drag_started()
    window._on_event_table_drag_moved(10_000)
    window._on_event_table_drag_finished()
    QApplication.processEvents()
    assert table.height() == table.minimum_panel_height()

    window._on_event_table_drag_started()
    window._on_event_table_drag_moved(-10_000)
    window._on_event_table_drag_finished()
    QApplication.processEvents()
    assert canvas.height() >= canvas.minimumHeight()
    maximum = table.height()
    assert maximum > default_height
    assert table.maximumHeight() == maximum

    reset_button.click()
    QApplication.processEvents()
    assert table.height() == table.default_panel_height(
        window.main_splitter.height(), ratio=EVENT_TABLE_HEIGHT_RATIO
    )
    assert "Event list size reset." in window.statusBar().currentMessage()


def test_editor_cycle_shortcuts_change_event_type_team_and_score(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "cycle.sqlite", "Cycle Test")
    editor = window.event_editor
    overlay = window.detection_overlay
    window.activateWindow()
    overlay.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()

    type_combo = editor.event_type_combo
    types = [type_combo.itemData(index) for index in range(type_combo.count())]
    start_index = type_combo.currentIndex()
    assert editor.current_event_type() == types[start_index]

    QTest.keyClick(overlay, Qt.Key.Key_Z)
    QApplication.processEvents()
    next_index = (start_index + 1) % len(types)
    assert type_combo.currentIndex() == next_index
    assert editor.current_event_type() == types[next_index]
    assert editor.current_record().event_type == types[next_index]

    team_combo = editor.field_widget("team")
    assert isinstance(team_combo, QComboBox)
    assert editor.current_record().team is None
    QTest.keyClick(overlay, Qt.Key.Key_X)
    QApplication.processEvents()
    assert team_combo.currentData() == 1
    assert editor.current_record().team == 1
    QTest.keyClick(team_combo, Qt.Key.Key_X)
    QApplication.processEvents()
    assert team_combo.currentData() == 2
    assert editor.current_record().team == 2
    QTest.keyClick(team_combo, Qt.Key.Key_X, Qt.KeyboardModifier.ControlModifier)
    QApplication.processEvents()
    assert team_combo.currentData() == 2

    score_combo = editor.field_widget("score")
    assert isinstance(score_combo, QComboBox)
    assert score_combo.currentData() == 1
    QTest.keyClick(overlay, Qt.Key.Key_C)
    QApplication.processEvents()
    assert score_combo.currentData() == 0
    assert editor.current_record().score == 0
    QTest.keyClick(score_combo, Qt.Key.Key_C)
    QApplication.processEvents()
    assert score_combo.currentData() == 1
    assert editor.current_record().score == 1

    from_edit = editor.field_widget("from")
    assert isinstance(from_edit, QLineEdit)
    from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()
    QTest.keyClick(from_edit, Qt.Key.Key_C)
    QApplication.processEvents()
    assert from_edit.text() == ""
    assert score_combo.currentData() == 0
    assert editor.current_record().score == 0

    QTest.keyClick(type_combo, Qt.Key.Key_Z)
    QApplication.processEvents()
    assert type_combo.currentIndex() == (next_index + 1) % len(types)
    assert editor.current_event_type() == types[(next_index + 1) % len(types)]
