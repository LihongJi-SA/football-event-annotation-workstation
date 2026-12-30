from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import QMimeData, QPoint, QPointF, Qt
from PySide6.QtGui import (
    QColor,
    QDragEnterEvent,
    QDragLeaveEvent,
    QDropEvent,
    QPalette,
    QWheelEvent,
)
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QComboBox, QLineEdit

from app.annotation.event_model import EventRecord
from app.annotation.schema import load_event_schema, parse_event_schema
from app.annotation.templates import TemplateManager, parse_templates
from app.core.paths import CONFIG_DIR
from app.detection.coordinate_service import (
    DETECTION_MIME_TYPE,
    DetectionDragPayload,
)
from app.ui.event_editor import (
    ALIGN_HIGHLIGHT_FADE_INTERVAL_MS,
    ALIGN_HIGHLIGHT_FADE_MS,
    CoordinatePairWidget,
    EventEditorWidget,
    VideoFrameContext,
)


def make_editor(qtbot) -> EventEditorWidget:
    schema = load_event_schema()
    manager = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    editor = EventEditorWidget(schema, manager)
    qtbot.addWidget(editor)
    return editor


def frame_context(
    *,
    half: int = 1,
    match_time_ms: int = 15_000,
    elapsed_ms: int = 15_000,
    frame_index: int = 450,
    pts: int = 450,
) -> VideoFrameContext:
    return VideoFrameContext(
        half=half,
        match_time_ms=match_time_ms,
        elapsed_ms=elapsed_ms,
        frame_index=frame_index,
        pts=pts,
        time_base="1/30",
    )


def set_combo(editor: EventEditorWidget, name: str, value: object) -> None:
    widget = editor.field_widget(name)
    assert isinstance(widget, QComboBox)
    index = widget.findData(value)
    assert index >= 0, f"{value!r} not found in {name} combo"
    widget.setCurrentIndex(index)


def set_text(editor: EventEditorWidget, name: str, text: str) -> None:
    widget = editor.field_widget(name)
    assert isinstance(widget, QLineEdit)
    widget.setText(text)


def set_coords(editor: EventEditorWidget, name: str, x: str, y: str) -> None:
    widget = editor.coordinate_widget(name)
    assert widget is not None
    widget.x_edit.setText(x)
    widget.y_edit.setText(y)


def fill_minimal_pass(editor: EventEditorWidget) -> None:
    set_combo(editor, "team", 2)
    set_text(editor, "from", "7")
    set_coords(editor, "from_coordinates", "12.5", "30")


def detection_payload(
    *, pitch: tuple[float, float] | None = (52.5, 31.0), source_id: str = "7"
) -> DetectionDragPayload:
    return DetectionDragPayload(
        frame_index=0,
        detection_id=f"player:{source_id}",
        kind="player",
        source_id=source_id,
        bbox=(8.0, 8.0, 24.0, 32.0),
        confidence=0.91,
        pitch_coordinates=pitch,
        image_bottom_center=(16.0, 32.0),
        half=1,
        match_time_ms=0,
    )


def mime_for(payload: DetectionDragPayload) -> QMimeData:
    mime = QMimeData()
    mime.setData(DETECTION_MIME_TYPE, payload.to_json_bytes())
    return mime


def test_new_event_defaults_are_empty_and_context_supplies_automatic_fields(qtbot) -> None:
    editor = make_editor(qtbot)
    assert editor.mode == "new"
    assert editor.field_names_visible() == [
        "half",
        "frame",
        "time",
        "team",
        "from",
        "from_coordinates",
        "score",
        "to",
        "to_coordinates",
    ]
    assert editor.current_record().team is None
    assert editor.current_record().score == 1
    assert editor.field_widget("score").currentData() == 1
    assert editor.current_record().from_player is None
    assert editor.coordinate_widget("from_coordinates").texts() == ("", "")
    assert editor.badge_text("half") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"
    assert editor.badge_text("team") == "manual"
    assert editor.badge_text("from_coordinates") == "auto · detection"
    assert editor.field_widget("frame").text() == ""
    assert not hasattr(editor, "use_frame_button")
    assert not hasattr(editor, "mode_label")
    assert not hasattr(editor, "video_context_label")
    assert not hasattr(editor, "summary_label")
    assert not hasattr(editor, "message_label")
    assert not hasattr(editor, "delete_button")
    deleted: list[tuple[int, int]] = []
    editor.deleteRequested.connect(lambda event_id, version: deleted.append((event_id, version)))
    editor.request_delete()
    assert deleted == []

    context = frame_context(half=2, match_time_ms=46_500, elapsed_ms=1_500, frame_index=45, pts=45)
    editor.start_new_event(context=context)
    record = editor.current_record()
    assert record.half == 2
    assert record.match_time_ms == 46_500
    assert record.video_elapsed_ms == 1_500
    assert record.frame_index == 45
    assert record.video_pts == 45
    assert record.video_time_base == "1/30"
    assert editor.field_widget("half").currentData() == 2
    assert editor.field_widget("frame").text() == "45"
    assert editor.field_widget("time").text() == "00:46"


def test_jump_buttons_sit_right_of_clear_and_emit_requests(qtbot) -> None:
    editor = make_editor(qtbot)
    requests: list[float] = []
    editor.jumpRequested.connect(requests.append)
    buttons_layout = editor.action_buttons_widget.layout()
    assert editor.jump_backward_button.text() == "-5s"
    assert editor.jump_forward_button.text() == "+5s"
    clear_index = buttons_layout.indexOf(editor.clear_button)
    assert buttons_layout.indexOf(editor.jump_backward_button) == clear_index + 1
    assert buttons_layout.indexOf(editor.jump_forward_button) == clear_index + 2
    editor.jump_backward_button.click()
    editor.jump_forward_button.click()
    assert requests == [-5.0, 5.0]


def test_new_event_prefills_last_team_without_inheriting_other_values(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context()
    editor.start_new_event(context=context)
    fill_minimal_pass(editor)
    set_text(editor, "to", "11")
    set_coords(editor, "to_coordinates", "40", "22")
    assert editor.validate_draft() == []

    editor.start_new_event(context=context)
    record = editor.current_record()
    assert record.team == 2
    assert editor.field_widget("team").currentData() == 2
    assert record.from_player is None
    assert record.from_x is None and record.from_y is None
    assert record.to_player is None
    assert record.half == 1 and record.match_time_ms == 15_000
    assert editor.field_widget("half").currentData() == 1

    set_combo(editor, "team", 1)
    editor.clear_button.click()
    assert editor.current_record().team == 1
    assert editor.field_widget("team").currentData() == 1


def test_required_and_optional_validation_and_save_emits_record(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)

    editor.save_button.click()
    assert saved == []
    assert "team: is required" in editor.validation_errors()
    assert "is required" in editor.field_error_text("team")
    assert "is required" in editor.field_error_text("from")
    assert "is required" in editor.field_error_text("from_coordinates")
    assert "is required" in editor.field_error_text("to")
    assert "is required" in editor.field_error_text("to_coordinates")

    fill_minimal_pass(editor)
    assert "is required" in editor.field_error_text("to")
    assert "is required" in editor.field_error_text("to_coordinates")
    set_combo(editor, "score", 0)
    assert editor.validate_draft() == []
    editor.save_button.click()
    assert len(saved) == 1
    record = saved[0]
    assert record.event_type == "pass"
    assert record.half == 1 and record.match_time_ms == 15_000
    assert record.team == 2 and record.from_player == 7
    assert record.from_x == 12.5 and record.from_y == 30.0
    assert record.to_player is None and record.to_x is None
    assert record.score == 0
    assert record.id is None


def test_manual_edit_marks_badge_and_parse_errors_block_save(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)

    set_text(editor, "from", "abc")
    assert "manual" in editor.badge_text("from")
    assert "whole number" in editor.field_error_text("from")
    set_text(editor, "time", "25:99")
    assert "MM:SS" in editor.field_error_text("time")
    editor.save_button.click()
    assert saved == []
    assert editor.is_busy() is False

    set_text(editor, "from", "7")
    set_text(editor, "time", "15:30")
    assert editor.field_error_text("from") == ""
    assert editor.field_error_text("time") == ""
    assert editor.current_record().match_time_ms == 930_000


def test_partial_coordinates_and_manual_override_badge(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    set_combo(editor, "team", 1)
    set_text(editor, "from", "7")
    set_coords(editor, "from_coordinates", "12.5", "")
    issues = editor.validation_errors()
    assert any("requires both x and y" in issue for issue in issues)
    assert "both x and y" in editor.field_error_text("from_coordinates")
    assert editor.badge_text("from_coordinates") == "auto · detection (manual override)"

    set_coords(editor, "from_coordinates", "12.5", "30")
    set_combo(editor, "score", 0)
    assert editor.validate_draft() == []
    assert editor.badge_text("from_coordinates") == "auto · detection (manual override)"
    assert editor.badge_text("half") == "auto · video"


def test_event_type_switch_rebuilds_visible_fields_and_score_rules(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context()
    editor.start_new_event(context=context)
    fill_minimal_pass(editor)
    assert editor.current_record().from_player == 7

    combo = editor.event_type_combo
    assert editor.current_record().score == 1
    combo.setCurrentIndex(combo.findData("shot"))
    assert editor.template.event_type == "shot"
    assert editor.current_record().event_type == "shot"
    assert "score" in editor.field_names_visible()
    assert editor.current_record().score == 0
    assert editor.field_widget("score").currentData() == 0
    assert "to" not in editor.field_names_visible()
    assert "to_coordinates" not in editor.field_names_visible()
    assert editor.coordinate_widget("from_coordinates").texts() == ("12.5", "30")
    assert editor.current_record().team == 2

    set_combo(editor, "score", 1)
    assert editor.validate_draft() == []
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1 and saved[0].event_type == "shot" and saved[0].score == 1

    combo.setCurrentIndex(combo.findData("pass"))
    assert editor.current_record().event_type == "pass"
    assert editor.current_record().score == 1
    assert "score" in editor.field_names_visible()
    assert "to" in editor.field_names_visible()
    assert "to_coordinates" in editor.field_names_visible()
    issues = editor.validation_errors()
    assert any("to: is required" in issue for issue in issues)
    assert any("to_coordinates: is required" in issue for issue in issues)
    assert not any("score" in issue for issue in issues)

    set_combo(editor, "score", 0)
    assert editor.validate_draft() == []

    combo.setCurrentIndex(combo.findData("corner"))
    assert editor.current_record().event_type == "corner"
    assert "score" not in editor.field_names_visible()
    assert any(
        "only applies to pass, dribble, shot, cross, penalty" in issue
        for issue in editor.validation_errors()
    )


def test_pass_and_dribble_score_zero_makes_to_fields_optional(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    assert editor.current_record().score == 1
    fill_minimal_pass(editor)

    set_combo(editor, "score", 0)
    assert editor.validate_draft() == []
    assert editor.field_error_text("to") == ""
    assert editor.field_error_text("to_coordinates") == ""

    set_combo(editor, "score", 1)
    assert "is required" in editor.field_error_text("to")
    assert "is required" in editor.field_error_text("to_coordinates")
    set_text(editor, "to", "11")
    set_coords(editor, "to_coordinates", "40.5", "22.1")
    assert editor.validate_draft() == []

    dribble_index = editor.event_type_combo.findData("dribble")
    assert dribble_index >= 0
    editor.event_type_combo.setCurrentIndex(dribble_index)
    assert editor.template.event_type == "dribble"
    assert "to" not in editor.field_names_visible()
    assert "to_coordinates" in editor.field_names_visible()
    assert "score" in editor.field_names_visible()
    assert editor.current_record().to_player == 11
    assert editor.validate_draft() == []

    set_combo(editor, "score", 0)
    set_coords(editor, "to_coordinates", "", "")
    assert editor.validate_draft() == []
    set_combo(editor, "score", 1)
    assert "is required" in editor.field_error_text("to_coordinates")


def test_save_failure_status_lists_complete_reasons(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    statuses: list[str] = []
    editor.statusMessage.connect(statuses.append)
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)

    editor.save_button.click()
    assert saved == []
    assert statuses[-1] == (
        "Cannot save: Team: is required; From player number: is required; "
        "From coordinates: is required; To player number: is required; "
        "To coordinates: is required"
    )

    set_text(editor, "from", "oops")
    editor.save_button.click()
    assert "validation issue(s)" not in statuses[-1]
    assert "From player number: must be a whole number" in statuses[-1]


def test_dribble_saves_with_destination_coordinates_without_to_player(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context(), event_type="dribble")
    statuses: list[str] = []
    editor.statusMessage.connect(statuses.append)
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    assert editor.current_record().score == 1
    assert "to" not in editor.field_names_visible()
    assert "to_coordinates" in editor.field_names_visible()

    fill_minimal_pass(editor)
    editor.save_button.click()
    assert saved == []
    assert statuses[-1] == "Cannot save: To coordinates: is required"

    set_coords(editor, "to_coordinates", "40.5", "22.1")
    assert editor.validate_draft() == []
    editor.save_button.click()
    assert len(saved) == 1
    record = saved[0]
    assert record.event_type == "dribble"
    assert record.score == 1
    assert record.to_player is None
    assert record.to_x == 40.5 and record.to_y == 22.1


def test_new_draft_score_defaults_and_type_switch_respects_manual_score(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context()
    expected = {"pass": 1, "dribble": 1, "penalty": 1, "shot": 0, "cross": 0}
    for event_type, expected_score in expected.items():
        editor.start_new_event(context=context, event_type=event_type)
        assert editor.current_record().score == expected_score
        assert editor.field_widget("score").currentData() == expected_score
    for event_type in ("corner", "set-piece"):
        editor.start_new_event(context=context, event_type=event_type)
        assert editor.current_record().score is None
        assert "score" not in editor.field_names_visible()

    editor.start_new_event(context=context, event_type="pass")
    set_combo(editor, "score", 0)
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("shot"))
    assert editor.current_record().score == 0
    combo.setCurrentIndex(combo.findData("pass"))
    assert editor.current_record().score == 0


def test_detection_click_autofill_respects_manual_values_and_uncalibrated_detections(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None

    to_widget = editor.coordinate_widget("to_coordinates")
    assert to_widget is not None

    filled, message = editor.fill_coordinates_from_detection((52.5, 31.0), "Player 7")
    assert filled is True
    assert "auto-filled" in message
    assert "Next click fills To coordinates" in message
    assert widget.texts() == ("52.5", "31")
    assert editor.badge_text("from_coordinates") == "auto · detection"
    assert editor.current_record().from_x == 52.5
    assert editor.current_record().from_y == 31.0
    assert to_widget.texts() == ("", "")

    filled, message = editor.fill_coordinates_from_detection((60.0, 20.0), "Player 8")
    assert filled is True
    assert "To coordinates auto-filled" in message
    assert widget.texts() == ("52.5", "31")
    assert to_widget.texts() == ("60", "20")
    assert editor.badge_text("to_coordinates") == "auto · detection"
    assert editor.current_record().to_x == 60.0 and editor.current_record().to_y == 20.0

    filled, message = editor.fill_coordinates_from_detection((70.0, 40.0), "Player 10")
    assert filled is False
    assert "already filled" in message
    assert "drag" in message
    assert widget.texts() == ("52.5", "31")
    assert to_widget.texts() == ("60", "20")

    filled, message = editor.fill_coordinates_from_detection(None, "Player 9")
    assert filled is False
    assert "no pitch coordinates" in message
    assert widget.texts() == ("52.5", "31")
    assert to_widget.texts() == ("60", "20")

    widget.x_edit.setText("10")
    assert editor.badge_text("from_coordinates") == "auto · detection (manual override)"
    filled, message = editor.fill_coordinates_from_detection((52.5, 31.0), "Player 7")
    assert filled is False
    assert "already filled" in message
    assert widget.texts() == ("10", "31")
    assert to_widget.texts() == ("60", "20")
    assert editor.current_record().from_x == 10.0 and editor.current_record().from_y == 31.0

    to_widget.x_edit.setText("33")
    filled, message = editor.fill_coordinates_from_detection((12.0, 34.0), "Player 12")
    assert filled is False
    assert "kept" in message
    assert widget.texts() == ("10", "31")
    assert to_widget.texts() == ("33", "20")


def test_drag_drop_fills_coordinates_explicitly_and_marks_manual_override(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    widget.x_edit.setText("10")
    widget.y_edit.setText("20")
    assert "manual override" in editor.badge_text("from_coordinates")

    payload = detection_payload(pitch=(52.5, 31.0))
    statuses: list[str] = []
    editor.statusMessage.connect(statuses.append)
    assert widget.handle_mime(mime_for(payload)) is True
    assert widget.texts() == ("52.5", "31")
    assert editor.current_record().from_x == 52.5
    assert editor.current_record().from_y == 31.0
    assert "manual override" in editor.badge_text("from_coordinates")
    assert "drag-and-drop" in statuses[-1]

    to_widget = editor.coordinate_widget("to_coordinates")
    assert to_widget is not None
    other = detection_payload(pitch=(40.0, 22.0), source_id="11")
    assert to_widget.handle_mime(mime_for(other)) is True
    assert to_widget.texts() == ("40", "22")
    assert editor.current_record().to_x == 40.0 and editor.current_record().to_y == 22.0
    assert editor.badge_text("to_coordinates").startswith("manual")


def test_coordinate_widget_rejects_uncalibrated_invalid_and_foreign_drops(qtbot) -> None:
    widget = CoordinatePairWidget("from_coordinates")
    qtbot.addWidget(widget)
    messages: list[str] = []
    dropped: list[object] = []
    widget.statusMessage.connect(messages.append)
    widget.detectionDropped.connect(lambda _name, payload: dropped.append(payload))
    widget.set_values("1", "2")

    uncalibrated = detection_payload(pitch=None, source_id="9")
    assert widget.handle_mime(mime_for(uncalibrated)) is False
    assert dropped == []
    assert widget.texts() == ("1", "2")
    assert "no pitch coordinates" in messages[-1]

    bad_mime = QMimeData()
    bad_mime.setData(DETECTION_MIME_TYPE, b"{not json")
    assert widget.handle_mime(bad_mime) is False
    assert "Invalid detection drop" in messages[-1]

    foreign = QMimeData()
    foreign.setText("hello")
    assert widget.handle_mime(foreign) is False
    assert "not a detection box" in messages[-1]
    assert dropped == []

    calibrated = detection_payload(pitch=(3.0, 4.0))
    assert widget.handle_mime(mime_for(calibrated)) is True
    assert len(dropped) == 1


def test_coordinate_widget_accepts_real_qt_drag_and_drop_events(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    payload = detection_payload(pitch=(33.5, 44.5))
    mime = mime_for(payload)

    enter = QDragEnterEvent(
        QPoint(2, 2),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, enter)
    assert enter.isAccepted()

    drop = QDropEvent(
        QPointF(2, 2),
        Qt.DropAction.CopyAction,
        mime,
        Qt.MouseButton.LeftButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(widget, drop)
    assert drop.isAccepted()
    assert widget.texts() == ("33.5", "44.5")
    assert editor.current_record().from_x == 33.5


def test_buttons_pinned_bottom_outside_scroll_and_score_follows_coordinates(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(380, 400)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    QApplication.processEvents()

    assert not editor.scroll_area.isAncestorOf(editor.action_buttons_widget)
    assert editor.action_buttons_widget.parent() is editor
    assert editor.layout().indexOf(editor.action_buttons_widget) == (editor.layout().count() - 1)
    container_layout = editor.form_container_layout
    assert container_layout.itemAt(0).layout() is editor.core_form_layout
    assert container_layout.itemAt(1).layout() is editor.form_layout
    assert editor.scroll_area.isAncestorOf(editor.save_button.parentWidget()) is False
    action_top = editor.action_buttons_widget.mapTo(
        editor, editor.action_buttons_widget.rect().topLeft()
    ).y()
    scroll_bottom = editor.scroll_area.mapTo(editor, editor.scroll_area.rect().bottomLeft()).y()
    assert action_top >= scroll_bottom

    assert editor.core_form_layout.rowCount() == 9
    assert editor.form_layout.rowCount() == 0
    from_widget = editor.coordinate_widget("from_coordinates")
    assert from_widget is not None
    from_bottom = from_widget.mapTo(editor.form_container, from_widget.rect().bottomLeft()).y()
    score_widget = editor.field_widget("score")
    assert score_widget is not None
    score_top = score_widget.mapTo(editor.form_container, score_widget.rect().topLeft()).y()
    assert score_top >= from_bottom
    to_widget = editor.coordinate_widget("to_coordinates")
    assert to_widget is not None
    to_top = to_widget.mapTo(editor.form_container, to_widget.rect().topLeft()).y()
    to_bottom = to_widget.mapTo(editor.form_container, to_widget.rect().bottomLeft()).y()
    score_bottom = score_widget.mapTo(editor.form_container, score_widget.rect().bottomLeft()).y()
    assert to_top >= score_bottom
    button_top = editor.save_button.mapTo(editor, editor.save_button.rect().topLeft()).y()
    assert button_top >= to_bottom

    cross_index = editor.event_type_combo.findData("cross")
    assert cross_index >= 0
    editor.event_type_combo.setCurrentIndex(cross_index)
    QApplication.processEvents()
    QApplication.processEvents()
    assert editor.core_form_layout.rowCount() == 9
    assert editor.form_layout.rowCount() == 0
    score_widget = editor.field_widget("score")
    assert score_widget is not None
    score_top = score_widget.mapTo(editor.form_container, score_widget.rect().topLeft()).y()
    score_bottom = score_widget.mapTo(editor.form_container, score_widget.rect().bottomLeft()).y()
    to_widget = editor.coordinate_widget("to_coordinates")
    assert to_widget is not None
    to_top = to_widget.mapTo(editor.form_container, to_widget.rect().topLeft()).y()
    to_bottom = to_widget.mapTo(editor.form_container, to_widget.rect().bottomLeft()).y()
    assert to_top >= score_bottom
    button_top = editor.save_button.mapTo(editor, editor.save_button.rect().topLeft()).y()
    assert button_top >= to_bottom

    index = editor.event_type_combo.findData("shot")
    assert index >= 0
    editor.event_type_combo.setCurrentIndex(index)
    QApplication.processEvents()
    QApplication.processEvents()
    assert editor.core_form_layout.rowCount() == 6
    assert editor.form_layout.rowCount() == 9
    from_widget = editor.coordinate_widget("from_coordinates")
    assert from_widget is not None
    from_bottom = from_widget.mapTo(editor.form_container, from_widget.rect().bottomLeft()).y()
    score_widget = editor.field_widget("score")
    assert score_widget is not None
    score_top = score_widget.mapTo(editor.form_container, score_widget.rect().topLeft()).y()
    assert score_top >= from_bottom
    action_geometry_before = editor.action_buttons_widget.geometry()
    editor.scroll_area.verticalScrollBar().setValue(
        editor.scroll_area.verticalScrollBar().maximum()
    )
    QApplication.processEvents()
    assert editor.scroll_area.verticalScrollBar().value() > 0
    assert editor.scroll_area.horizontalScrollBar().maximum() == 0
    assert editor.action_buttons_widget.geometry() == action_geometry_before
    assert editor.field_widget("under_pressure") is not None
    assert editor.coordinate_list_widget("defenders") is not None


def test_attribute_name_labels_remain_visible_without_horizontal_scroll(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(380, 560)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    QApplication.processEvents()
    schema = load_event_schema()

    for event_type in ("pass", "shot"):
        index = editor.event_type_combo.findData(event_type)
        assert index >= 0
        editor.event_type_combo.setCurrentIndex(index)
        QApplication.processEvents()
        QApplication.processEvents()
        for name in editor.field_names_visible():
            label = editor.field_label_widget(name)
            assert label is not None, f"missing name label for {event_type}.{name}"
            expected = schema.field(name).label
            assert label.text() == expected
            assert label.isVisible() is True
            assert label.width() > 0, f"hidden/zero-width label for {event_type}.{name}"
        assert editor.scroll_area.horizontalScrollBar().maximum() == 0


def test_attribute_labels_share_row_with_inputs_and_input_left_edges_align(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 620)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    QApplication.processEvents()
    for event_type in ("pass", "shot"):
        index = editor.event_type_combo.findData(event_type)
        assert index >= 0
        editor.event_type_combo.setCurrentIndex(index)
        QApplication.processEvents()
        QApplication.processEvents()
        input_lefts: list[int] = []
        for name in editor.field_names_visible():
            label = editor.field_label_widget(name)
            container = editor._field_containers[name]
            label_top = label.mapTo(editor.form_container, QPoint(0, 0)).y()
            label_bottom = label_top + label.height()
            container_top = container.mapTo(editor.form_container, QPoint(0, 0)).y()
            container_bottom = container_top + container.height()
            assert label_top < container_bottom, f"{event_type}.{name} label below input"
            assert container_top < label_bottom, f"{event_type}.{name} label above input"
            pair = editor.coordinate_widget(name)
            coordinate_list = editor.coordinate_list_widget(name)
            if pair is not None:
                control = pair.x_edit
            elif coordinate_list is not None:
                row_edits = coordinate_list.findChildren(QLineEdit)
                control = row_edits[0] if row_edits else coordinate_list.add_button
            else:
                control = editor.field_widget(name)
                assert control is not None
            input_lefts.append(control.mapTo(editor.form_container, QPoint(0, 0)).x())
        assert len(set(input_lefts)) == 1
        assert editor.scroll_area.horizontalScrollBar().maximum() == 0


def test_value_combo_fields_share_width_and_right_edge_with_long_team_names(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 620)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    editor.set_team_labels(
        {"1": "Manchester United Football Club", "2": "Real Madrid Club de Futbol"}
    )
    editor.start_new_event(context=frame_context(), event_type="pass")
    QApplication.processEvents()
    widths: list[int] = []
    lefts: list[int] = []
    rights: list[int] = []
    policy = QComboBox.SizeAdjustPolicy.AdjustToMinimumContentsLengthWithIcon
    for name in ("half", "team", "score"):
        widget = editor.field_widget(name)
        assert isinstance(widget, QComboBox)
        assert widget.sizeAdjustPolicy() == policy
        left = widget.mapTo(editor.form_container, QPoint(0, 0)).x()
        widths.append(widget.width())
        lefts.append(left)
        rights.append(left + widget.width())
    assert len(set(widths)) == 1
    assert len(set(lefts)) == 1
    assert len(set(rights)) == 1
    assert editor.scroll_area.horizontalScrollBar().maximum() == 0


def test_enum_combos_show_longest_choice_completely_with_shared_width(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 620)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    for event_type in ("pass", "shot"):
        index = editor.event_type_combo.findData(event_type)
        assert index >= 0
        editor.event_type_combo.setCurrentIndex(index)
        QApplication.processEvents()
        QApplication.processEvents()
        widths: set[int] = set()
        for name in editor.field_names_visible():
            widget = editor.field_widget(name)
            if not isinstance(widget, QComboBox):
                continue
            widths.add(widget.width())
            metrics = widget.fontMetrics()
            widest = max(
                (metrics.horizontalAdvance(widget.itemText(row)) for row in range(widget.count())),
                default=0,
            )
            assert widget.width() >= widest + 24, (event_type, name, widget.width(), widest)
        assert len(widths) == 1
        assert editor.scroll_area.horizontalScrollBar().maximum() == 0
    shot_index = editor.event_type_combo.findData("shot")
    editor.event_type_combo.setCurrentIndex(shot_index)
    QApplication.processEvents()
    play_pattern = editor.field_widget("play_pattern")
    assert isinstance(play_pattern, QComboBox)
    metrics = play_pattern.fontMetrics()
    widest = max(
        metrics.horizontalAdvance(play_pattern.itemText(row)) for row in range(play_pattern.count())
    )
    assert play_pattern.width() >= widest + 24


def test_invalid_enum_combo_keeps_native_arrow_like_score(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 620)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    editor.start_new_event(context=frame_context(), event_type="pass")
    QApplication.processEvents()
    editor.save_button.click()
    QApplication.processEvents()
    team = editor.field_widget("team")
    score = editor.field_widget("score")
    assert isinstance(team, QComboBox)
    assert isinstance(score, QComboBox)
    assert editor.field_error_text("team") != ""
    assert team.is_invalid() is True
    assert score.is_invalid() is False
    assert team.styleSheet() == ""
    assert score.styleSheet() == ""
    assert team.height() == score.height()
    assert team.style().metaObject().className() == score.style().metaObject().className()
    team_image = team.grab().toImage()
    score_image = score.grab().toImage()
    assert team_image.size() == score_image.size()
    for y in range(3, team_image.height() - 3):
        for x in range(max(0, team_image.width() - 28), max(0, team_image.width() - 3)):
            assert team_image.pixel(x, y) == score_image.pixel(x, y), (x, y)


def test_prepare_next_event_after_save_clears_time_frame_and_prefills_from_to_player(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=2, match_time_ms=46_500, elapsed_ms=1_500, frame_index=45, pts=45)
    editor.start_new_event(context=context)
    fill_minimal_pass(editor)
    set_text(editor, "to", "11")
    set_coords(editor, "to_coordinates", "40", "22")
    previous = editor.current_record().with_metadata(id=1, record_version=1)

    editor.prepare_next_event_after_save(previous, context=context)
    assert editor.mode == "new"
    assert editor.current_event_type() == "pass"
    record = editor.current_record()
    assert record.id is None
    assert record.team == 2
    assert editor.field_widget("team").currentData() == 2
    assert record.score == 1
    assert record.from_player == 11
    assert editor.field_widget("from").text() == "11"
    assert record.to_player is None
    assert editor.field_widget("to").text() == ""
    assert record.from_x is None and record.from_y is None
    assert record.to_x is None and record.to_y is None
    assert editor.coordinate_widget("from_coordinates").texts() == ("", "")
    assert editor.coordinate_widget("to_coordinates").texts() == ("", "")
    assert record.half == 2 and record.match_time_ms is None
    assert record.frame_index is None
    assert record.video_elapsed_ms is None
    assert record.video_pts is None
    assert editor.field_widget("time").text() == ""
    assert editor.field_widget("frame").text() == ""
    assert not hasattr(editor, "delete_button")
    assert editor._can_delete_current() is False

    previous_without_to = previous.with_metadata(to_player=None)
    editor.prepare_next_event_after_save(previous_without_to, context=context)
    assert editor.current_record().team == 2
    assert editor.current_record().from_player is None
    assert editor.field_widget("from").text() == ""

    shot_index = editor.event_type_combo.findData("shot")
    editor.event_type_combo.setCurrentIndex(shot_index)
    set_combo(editor, "score", 1)
    shot_context = editor.current_record().with_metadata(id=2, record_version=1)
    editor.prepare_next_event_after_save(shot_context, context=context)
    assert editor.mode == "new"
    assert editor.current_event_type() == "pass"
    assert editor.template.event_type == "pass"
    assert editor.current_record().team == 2
    assert editor.current_record().score == 1
    assert editor.current_record().half == 2
    assert editor.current_record().match_time_ms is None
    assert editor.current_record().frame_index is None


def test_prepare_next_event_after_save_swaps_team_after_score_zero_pass_and_dribble(
    qtbot,
) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=1, match_time_ms=30_000, elapsed_ms=30_000, frame_index=900)
    editor.start_new_event(context=context)
    fill_minimal_pass(editor)
    set_combo(editor, "score", 0)
    previous_pass = editor.current_record().with_metadata(id=3, record_version=1)
    assert previous_pass.team == 2 and previous_pass.score == 0

    editor.prepare_next_event_after_save(previous_pass, context=context)
    assert editor.current_event_type() == "pass"
    assert editor.current_record().team == 1
    assert editor.field_widget("team").currentData() == 1
    assert editor.current_record().score == 1

    dribble_index = editor.event_type_combo.findData("dribble")
    assert dribble_index >= 0
    editor.event_type_combo.setCurrentIndex(dribble_index)
    set_combo(editor, "team", 1)
    set_combo(editor, "score", 0)
    previous_dribble = editor.current_record().with_metadata(id=4, record_version=1)
    assert previous_dribble.event_type == "dribble"
    assert previous_dribble.team == 1 and previous_dribble.score == 0

    editor.prepare_next_event_after_save(previous_dribble, context=context)
    assert editor.current_event_type() == "pass"
    assert editor.template.event_type == "pass"
    assert editor.current_record().team == 2
    assert editor.field_widget("team").currentData() == 2
    assert editor.current_record().score == 1


def test_prepare_next_event_after_score_one_dribble_keeps_from_player(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context(half=1, match_time_ms=30_000, elapsed_ms=30_000, frame_index=900)
    editor.start_new_event(context=context, event_type="dribble")
    fill_minimal_pass(editor)
    set_coords(editor, "to_coordinates", "40", "22")
    previous = editor.current_record().with_metadata(id=5, record_version=1)
    assert previous.event_type == "dribble"
    assert previous.score == 1
    assert previous.team == 2
    assert previous.from_player == 7 and previous.to_player is None

    editor.prepare_next_event_after_save(previous, context=context)
    assert editor.current_event_type() == "pass"
    assert editor.current_record().team == 2
    assert editor.current_record().from_player == 7
    assert editor.field_widget("from").text() == "7"


def test_full_precision_dropped_coordinates_fit_visible_input_fields(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(350, 600)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None

    payload = detection_payload(pitch=(52.069038, 43.073895))
    assert widget.handle_mime(mime_for(payload)) is True
    for edit, text in ((widget.x_edit, "52.069038"), (widget.y_edit, "43.073895")):
        assert edit.text() == text
        assert edit.cursorPosition() == 0
        assert edit.width() >= edit.minimumWidth()
        assert edit.width() >= edit.fontMetrics().horizontalAdvance(text) + 16

    index = editor.event_type_combo.findData("shot")
    assert index >= 0
    editor.event_type_combo.setCurrentIndex(index)
    defenders = editor.coordinate_list_widget("defenders")
    assert defenders is not None
    assert defenders.handle_mime(mime_for(payload)) is True
    assert defenders.pairs_text() == [("52.069038", "43.073895")]
    list_edits = defenders.findChildren(QLineEdit)
    assert len(list_edits) == 2
    for edit, text in zip(list_edits, ("52.069038", "43.073895"), strict=True):
        assert edit.text() == text
        assert edit.cursorPosition() == 0
        assert edit.width() >= edit.minimumWidth()
        assert edit.width() >= edit.fontMetrics().horizontalAdvance(text) + 16


def test_drag_highlight_keeps_target_geometry_and_state_stable(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 600)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    mime = mime_for(detection_payload())

    def enter(target) -> QDragEnterEvent:
        event = QDragEnterEvent(
            QPoint(2, 2),
            Qt.DropAction.CopyAction,
            mime,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(target, event)
        return event

    geometry = widget.geometry()
    x_geometry = widget.x_edit.geometry()
    contents = widget.contentsRect()
    default_style = widget.styleSheet()
    assert "transparent" in default_style
    assert enter(widget).isAccepted()
    assert "38bdf8" in widget.styleSheet()
    assert widget.geometry() == geometry
    assert widget.x_edit.geometry() == x_geometry
    assert widget.contentsRect() == contents

    assert enter(widget).isAccepted()
    assert "38bdf8" in widget.styleSheet()
    assert widget.geometry() == geometry

    QApplication.sendEvent(widget, QDragLeaveEvent())
    assert widget.styleSheet() == default_style
    assert widget.geometry() == geometry

    widget.set_invalid(True)
    invalid_style = widget.styleSheet()
    assert "ef4444" in invalid_style
    assert enter(widget).isAccepted()
    assert "38bdf8" in widget.styleSheet()
    QApplication.sendEvent(widget, QDragLeaveEvent())
    assert widget.styleSheet() == invalid_style
    assert widget.geometry() == geometry

    index = editor.event_type_combo.findData("shot")
    assert index >= 0
    editor.event_type_combo.setCurrentIndex(index)
    defenders = editor.coordinate_list_widget("defenders")
    assert defenders is not None
    defenders.add_row("1", "2")
    list_geometry = defenders.geometry()
    row_edit_geometry = defenders.findChildren(QLineEdit)[0].geometry()
    assert enter(defenders).isAccepted()
    assert "38bdf8" in defenders.styleSheet()
    assert defenders.geometry() == list_geometry
    assert defenders.findChildren(QLineEdit)[0].geometry() == row_edit_geometry
    QApplication.sendEvent(defenders, QDragLeaveEvent())
    assert defenders.geometry() == list_geometry
    assert "transparent" in defenders.styleSheet()


def test_editor_layout_stays_fixed_after_coordinate_drags_and_widths_are_pinned(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.resize(430, 620)
    editor.show()
    qtbot.waitUntil(lambda: editor.width() > 0)
    editor.start_new_event(context=frame_context())
    QApplication.processEvents()

    def snapshot() -> dict[str, object]:
        geometry: dict[str, object] = {}
        for name in editor.field_names_visible():
            container = editor._field_containers[name]
            badge = editor._badge_labels[name]
            label = editor.field_label_widget(name)
            widget = (
                editor.coordinate_widget(name)
                or editor.coordinate_list_widget(name)
                or editor.field_widget(name)
            )
            error_label = editor._error_labels[name]
            geometry[name] = (
                container.geometry(),
                label.geometry(),
                badge.geometry(),
                badge.sizeHint(),
                badge.width(),
                widget.geometry(),
                widget.sizeHint(),
                error_label.isVisible(),
            )
        geometry["buttons"] = editor.action_buttons_widget.geometry()
        geometry["horizontal_scroll"] = editor.scroll_area.horizontalScrollBar().maximum()
        geometry["vertical_max"] = editor.scroll_area.verticalScrollBar().maximum()
        return geometry

    for name in editor.field_names_visible():
        widget = (
            editor.coordinate_widget(name)
            or editor.coordinate_list_widget(name)
            or editor.field_widget(name)
        )
        if isinstance(widget, CoordinatePairWidget):
            for edit in (widget.x_edit, widget.y_edit):
                assert edit.minimumWidth() == edit.maximumWidth()
        elif isinstance(widget, (QComboBox, QLineEdit)):
            assert widget.minimumWidth() == widget.maximumWidth()

    before = snapshot()
    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    assert widget.handle_mime(mime_for(detection_payload(pitch=(52.069038, 43.073895)))) is True
    QApplication.processEvents()
    assert editor.badge_text("from_coordinates") == "auto · detection (manual override)"
    after_drag = snapshot()
    assert after_drag == before
    assert all(not editor._error_labels[name].isVisible() for name in editor.field_names_visible())

    filled, _message = editor.fill_coordinates_from_detection((40.5, 22.1), "Player 11")
    assert filled is True
    QApplication.processEvents()
    assert editor.coordinate_widget("to_coordinates").texts() == ("40.5", "22.1")
    assert snapshot() == before
    assert all(not editor._error_labels[name].isVisible() for name in editor.field_names_visible())


def test_edit_mode_uses_snapshot_and_click_never_overwrites(qtbot) -> None:
    schema = load_event_schema()
    manager = TemplateManager(schema, CONFIG_DIR / "event_templates.json")
    editor = EventEditorWidget(schema, manager)
    qtbot.addWidget(editor)
    record = EventRecord(
        id=5,
        project_id=1,
        half=1,
        match_time_ms=15_000,
        event_type="pass",
        team=2,
        from_player=7,
        from_x=12.5,
        from_y=30.0,
        record_version=3,
        template_version=1,
        template_snapshot=manager.snapshot_for("pass"),
    )
    editor.load_event(record, manager.template_from_snapshot(record.template_snapshot))
    assert editor.mode == "edit"
    assert not hasattr(editor, "delete_button")
    assert editor._can_delete_current() is True
    assert editor.current_record().id == 5

    filled, message = editor.fill_coordinates_from_detection((52.5, 31.0), "Player 7")
    assert filled is False and message == ""
    assert editor.coordinate_widget("from_coordinates").texts() == ("12.5", "30")

    widget = editor.coordinate_widget("from_coordinates")
    assert widget is not None
    assert widget.handle_mime(mime_for(detection_payload(pitch=(52.5, 31.0)))) is True
    assert widget.texts() == ("52.5", "31")
    assert editor.current_record().from_x == 52.5

    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].id == 5 and saved[0].record_version == 3

    deleted: list[tuple[int, int]] = []
    editor.deleteRequested.connect(lambda event_id, version: deleted.append((event_id, version)))
    editor.request_delete()
    assert deleted == [(5, 3)]


def test_clear_resets_draft_and_emits_signal(qtbot) -> None:
    editor = make_editor(qtbot)
    context = frame_context()
    editor.start_new_event(context=context, event_type="shot")
    set_combo(editor, "team", 1)
    set_text(editor, "from", "9")
    set_coords(editor, "from_coordinates", "100", "34")
    assert editor.current_record().score == 0
    cleared: list[bool] = []
    statuses: list[str] = []
    editor.draftCleared.connect(lambda: cleared.append(True))
    editor.statusMessage.connect(statuses.append)
    editor.clear_button.click()
    assert cleared == [True]
    assert editor.mode == "new"
    assert editor.current_record().event_type == "pass"
    assert editor.current_record().score == 1
    assert editor.current_record().team == 1
    assert editor.current_record().from_player is None
    assert editor.current_record().half == 1
    assert "Draft cleared" in statuses[-1]


def test_team_combo_displays_label_but_stores_numeric_team(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.set_team_labels({"1": "阿坝", "2": "凉山"})
    editor.start_new_event(context=frame_context())
    combo = editor.field_widget("team")
    assert isinstance(combo, QComboBox)
    assert combo.itemText(combo.findData(1)) == "1 — 阿坝"
    assert combo.itemText(combo.findData(2)) == "2 — 凉山"
    set_combo(editor, "team", 2)
    assert combo.currentText() == "2 — 凉山"
    assert editor.current_record().team == 2
    assert isinstance(editor.current_record().team, int)
    editor.set_team_labels({"2": "凉山"})
    assert combo.currentText() == "2 — 凉山"
    assert editor.current_record().team == 2
    set_text(editor, "from", "7")
    set_coords(editor, "from_coordinates", "12.5", "30")
    set_combo(editor, "score", 0)
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].team == 2
    assert isinstance(saved[0].team, int)
    assert saved[0].frame_index == 450


def test_video_context_navigation_preserves_draft_and_syncs_frame(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context(half=1, match_time_ms=15_000, frame_index=450))
    assert editor.field_widget("frame").text() == "450"
    set_combo(editor, "half", 2)
    set_text(editor, "time", "50:00")
    set_text(editor, "frame", "999")
    assert editor.badge_text("half") == "auto · video (manual override)"
    assert "manual override" in editor.badge_text("time")
    assert "manual override" in editor.badge_text("frame")

    later = frame_context(
        half=2, match_time_ms=81_000, elapsed_ms=36_000, frame_index=1080, pts=1080
    )
    editor.set_video_context(later)
    assert editor.current_record().half == 2
    assert editor.current_record().match_time_ms == 3_000_000
    assert editor.field_widget("time").text() == "50:00"
    assert editor.field_widget("frame").text() == "999"

    assert editor.sync_to_video_context() is True
    assert editor.current_record().match_time_ms == 81_000
    assert editor.current_record().frame_index == 1080
    assert editor.field_widget("time").text() == "01:21"
    assert editor.field_widget("frame").text() == "1080"
    assert editor.badge_text("time") == "auto · video"
    assert editor.badge_text("half") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"

    set_text(editor, "time", "60:00")
    set_text(editor, "frame", "77")
    assert editor.badge_text("time") == "auto · video (manual override)"
    assert "manual override" in editor.badge_text("frame")
    assert editor.sync_to_video_context() is True
    assert editor.current_record().half == 2
    assert editor.current_record().match_time_ms == 81_000
    assert editor.current_record().frame_index == 1080
    assert editor.field_widget("time").text() == "01:21"
    assert editor.field_widget("frame").text() == "1080"
    assert editor.badge_text("time") == "auto · video"
    assert editor.badge_text("frame") == "auto · video"
    editor.set_video_context(None)
    assert editor.sync_to_video_context() is False


def test_sync_to_video_context_highlights_time_and_frame_when_requested(qtbot) -> None:
    editor = make_editor(qtbot)
    first = frame_context(half=1, match_time_ms=15_000, frame_index=450)
    editor.start_new_event(context=first)
    later = frame_context(
        half=2, match_time_ms=81_000, elapsed_ms=36_000, frame_index=1080, pts=1080
    )
    editor.set_video_context(later)
    set_combo(editor, "half", 1)
    set_text(editor, "time", "10:00")
    set_text(editor, "frame", "999")
    time_widget = editor.field_widget("time")
    frame_widget = editor.field_widget("frame")
    half_widget = editor.field_widget("half")
    assert editor.sync_to_video_context() is True
    assert time_widget.styleSheet() == ""
    assert frame_widget.styleSheet() == ""
    assert half_widget.styleSheet() == ""
    baseline_base = time_widget.palette().color(QPalette.ColorRole.Base)
    baseline_text = time_widget.palette().color(QPalette.ColorRole.Text)
    baseline_frame_base = frame_widget.palette().color(QPalette.ColorRole.Base)
    baseline_frame_text = frame_widget.palette().color(QPalette.ColorRole.Text)
    baseline_half_base = half_widget.palette().color(QPalette.ColorRole.Base)

    set_combo(editor, "half", 1)
    set_text(editor, "time", "10:00")
    set_text(editor, "frame", "999")
    assert editor.sync_to_video_context(highlight=True) is True
    assert time_widget.styleSheet() == ""
    assert frame_widget.styleSheet() == ""
    assert time_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")
    assert time_widget.palette().color(QPalette.ColorRole.Text) == QColor("#111827")
    assert frame_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")
    assert frame_widget.palette().color(QPalette.ColorRole.Text) == QColor("#111827")
    assert half_widget.styleSheet() == ""
    assert half_widget.palette().color(QPalette.ColorRole.Base) == baseline_half_base
    assert editor._highlight_timer.isActive() is True

    set_text(editor, "time", "11:00")
    assert time_widget.styleSheet() == ""
    assert time_widget.palette().color(QPalette.ColorRole.Base) == baseline_base
    assert time_widget.palette().color(QPalette.ColorRole.Text) == baseline_text
    assert frame_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")

    editor._highlight_timer.timeout.emit()
    assert editor._highlight_timer.isActive() is False
    assert editor._highlight_fade_timer.isActive() is True
    assert frame_widget.palette().color(QPalette.ColorRole.Base) == QColor("#fffdd0")
    editor._highlight_fade_timer.stop()
    editor._highlight_fade_elapsed_ms = (
        ALIGN_HIGHLIGHT_FADE_MS // 2 - ALIGN_HIGHLIGHT_FADE_INTERVAL_MS
    )
    editor._advance_alignment_highlight_fade()
    mid_base = frame_widget.palette().color(QPalette.ColorRole.Base)
    mid_text = frame_widget.palette().color(QPalette.ColorRole.Text)
    assert mid_base != QColor("#fffdd0") and mid_base != baseline_frame_base
    assert mid_text != QColor("#111827") and mid_text != baseline_frame_text
    editor._highlight_fade_elapsed_ms = ALIGN_HIGHLIGHT_FADE_MS - ALIGN_HIGHLIGHT_FADE_INTERVAL_MS
    editor._advance_alignment_highlight_fade()
    assert editor._highlight_fade_timer.isActive() is False
    assert editor._highlighted_fields == set()
    assert frame_widget.styleSheet() == ""
    assert frame_widget.palette().color(QPalette.ColorRole.Base) == baseline_frame_base
    assert frame_widget.palette().color(QPalette.ColorRole.Text) == baseline_frame_text


def test_custom_schema_fields_render_and_store_in_extra(qtbot, tmp_path: Path) -> None:
    raw_schema = {
        "schema_version": 1,
        "event_types": {"choices": ["pass"], "aliases": {}},
        "fields": [
            {
                "name": "event",
                "label": "Event",
                "type": "enum",
                "required": True,
                "nullable": False,
                "source": "derived",
                "choices": ["pass"],
                "csv": {"legacy": {"columns": ["event"], "header": "event"}},
                "table": {"visible": True, "order": 0},
            },
            {
                "name": "note",
                "label": "Note",
                "type": "text",
                "csv": {"legacy": {"columns": ["note"], "header": "note"}},
                "template_config": {"required": True, "visible": True, "order": True},
            },
            {
                "name": "is_goal",
                "label": "Is goal",
                "type": "boolean",
                "csv": {"legacy": {"columns": ["is_goal"], "header": "is_goal"}},
                "template_config": {"visible": True, "order": True},
            },
            {
                "name": "meta",
                "label": "Meta",
                "type": "json",
                "csv": {"legacy": {"columns": ["meta"], "header": "meta"}},
                "template_config": {"visible": True, "order": True},
            },
        ],
        "csv_profiles": {
            "legacy": {
                "columns": ["event", "note", "is_goal", "meta"],
                "headers": {
                    "event": "event",
                    "note": "note",
                    "is_goal": "is_goal",
                    "meta": "meta",
                },
                "time_format": "legacy_dot",
                "encoding": "utf-8",
                "newline": "\r\n",
            }
        },
    }
    for field in raw_schema["fields"]:
        field.setdefault("required", False)
        field.setdefault("nullable", True)
        field.setdefault("source", "manual")
        field.setdefault("allowed_sources", [field["source"]])
    raw_schema["fields"][0]["required"] = True
    raw_schema["fields"][0]["nullable"] = False
    raw_schema["fields"][0]["source"] = "derived"
    raw_schema["fields"][0]["allowed_sources"] = ["derived"]
    schema = parse_event_schema(raw_schema)
    template_set = parse_templates(
        {
            "templates_format_version": 1,
            "templates": [
                {
                    "event_type": "pass",
                    "label": "Pass",
                    "version": 1,
                    "fields": [
                        {
                            "name": "event",
                            "required": True,
                            "visible": False,
                            "order": 0,
                            "source": "derived",
                        },
                        {
                            "name": "note",
                            "required": False,
                            "visible": True,
                            "order": 1,
                            "source": "manual",
                        },
                        {
                            "name": "is_goal",
                            "required": False,
                            "visible": True,
                            "order": 2,
                            "source": "manual",
                        },
                        {
                            "name": "meta",
                            "required": False,
                            "visible": True,
                            "order": 3,
                            "source": "manual",
                        },
                    ],
                }
            ],
        },
        schema,
    )
    template_path = tmp_path / "templates.json"
    template_path.write_text(
        json.dumps(
            {
                "templates_format_version": 1,
                "templates": [template_set.get("pass").to_dict()],
            }
        ),
        encoding="utf-8",
    )
    manager = TemplateManager(schema, template_path)
    editor = EventEditorWidget(schema, manager)
    qtbot.addWidget(editor)
    assert editor.field_names_visible() == ["note", "is_goal", "meta"]
    set_text(editor, "note", "hello")
    set_combo(editor, "is_goal", True)
    set_text(editor, "meta", '{"a": 1}')
    assert editor.validate_draft() == []
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1
    record = saved[0]
    assert record.get_value("note") == "hello"
    assert record.get_value("is_goal") is True
    assert record.get_value("meta") == {"a": 1}
    assert record.extra == {"note": "hello", "is_goal": True, "meta": {"a": 1}}


def test_penalty_shot_zone_choices_render_and_save_in_extra(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("penalty"))
    QApplication.processEvents()
    assert editor.current_record().score == 1
    assert "penalty_shot_zone" in editor.field_names_visible()
    assert editor.field_names_visible().index("score") < editor.field_names_visible().index(
        "penalty_shot_zone"
    )
    zone = editor.field_widget("penalty_shot_zone")
    assert isinstance(zone, QComboBox)
    choices = [zone.itemData(index) for index in range(zone.count())]
    assert choices == [
        None,
        "Top-left",
        "Top",
        "Top-right",
        "Mid-left",
        "Mid",
        "Mid-right",
        "Down-left",
        "Down",
        "Down-right",
    ]

    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    set_combo(editor, "team", 2)
    set_text(editor, "from", "10")
    assert editor.current_record().get_value("penalty_shot_zone") is None
    set_combo(editor, "penalty_shot_zone", "Down-right")
    assert editor.validate_draft() == []
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].event_type == "penalty"
    assert saved[0].get_value("penalty_shot_zone") == "Down-right"

    editor.start_new_event(context=frame_context(), event_type="penalty")
    assert editor.current_record().score == 1
    assert editor.current_record().get_value("penalty_shot_zone") is None


def test_team_lineup_validation_checks_visible_player_numbers(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.set_team_lineups({"1": {"7", "11"}, "2": {"1", "79"}})
    editor.start_new_event(context=frame_context())
    statuses: list[str] = []
    saved: list[EventRecord] = []
    editor.statusMessage.connect(statuses.append)
    editor.saveRequested.connect(saved.append)

    set_combo(editor, "team", 1)
    set_text(editor, "from", "99")
    set_text(editor, "to", "98")
    set_coords(editor, "from_coordinates", "12.5", "30")
    set_coords(editor, "to_coordinates", "40", "22")
    editor.save_button.click()
    assert saved == []
    assert (
        statuses[-1] == "Cannot save: From player number: 99 is not in the Team 1 config lineup; "
        "To player number: 98 is not in the Team 1 config lineup"
    )
    assert "config lineup" in editor.field_error_text("from")
    assert "config lineup" in editor.field_error_text("to")

    set_text(editor, "from", "7")
    assert editor.field_error_text("from") == ""
    assert "config lineup" in editor.field_error_text("to")
    editor.save_button.click()
    assert saved == []
    assert "To player number: 98 is not in the Team 1 config lineup" in statuses[-1]

    set_text(editor, "to", "11")
    assert editor.field_error_text("to") == ""
    editor.save_button.click()
    assert len(saved) == 1
    assert saved[0].from_player == 7 and saved[0].to_player == 11


def test_team_lineup_validation_uses_selected_team_and_visible_fields(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.set_team_lineups({"1": {"7", "11"}, "2": {"1", "79"}})
    editor.start_new_event(context=frame_context(), event_type="dribble")
    set_combo(editor, "team", 2)
    set_text(editor, "from", "7")
    set_coords(editor, "from_coordinates", "12.5", "30")
    set_combo(editor, "score", 0)
    issues = editor.validate_draft()
    assert any(issue.field == "from" and "Team 2" in issue.message for issue in issues)
    set_combo(editor, "team", 1)
    assert editor.validate_draft() == []

    editor.start_new_event(context=frame_context())
    set_combo(editor, "team", 1)
    set_text(editor, "from", "7")
    set_text(editor, "to", "99")
    set_coords(editor, "from_coordinates", "12.5", "30")
    set_combo(editor, "score", 0)
    assert any(issue.field == "to" for issue in editor.validate_draft())
    editor.event_type_combo.setCurrentIndex(editor.event_type_combo.findData("shot"))
    assert editor.current_record().to_player == 99
    assert "to" not in editor.field_names_visible()
    assert editor.validate_draft() == []


def test_team_lineup_validation_skips_without_config_and_refreshes(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.start_new_event(context=frame_context())
    set_combo(editor, "team", 1)
    set_text(editor, "from", "99")
    set_coords(editor, "from_coordinates", "12.5", "30")
    set_combo(editor, "score", 0)
    assert editor.validate_draft() == []

    editor.set_team_lineups({"1": {"7"}})
    assert "config lineup" in editor.field_error_text("from")
    assert any(issue.field == "from" for issue in editor.validate_draft())

    editor.set_team_lineups({"1": set()})
    assert editor.field_error_text("from") == ""
    assert editor.validate_draft() == []
    saved: list[EventRecord] = []
    editor.saveRequested.connect(saved.append)
    editor.save_button.click()
    assert len(saved) == 1


def _wheel_event(delta: int) -> QWheelEvent:
    return QWheelEvent(
        QPointF(10, 10),
        QPointF(10, 10),
        QPoint(0, 0),
        QPoint(0, delta),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )


def test_editor_selection_combos_ignore_wheel_and_keyboard(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.show()
    editor.start_new_event(context=frame_context(), event_type="substitution")
    event_type_combo = editor.event_type_combo
    assert event_type_combo.currentData() == "substitution"
    for delta in (120, 240, 1200, -120, -240):
        QApplication.sendEvent(event_type_combo, _wheel_event(delta))
    QApplication.processEvents()
    assert editor.current_event_type() == "substitution"

    event_type_combo.setFocus()
    QApplication.processEvents()
    for key in (
        Qt.Key.Key_Up,
        Qt.Key.Key_Down,
        Qt.Key.Key_Home,
        Qt.Key.Key_End,
        Qt.Key.Key_PageUp,
        Qt.Key.Key_PageDown,
        Qt.Key.Key_Return,
        Qt.Key.Key_Enter,
        Qt.Key.Key_Space,
        Qt.Key.Key_S,
        Qt.Key.Key_P,
        Qt.Key.Key_F4,
    ):
        QTest.keyClick(event_type_combo, key)
    QApplication.processEvents()
    assert editor.current_event_type() == "substitution"
    assert not event_type_combo.view().window().isVisible()

    editor.start_new_event(context=frame_context(), event_type="pass")
    set_combo(editor, "team", 2)
    scalar_names = {
        name
        for name in editor.field_names_visible()
        if isinstance(editor.field_widget(name), QComboBox)
    }
    assert {"half", "team", "score"}.issubset(scalar_names)
    for name in sorted(scalar_names):
        combo = editor.field_widget(name)
        assert isinstance(combo, QComboBox)
        start_index = combo.currentIndex()
        for delta in (120, 240, -120, -240):
            QApplication.sendEvent(combo, _wheel_event(delta))
        combo.setFocus()
        QApplication.processEvents()
        for key in (
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
            Qt.Key.Key_Home,
            Qt.Key.Key_End,
            Qt.Key.Key_PageUp,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
            Qt.Key.Key_1,
            Qt.Key.Key_2,
        ):
            QTest.keyClick(combo, key)
        QApplication.processEvents()
        assert combo.currentIndex() == start_index, name
        assert not combo.view().window().isVisible(), name

    event_type_combo.setFocus()
    QApplication.processEvents()
    assert event_type_combo.hasFocus()
    QTest.keyClick(event_type_combo, Qt.Key.Key_Tab)
    QApplication.processEvents()
    assert not event_type_combo.hasFocus()


def test_editor_combo_popup_blocks_keyboard_and_wheel_but_not_mouse(qtbot) -> None:
    editor = make_editor(qtbot)
    editor.show()
    editor.start_new_event(context=frame_context(), event_type="pass")
    combo = editor.event_type_combo
    combo.setCurrentIndex(combo.findData("substitution"))
    assert editor.current_event_type() == "substitution"
    combo.showPopup()
    QApplication.processEvents()
    view = combo.view()
    popup = view.window()
    try:
        assert popup.isVisible()
        hovered = view.visualRect(view.model().index(0, 0))
        QTest.mouseMove(view.viewport(), hovered.center())
        QApplication.processEvents()
        for key in (
            Qt.Key.Key_Return,
            Qt.Key.Key_Enter,
            Qt.Key.Key_Space,
            Qt.Key.Key_Up,
            Qt.Key.Key_Down,
            Qt.Key.Key_Home,
            Qt.Key.Key_End,
            Qt.Key.Key_PageUp,
            Qt.Key.Key_PageDown,
            Qt.Key.Key_P,
        ):
            target = QApplication.focusWidget() or view
            QTest.keyClick(target, key)
            QApplication.processEvents()
            assert popup.isVisible()
            assert combo.currentData() == "substitution"
            assert editor.current_event_type() == "substitution"
        QApplication.sendEvent(view.viewport(), _wheel_event(-120))
        QApplication.processEvents()
        assert popup.isVisible()
        assert combo.currentData() == "substitution"
        target = QApplication.focusWidget() or view
        QTest.keyClick(target, Qt.Key.Key_Escape)
        QApplication.processEvents()
        assert not popup.isVisible()
        assert combo.currentData() == "substitution"
        assert editor.current_event_type() == "substitution"

        combo.showPopup()
        QApplication.processEvents()
        view = combo.view()
        popup = view.window()
        assert popup.isVisible()
        target_item = view.visualRect(view.model().index(2, 0))
        QTest.mouseClick(
            view.viewport(),
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
            target_item.center(),
        )
        QApplication.processEvents()
        assert combo.currentData() == "shot" or view.currentIndex().row() == 2
    finally:
        if combo.view().window().isVisible():
            combo.hidePopup()
        QApplication.processEvents()

    team_combo = editor.field_widget("team")
    assert isinstance(team_combo, QComboBox)
    set_combo(editor, "team", 2)
    team_combo.showPopup()
    QApplication.processEvents()
    try:
        assert team_combo.view().window().isVisible()
        for key in (Qt.Key.Key_Down, Qt.Key.Key_Up, Qt.Key.Key_Return, Qt.Key.Key_Space):
            target = QApplication.focusWidget() or team_combo.view()
            QTest.keyClick(target, key)
            QApplication.processEvents()
            assert team_combo.currentData() == 2
    finally:
        if team_combo.view().window().isVisible():
            team_combo.hidePopup()
        QApplication.processEvents()


def test_cycle_event_type_and_field_values_wrap_and_skip_empty(qtbot) -> None:
    editor = make_editor(qtbot)
    type_combo = editor.event_type_combo
    types = [type_combo.itemData(index) for index in range(type_combo.count())]
    start_index = type_combo.currentIndex()
    for step in range(1, len(types) + 1):
        assert editor.cycle_event_type() is True
        expected_index = (start_index + step) % len(types)
        assert type_combo.currentIndex() == expected_index
        assert editor.current_event_type() == types[expected_index]
        assert editor.current_record().event_type == types[expected_index]
    assert type_combo.currentIndex() == start_index

    team_combo = editor.field_widget("team")
    assert isinstance(team_combo, QComboBox)
    assert team_combo.currentData() is None
    assert editor.cycle_field_value("team") is True
    assert team_combo.currentData() == 1
    assert editor.current_record().team == 1
    assert editor.cycle_field_value("team") is True
    assert team_combo.currentData() == 2
    assert editor.current_record().team == 2
    assert editor.cycle_field_value("team") is True
    assert team_combo.currentData() == 1
    assert editor.current_record().team == 1

    score_combo = editor.field_widget("score")
    assert isinstance(score_combo, QComboBox)
    assert score_combo.currentData() == 1
    assert editor.cycle_field_value("score") is True
    assert score_combo.currentData() == 0
    assert editor.current_record().score == 0
    assert editor.cycle_field_value("score") is True
    assert score_combo.currentData() == 1
    assert editor.current_record().score == 1
    assert editor.cycle_field_value("missing") is False

    type_combo.setCurrentIndex(type_combo.findData("corner"))
    assert editor.field_widget("score") is None
    assert editor.cycle_field_value("score") is False
    assert editor.cycle_field_value("team") is True

    editor.set_busy(True)
    assert editor.cycle_event_type() is False
    assert editor.cycle_field_value("team") is False
    editor.set_busy(False)
    editor.set_project_enabled(False)
    assert editor.cycle_event_type() is False
    assert editor.cycle_field_value("team") is False
