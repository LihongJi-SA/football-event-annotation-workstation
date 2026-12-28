from __future__ import annotations

from pathlib import Path

from PySide6.QtCore import QEvent, QPoint, Qt
from PySide6.QtGui import QKeyEvent
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication

from app.main_window import APP_TITLE, TRANSPORT_LEFT_MARGIN, MainWindow
from app.ui.timeline_widget import ms_to_x
from app.video.time_mapping import parse_clock


def test_main_window_opens_and_navigates_video(qtbot, synthetic_video: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    frames = []
    window.controller.frameDisplayed.connect(frames.append)
    try:
        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: len(frames) >= 1, timeout=5000)

        assert window.windowTitle().startswith(APP_TITLE)
        assert window.windowTitle().endswith("synthetic.mp4")
        assert window.video_canvas.has_frame
        assert window.frame_label.text() == "Frame 0"
        assert not hasattr(window, "local_time_label")
        assert window.match_time_label.text() == "00:00"
        assert window.half_label.text() == "Half 1"
        assert window.timeline_widget.duration_ms > 0

        window._step_frames(1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)

        window._step_frames(-1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        window._jump_seconds(1.0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        assert window.match_time_label.text() == "00:01"

        window._jump_seconds(-1.0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        window._jump_seconds(1.0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)

        window.set_half(2)
        assert window.half_combo.currentText() == "2"
        assert window.anchor_edit.text() == "45:00"
        assert window.half_label.text() == "Half 2"
        assert window.match_time_label.text() == "45:01"

        window.set_anchor_ms(parse_clock("46:00"))
        assert window.anchor_edit.text() == "46:00"
        assert window.match_time_label.text() == "46:01"

        window.half_combo.setCurrentIndex(0)
        assert window.anchor_edit.text() == "00:00"
        assert window.match_time_label.text() == "00:01"

        window.play_button.click()
        qtbot.waitUntil(
            lambda: (
                window.controller.playing
                and window.play_button.text() == "Pause"
                and window.frame_label.text() != "Frame 30"
            ),
            timeout=5000,
        )
        window.play_button.click()
        qtbot.waitUntil(
            lambda: not window.controller.playing and window.play_button.text() == "Play",
            timeout=5000,
        )
    finally:
        window.close()


def test_editor_jump_buttons_request_five_second_jumps(qtbot, monkeypatch) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    calls: list[float] = []
    monkeypatch.setattr(window, "_jump_seconds", calls.append)
    try:
        window.event_editor.jump_backward_button.click()
        window.event_editor.jump_forward_button.click()
        assert calls == [-5.0, 5.0]
    finally:
        window.close()


def test_transport_navigation_inputs_jump_to_frame_and_match_time(
    qtbot, synthetic_video: Path
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.frame_nav_edit.setText("12")
        window.frame_nav_go_button.click()
        assert "Open a video before navigating." in window.statusBar().currentMessage()

        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        window.frame_nav_edit.setFocus()
        window.frame_nav_edit.setText("12")
        window.frame_nav_edit.returnPressed.emit()
        QApplication.processEvents()
        assert window.focusWidget() is window.video_canvas
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 12", timeout=5000)

        window.match_time_nav_edit.setFocus()
        window.match_time_nav_edit.setText("00:01")
        window.match_time_nav_edit.returnPressed.emit()
        QApplication.processEvents()
        assert window.focusWidget() is window.video_canvas
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        assert window.match_time_nav_edit.text() == "00:01"

        window.frame_nav_edit.setText("abc")
        window.frame_nav_edit.returnPressed.emit()
        QApplication.processEvents()
        assert "Invalid frame number" in window.statusBar().currentMessage()
        assert window.frame_label.text() == "Frame 30"

        window.match_time_nav_edit.setText("bad")
        window.match_time_nav_go_button.click()
        QApplication.processEvents()
        assert "Invalid clock value" in window.statusBar().currentMessage()
        assert window.frame_label.text() == "Frame 30"
    finally:
        window.close()


def test_transport_timeline_width_stays_stable_across_text_changes(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.resize(1200, 800)
        QApplication.processEvents()
        baseline_width = window.timeline_widget.width()
        baseline_geometry = window.timeline_widget.geometry()
        assert baseline_width > 0
        for label_text, clock_text, half_text, button_text in (
            ("Frame 1", "00:00", "Half 1", "Play"),
            ("Frame 123456", "88:88", "Half 2", "Pause"),
            ("Frame 7", "00:00", "Half 1", "Play"),
        ):
            window.frame_label.setText(label_text)
            window.match_time_label.setText(clock_text)
            window.half_label.setText(half_text)
            window.play_button.setText(button_text)
            QApplication.processEvents()
            assert window.timeline_widget.width() == baseline_width
            assert window.timeline_widget.geometry() == baseline_geometry
        assert window.play_button.geometry().right() < (window.timeline_widget.geometry().left())
    finally:
        window.close()


def test_bottom_left_match_time_is_inset_from_window_edge(qtbot) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        QApplication.processEvents()
        parent = window.match_time_label.parentWidget()
        label_left = window.match_time_label.mapTo(window, QPoint(0, 0)).x()
        parent_left = parent.mapTo(window, QPoint(0, 0)).x()
        assert TRANSPORT_LEFT_MARGIN == 10
        assert label_left - parent_left == TRANSPORT_LEFT_MARGIN
    finally:
        window.close()


def test_main_window_rejects_bad_anchor(qtbot, synthetic_video: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.video_canvas.has_frame, timeout=5000)

        window.anchor_edit.setText("99:90")
        window.anchor_edit.editingFinished.emit()
        assert "Invalid clock value" in window.statusBar().currentMessage()
        assert window.anchor_edit.text() == "00:00"
    finally:
        window.close()


def test_main_window_accepts_negative_anchor_per_half(qtbot, synthetic_video: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.video_canvas.has_frame, timeout=5000)

        window.anchor_edit.setText("-00:11")
        window.anchor_edit.editingFinished.emit()
        assert window.anchor_edit.text() == "-00:11"
        assert window.match_time_label.text() == "-00:11"
        assert "-00:11" in window.statusBar().currentMessage()

        window.set_half(2)
        assert window.anchor_edit.text() == "45:00"
        window.set_half(1)
        assert window.anchor_edit.text() == "-00:11"
        assert window.match_time_label.text() == "-00:11"
    finally:
        window.close()


def test_main_window_reports_open_error(qtbot, tmp_path: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(tmp_path / "missing.mp4"))
        qtbot.waitUntil(lambda: "Error:" in window.statusBar().currentMessage(), timeout=3000)
        assert not window.video_canvas.has_frame
    finally:
        window.close()


def test_timeline_click_seeks_video(qtbot, synthetic_video: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video))
        qtbot.waitUntil(lambda: window.video_canvas.has_frame, timeout=5000)
        widget = window.timeline_widget
        x = int(round(ms_to_x(1000, widget.duration_ms, widget.width())))
        qtbot.mouseClick(
            widget,
            Qt.MouseButton.LeftButton,
            pos=QPoint(x, int(widget.height() * 0.4)),
        )
        qtbot.waitUntil(
            lambda: window.frame_label.text() in {"Frame 29", "Frame 30", "Frame 31"},
            timeout=5000,
        )
    finally:
        window.close()


def _focus_for_shortcut(window: MainWindow, widget) -> None:
    window.activateWindow()
    widget.setFocus(Qt.FocusReason.OtherFocusReason)
    QApplication.processEvents()


def _auto_repeat_key(key: Qt.Key) -> QKeyEvent:
    return QKeyEvent(
        QEvent.Type.KeyPress,
        key,
        Qt.KeyboardModifier.NoModifier,
        "",
        True,
    )


def test_playback_shortcuts_play_pause_jump_and_frame_step(qtbot, synthetic_video: Path) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        overlay = window.detection_overlay
        _focus_for_shortcut(window, overlay)

        QTest.keyClick(overlay, Qt.Key.Key_Space)
        qtbot.waitUntil(
            lambda: window.controller.playing and window.play_button.text() == "Pause",
            timeout=5000,
        )
        QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Space))
        QApplication.processEvents()
        assert window.controller.playing is True
        QTest.keyClick(overlay, Qt.Key.Key_Space)
        qtbot.waitUntil(
            lambda: not window.controller.playing and window.play_button.text() == "Play",
            timeout=5000,
        )

        window.controller.seek_to_frame(0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        _focus_for_shortcut(window, overlay)
        QTest.keyClick(overlay, Qt.Key.Key_Right)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        QTest.keyClick(overlay, Qt.Key.Key_Left)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        QTest.keyClick(overlay, Qt.Key.Key_Down)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)
        QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Down))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 2", timeout=5000)
        QTest.keyClick(overlay, Qt.Key.Key_Up)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)
    finally:
        window.close()


def test_held_jump_and_frame_shortcuts_accumulate_without_stalling(
    qtbot, synthetic_video: Path
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        overlay = window.detection_overlay
        _focus_for_shortcut(window, overlay)

        QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Right))
        for _ in range(10):
            QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Right))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 44", timeout=5000)

        for _ in range(12):
            QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Left))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)

        for _ in range(12):
            QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Down))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 12", timeout=5000)

        for _ in range(12):
            QApplication.sendEvent(overlay, _auto_repeat_key(Qt.Key.Key_Up))
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    finally:
        window.close()


def test_playback_shortcuts_ignore_focused_controls_and_follow_video_click(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    window = MainWindow()
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window.new_project_path(tmp_path / "shortcuts.sqlite", project_name="Shortcuts")
        qtbot.waitUntil(lambda: window.event_service is not None, timeout=5000)
        QApplication.processEvents()

        editor = window.event_editor
        field_edit = editor.field_widget("from")
        assert field_edit is not None
        _focus_for_shortcut(window, field_edit)
        QTest.keyClick(field_edit, Qt.Key.Key_Space)
        QApplication.processEvents()
        assert window.controller.playing is False
        assert window.frame_label.text() == "Frame 0"

        _focus_for_shortcut(window, window.event_table)
        QTest.keyClick(window.event_table, Qt.Key.Key_Down)
        QApplication.processEvents()
        assert window.frame_label.text() == "Frame 0"

        _focus_for_shortcut(window, window.speed_combo)
        QTest.keyClick(window.speed_combo, Qt.Key.Key_Right)
        QApplication.processEvents()
        assert window.frame_label.text() == "Frame 0"

        window.show_detections_action.setChecked(False)
        _focus_for_shortcut(window, field_edit)
        QTest.mouseClick(window.detection_overlay, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
        QApplication.processEvents()
        assert QApplication.focusWidget() is window.video_canvas
        QTest.keyClick(window.video_canvas, Qt.Key.Key_Down)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)

        QTest.mouseClick(window.video_canvas, Qt.MouseButton.LeftButton, pos=QPoint(10, 10))
        QApplication.processEvents()
        assert QApplication.focusWidget() is window.video_canvas
    finally:
        window.close()
