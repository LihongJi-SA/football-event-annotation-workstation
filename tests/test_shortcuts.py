from __future__ import annotations

import json
from pathlib import Path

from PySide6.QtCore import Qt
from PySide6.QtTest import QTest
from PySide6.QtWidgets import QApplication, QLineEdit

from app.core.shortcuts import (
    DEFAULT_BINDINGS,
    SHORTCUT_SPECS,
    canonical_sequence,
    default_bindings,
    display_sequence,
    load_shortcut_bindings,
    normalize_bindings,
    playback_shortcut_map,
    save_shortcut_bindings,
    validate_shortcut_bindings,
)
from app.main_window import MainWindow
from app.ui.shortcuts_dialog import ShortcutBookDialog
from tests.test_main_window_events import fill_pass


def _row_for(key: str) -> int:
    return next(index for index, spec in enumerate(SHORTCUT_SPECS) if spec.key == key)


def _capture(
    dialog: ShortcutBookDialog, key: str, qt: Qt.Key, modifiers=Qt.KeyboardModifier.NoModifier
):
    button = dialog.shortcut_button(key)
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert button.is_capturing() is True
    QTest.keyClick(button, qt, modifiers)
    QApplication.processEvents()
    return button


def test_default_bindings_match_specs() -> None:
    assert default_bindings() == DEFAULT_BINDINGS
    assert DEFAULT_BINDINGS["play_pause"] == ("Space",)
    assert DEFAULT_BINDINGS["jump_forward"] == ("Right",)
    assert DEFAULT_BINDINGS["redo"] == ("Ctrl+Y", "Ctrl+Shift+Z")
    assert len(DEFAULT_BINDINGS) == len(SHORTCUT_SPECS) == 22
    assert validate_shortcut_bindings(DEFAULT_BINDINGS) is None


def test_canonical_and_display_sequence() -> None:
    assert canonical_sequence("ctrl+k") == "Ctrl+K"
    assert canonical_sequence("Right") == "Right"
    assert canonical_sequence("") == ""
    assert canonical_sequence("Ctrl+K+A") == ""
    assert display_sequence("Right") == "→"
    assert display_sequence("Ctrl+Shift+Z") == "Ctrl+Shift+Z"
    assert display_sequence("") == ""


def test_normalize_bindings_falls_back_per_key() -> None:
    normalized = normalize_bindings(
        {
            "save_event": ["ctrl+k", "Ctrl+K"],
            "delete_event": "",
            "new_event": ["Ctrl+N", "Ctrl+Alt+N"],
            "undo": 42,
        }
    )
    assert normalized["save_event"] == ("Ctrl+K",)
    assert normalized["delete_event"] == DEFAULT_BINDINGS["delete_event"]
    assert normalized["new_event"] == ("Ctrl+N", "Ctrl+Alt+N")
    assert normalized["undo"] == DEFAULT_BINDINGS["undo"]
    assert normalize_bindings(None) == DEFAULT_BINDINGS


def test_validate_reports_duplicates_and_conflicts() -> None:
    conflict = default_bindings()
    conflict["delete_event"] = ("Ctrl+S",)
    error = validate_shortcut_bindings(conflict)
    assert error is not None
    assert "Ctrl+S" in error
    assert "Save event" in error
    assert "Delete event" in error

    repeated = default_bindings()
    repeated["redo"] = ("Ctrl+Y", "Ctrl+Y")
    repeated_error = validate_shortcut_bindings(repeated)
    assert repeated_error is not None
    assert "repeated" in repeated_error

    cleared = default_bindings()
    cleared["save_event"] = ()
    assert validate_shortcut_bindings(cleared) is None


def test_load_and_save_shortcut_bindings_roundtrip_and_fallbacks(tmp_path: Path) -> None:
    path = tmp_path / "nested" / "shortcuts.json"
    custom = default_bindings()
    custom["play_pause"] = ("P",)
    custom["save_event"] = ()
    custom["redo"] = ("Ctrl+R",)
    save_shortcut_bindings(path, custom)
    assert path.exists()
    assert not path.with_name("shortcuts.json.tmp").exists()
    payload = json.loads(path.read_text(encoding="utf-8"))
    assert payload["version"] == 1
    assert payload["shortcuts"]["play_pause"] == ["P"]
    assert payload["shortcuts"]["save_event"] == []
    assert load_shortcut_bindings(path) == custom

    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not json", encoding="utf-8")
    assert load_shortcut_bindings(corrupt) == DEFAULT_BINDINGS

    wrong_version = tmp_path / "wrong.json"
    wrong_version.write_text(
        json.dumps({"version": 2, "shortcuts": {"play_pause": ["P"]}}), encoding="utf-8"
    )
    assert load_shortcut_bindings(wrong_version) == DEFAULT_BINDINGS

    conflicting = tmp_path / "conflicting.json"
    conflicting.write_text(
        json.dumps(
            {
                "version": 1,
                "shortcuts": {"play_pause": ["Ctrl+S"], "delete_event": ["Ctrl+S"]},
            }
        ),
        encoding="utf-8",
    )
    assert load_shortcut_bindings(conflicting) == DEFAULT_BINDINGS
    assert load_shortcut_bindings(tmp_path / "missing.json") == DEFAULT_BINDINGS


def test_playback_shortcut_map_uses_canonical_sequences() -> None:
    bindings = default_bindings()
    bindings["play_pause"] = ("p",)
    bindings["jump_forward"] = ("Shift+L",)
    mapping = playback_shortcut_map(bindings)
    assert mapping["P"] == "play_pause"
    assert mapping["Shift+L"] == "jump_forward"
    assert "Space" not in mapping


def test_shortcut_dialog_capture_cancel_clear_conflict_and_reset(qtbot) -> None:
    dialog = ShortcutBookDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()

    button = _capture(dialog, "save_event", Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    assert dialog.bindings["save_event"] == ("Ctrl+K",)
    assert button.text() == "Ctrl+K"
    assert dialog.table.item(_row_for("save_event"), 1).text() == ""

    _capture(dialog, "delete_event", Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
    assert dialog.bindings["delete_event"] == ("Ctrl+K",)
    assert dialog.error_label.text() != ""
    assert "Ctrl+K" in dialog.error_label.text()
    assert dialog.save_button.isEnabled() is False
    emitted: list[object] = []
    dialog.shortcutsSaved.connect(emitted.append)
    dialog.save_button.click()
    QApplication.processEvents()
    assert emitted == []

    dialog.table.selectRow(_row_for("delete_event"))
    QApplication.processEvents()
    dialog.restore_selected_button.click()
    QApplication.processEvents()
    assert dialog.bindings["delete_event"] == ("Ctrl+D",)
    assert dialog.error_label.text() == ""
    assert dialog.save_button.isEnabled() is True

    delete_button = dialog.shortcut_button("delete_event")
    QTest.mouseClick(delete_button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    QTest.keyClick(delete_button, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert delete_button.is_capturing() is False
    assert dialog.bindings["delete_event"] == ("Ctrl+D",)
    assert delete_button.text() == "Ctrl+D"

    _capture(dialog, "delete_event", Qt.Key.Key_Backspace)
    assert dialog.bindings["delete_event"] == ()
    assert dialog.shortcut_button("delete_event").text() == "Unassigned"
    assert dialog.table.item(_row_for("delete_event"), 1).text() == ""

    _capture(dialog, "save_event", Qt.Key.Key_F8)
    assert dialog.bindings["save_event"] == ("F8",)
    dialog.restore_defaults_button.click()
    QApplication.processEvents()
    assert dialog.bindings == default_bindings()
    assert dialog.shortcut_button("save_event").text() == "Ctrl+S"
    assert dialog.shortcut_button("delete_event").text() == "Ctrl+D"
    assert "Defaults restored" in dialog.status_label.text()


def test_shortcut_dialog_ignores_modifier_only_and_autorepeat(qtbot) -> None:
    dialog = ShortcutBookDialog()
    qtbot.addWidget(dialog)
    dialog.show()
    QApplication.processEvents()
    button = dialog.shortcut_button("play_pause")
    QTest.mouseClick(button, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    QTest.keyPress(button, Qt.Key.Key_Control)
    QTest.keyRelease(button, Qt.Key.Key_Control)
    QApplication.processEvents()
    assert button.is_capturing() is True
    assert dialog.bindings["play_pause"] == ("Space",)
    QTest.keyClick(button, Qt.Key.Key_F9)
    QApplication.processEvents()
    assert button.is_capturing() is False
    assert dialog.bindings["play_pause"] == ("F9",)


def test_shortcut_dialog_save_applies_persists_and_rebinds_action(qtbot, tmp_path: Path) -> None:
    shortcuts_path = tmp_path / "shortcuts.json"
    window = MainWindow(shortcuts_path=shortcuts_path)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    try:
        window.shortcuts_action.trigger()
        QApplication.processEvents()
        dialog = window.shortcut_dialog
        assert dialog is not None
        _capture(dialog, "save_event", Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        dialog.save_button.click()
        QApplication.processEvents()
        assert window.save_event_action.shortcut().toString() == "Ctrl+K"
        assert "Ctrl+K" in window.save_event_action.toolTip()
        assert window.shortcut_bindings["save_event"] == ("Ctrl+K",)
        assert shortcuts_path.exists()
        saved = json.loads(shortcuts_path.read_text(encoding="utf-8"))
        assert saved["shortcuts"]["save_event"] == ["Ctrl+K"]
        assert "Keyboard shortcuts saved." in window.statusBar().currentMessage()
        dialog.close()
        QApplication.processEvents()
        qtbot.waitUntil(lambda: window.shortcut_dialog is None, timeout=3000)

        window.new_project_path(tmp_path / "shortcuts.sqlite", project_name="Shortcuts")
        qtbot.waitUntil(lambda: window.event_service is not None, timeout=5000)
        window.activateWindow()
        window.new_event_action.trigger()
        QApplication.processEvents()
        editor = window.event_editor
        fill_pass(editor, score=0)
        from_edit = editor.field_widget("from")
        assert isinstance(from_edit, QLineEdit)
        from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        QApplication.processEvents()
        QTest.keyClick(from_edit, Qt.Key.Key_S, Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        assert window.event_service.event_count() == 0
        from_edit.setFocus(Qt.FocusReason.OtherFocusReason)
        QApplication.processEvents()
        QTest.keyClick(from_edit, Qt.Key.Key_K, Qt.KeyboardModifier.ControlModifier)
        qtbot.waitUntil(
            lambda: (
                window.event_runner.pending_count() == 0
                and window.event_service is not None
                and window.event_service.event_count() == 1
            ),
            timeout=5000,
        )
    finally:
        window.close()
        QApplication.processEvents()

    restored = MainWindow(shortcuts_path=shortcuts_path)
    qtbot.addWidget(restored)
    restored.show()
    QApplication.processEvents()
    try:
        assert restored.save_event_action.shortcut().toString() == "Ctrl+K"
        assert restored.shortcut_bindings["save_event"] == ("Ctrl+K",)
    finally:
        restored.close()
        QApplication.processEvents()


def test_custom_playback_shortcuts_apply_and_old_keys_are_ignored(
    qtbot, synthetic_video: Path, tmp_path: Path
) -> None:
    shortcuts_path = tmp_path / "shortcuts.json"
    bindings = default_bindings()
    bindings["play_pause"] = ("P",)
    bindings["jump_forward"] = ("L",)
    bindings["jump_backward"] = ("H",)
    bindings["previous_frame"] = ("U",)
    bindings["next_frame"] = ("N",)
    save_shortcut_bindings(shortcuts_path, bindings)
    window = MainWindow(shortcuts_path=shortcuts_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_video_path(str(synthetic_video), half=1)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        overlay = window.detection_overlay
        window.activateWindow()
        overlay.setFocus(Qt.FocusReason.OtherFocusReason)
        QApplication.processEvents()

        QTest.keyClick(overlay, Qt.Key.Key_Space)
        QApplication.processEvents()
        assert window.controller.playing is False
        QTest.keyClick(overlay, Qt.Key.Key_Right)
        QApplication.processEvents()
        assert window.frame_label.text() == "Frame 0"

        QTest.keyClick(overlay, Qt.Key.Key_P)
        qtbot.waitUntil(
            lambda: window.controller.playing and window.play_button.text() == "Pause",
            timeout=5000,
        )
        QTest.keyClick(overlay, Qt.Key.Key_P)
        qtbot.waitUntil(
            lambda: not window.controller.playing and window.play_button.text() == "Play",
            timeout=5000,
        )

        window.controller.seek_to_frame(0)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        window.activateWindow()
        overlay.setFocus(Qt.FocusReason.OtherFocusReason)
        QApplication.processEvents()
        QTest.keyClick(overlay, Qt.Key.Key_L)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 30", timeout=5000)
        QTest.keyClick(overlay, Qt.Key.Key_H)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
        QTest.keyClick(overlay, Qt.Key.Key_N)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 1", timeout=5000)
        QTest.keyClick(overlay, Qt.Key.Key_U)
        qtbot.waitUntil(lambda: window.frame_label.text() == "Frame 0", timeout=5000)
    finally:
        window.close()
        QApplication.processEvents()


def test_unassigned_action_shortcut_has_no_binding(qtbot, tmp_path: Path) -> None:
    shortcuts_path = tmp_path / "shortcuts.json"
    bindings = default_bindings()
    bindings["save_event"] = ()
    save_shortcut_bindings(shortcuts_path, bindings)
    window = MainWindow(shortcuts_path=shortcuts_path)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()
    try:
        assert window.save_event_action.shortcuts() == []
        assert "unassigned" in window.save_event_action.toolTip()
        window.shortcuts_action.trigger()
        QApplication.processEvents()
        dialog = window.shortcut_dialog
        assert dialog is not None
        assert dialog.shortcut_button("save_event").text() == "Unassigned"
    finally:
        window.close()
        QApplication.processEvents()
