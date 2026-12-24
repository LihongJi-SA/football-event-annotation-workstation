from __future__ import annotations

import shutil
import threading
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.main_window import DEFAULT_AUTOSAVE_INTERVAL_MINUTES, MainWindow
from tests.test_main_window_events import (
    fill_pass,
    open_project,
    wait_for_saved_event,
    wait_idle,
)

LEGACY_HEADER = "half,frame,time,team,from,from_x,from_y,to ,to_x,to_y,event,score\r\n"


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


def save_one_pass(qtbot, window: MainWindow) -> None:
    editor = window.event_editor
    fill_pass(editor, half=1, time="00:15", team=2, from_player="7", x="12.5", y="30")
    editor.save_button.click()
    wait_for_saved_event(qtbot, window, expect_count=1)


def test_autosave_defaults_timer_and_toolbar_action(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.autosave_action.isEnabled() is False
    assert window.autosave_settings() == (True, DEFAULT_AUTOSAVE_INTERVAL_MINUTES)
    assert window._autosave_timer.isActive() is False
    db_path = tmp_path / "project" / "match.sqlite"
    db_path.parent.mkdir()
    open_project(qtbot, window, db_path, "Match")
    assert window.autosave_action.isEnabled() is True
    assert window.autosave_settings() == (True, 5)
    assert window._autosave_timer.isActive() is True
    assert window._autosave_timer.interval() == 5 * 60 * 1000
    expected = db_path.parent / "Match-events-autosave.csv"
    assert window.autosave_output_path() == expected
    assert "every 5 min" in window.autosave_action.toolTip()
    assert window._safe_project_filename('A/B:C*?"<>|') == "A_B_C______"


def test_autosave_dialog_controls_and_apply(qtbot, app_window: MainWindow, tmp_path: Path) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "dialog.sqlite", "Dialog Match")
    window.open_autosave_dialog()
    dialog = window._autosave_dialog
    assert dialog is not None
    assert dialog.isVisible() is True
    assert dialog.enabled_checkbox.isChecked() is True
    assert dialog.interval_spin.value() == 5
    assert dialog.interval_spin.suffix() == " min"
    assert dialog.interval_spin.minimum() == 1
    assert dialog.interval_spin.maximum() == 1440
    assert "Dialog Match-events-autosave.csv" in dialog.output_label.text()
    dialog.interval_spin.setValue(0)
    assert dialog.interval_spin.value() == 1
    dialog.interval_spin.setValue(99999)
    assert dialog.interval_spin.value() == 1440
    dialog.interval_spin.setValue(7)
    dialog.enabled_checkbox.setChecked(False)
    assert dialog.interval_spin.isEnabled() is False
    dialog.save_button.click()
    QApplication.processEvents()
    assert dialog.isVisible() is False
    assert window._autosave_dialog is None
    assert window.autosave_settings() == (False, 7)
    assert window._autosave_timer.isActive() is False
    assert "off" in window.autosave_action.toolTip()
    window.apply_autosave_settings(True, 1)
    assert window._autosave_timer.isActive() is True
    assert window._autosave_timer.interval() == 60 * 1000
    window.flush_workspace_state()


def test_autosave_settings_persist_in_workspace_state_and_restore(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "persist.sqlite"
    first = MainWindow(templates_path=templates_path)
    qtbot.addWidget(first)
    first.show()
    try:
        open_project(qtbot, first, db_path, "Persist")
        first.apply_autosave_settings(True, 12)
        wait_idle(qtbot, first)
        first.flush_workspace_state()
        wait_idle(qtbot, first)
        state = first.event_service.workspace_state()
        assert state["autosave_enabled"] is True
        assert state["autosave_interval_minutes"] == 12
    finally:
        first.close()
        QApplication.processEvents()

    reopened = MainWindow(templates_path=templates_path)
    qtbot.addWidget(reopened)
    reopened.show()
    try:
        reopened.open_project_path(db_path)
        wait_idle(qtbot, reopened, lambda: reopened.event_service is not None)
        assert reopened.autosave_settings() == (True, 12)
        assert reopened._autosave_timer.isActive() is True
        assert reopened._autosave_timer.interval() == 12 * 60 * 1000
        reopened.apply_autosave_settings(False, 3)
        wait_idle(qtbot, reopened)
        reopened.flush_workspace_state()
        wait_idle(qtbot, reopened)
    finally:
        reopened.close()
        QApplication.processEvents()

    disabled = MainWindow(templates_path=templates_path)
    qtbot.addWidget(disabled)
    disabled.show()
    try:
        disabled.open_project_path(db_path)
        wait_idle(qtbot, disabled, lambda: disabled.event_service is not None)
        assert disabled.autosave_settings() == (False, 3)
        assert disabled._autosave_timer.isActive() is False
    finally:
        disabled.close()
        QApplication.processEvents()


def test_malformed_autosave_workspace_settings_fall_back_to_defaults(
    qtbot, templates_path: Path, tmp_path: Path
) -> None:
    db_path = tmp_path / "malformed_autosave.sqlite"
    service = EventService.open(db_path, project_name="Malformed")
    service.save_project_state(
        {
            "version": 1,
            "autosave_enabled": "yes",
            "autosave_interval_minutes": 0,
        }
    )
    window = MainWindow(templates_path=templates_path)
    qtbot.addWidget(window)
    window.show()
    try:
        window.open_project_path(db_path)
        wait_idle(qtbot, window, lambda: window.event_service is not None)
        assert window.autosave_settings() == (True, 5)
        assert window._autosave_timer.isActive() is True
        assert window._autosave_timer.interval() == 5 * 60 * 1000
        assert window.workspace_warnings == ()
    finally:
        window.close()
        QApplication.processEvents()


def test_autosave_exports_legacy_csv_off_gui_thread(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "export.sqlite", "Export Match")
    save_one_pass(qtbot, window)
    service = window.event_service
    assert service is not None
    original = service.export_csv
    captured: dict[str, object] = {}

    def tracking_export(path, profile_name="legacy"):
        captured["thread"] = threading.get_ident()
        captured["path"] = Path(path)
        captured["profile"] = profile_name
        return original(path, profile_name=profile_name)

    monkeypatch.setattr(service, "export_csv", tracking_export)
    window.open_autosave_dialog()
    assert window.run_autosave_now() is True
    wait_idle(qtbot, window)
    output = window.autosave_output_path()
    assert output is not None
    assert output == tmp_path / "Export Match-events-autosave.csv"
    assert output.is_file()
    raw = output.read_bytes()
    assert raw.startswith(LEGACY_HEADER.encode("utf-8"))
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("1,,0.15,2,7,12.5,30,")
    assert captured["profile"] == "legacy"
    assert captured["path"] == output
    assert captured["thread"] != threading.get_ident()
    assert "Auto-saved 1 event(s) to Export Match-events-autosave.csv." in (
        window.statusBar().currentMessage()
    )
    assert "Last auto-save:" in window._autosave_last_status
    dialog = window._autosave_dialog
    assert dialog is not None
    assert "Last auto-save:" in dialog.last_status_label.text()


def test_events_csv_save_action_uses_autosave_target_even_when_disabled(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "save.sqlite", "Save Match")
    window.apply_autosave_settings(False, 5)
    assert window.save_events_action.isEnabled() is True
    assert window.save_events_action.text() == "Save"
    assert window.save_events_csv_now() is False
    assert "No events to save." in window.statusBar().currentMessage()
    output = window.autosave_output_path()
    assert output == tmp_path / "Save Match-events-autosave.csv"
    assert output is not None and output.exists() is False

    save_one_pass(qtbot, window)
    service = window.event_service
    assert service is not None
    original = service.export_csv
    captured: dict[str, object] = {}

    def tracking_export(path, profile_name="legacy"):
        captured["thread"] = threading.get_ident()
        captured["path"] = Path(path)
        captured["profile"] = profile_name
        return original(path, profile_name=profile_name)

    monkeypatch.setattr(service, "export_csv", tracking_export)
    window.save_events_action.trigger()
    wait_idle(
        qtbot,
        window,
        lambda: (
            "Saved 1 event(s) to Save Match-events-autosave.csv."
            in window.statusBar().currentMessage()
        ),
    )
    assert output.is_file()
    raw = output.read_bytes()
    assert raw.startswith(LEGACY_HEADER.encode("utf-8"))
    assert b"Count" not in raw.splitlines()[0]
    lines = raw.decode("utf-8").splitlines()
    assert len(lines) == 2
    assert lines[1].startswith("1,,0.15,2,7,12.5,30,")
    assert captured["profile"] == "legacy"
    assert captured["path"] == output
    assert captured["thread"] != threading.get_ident()
    assert window._autosave_in_flight is False


def test_events_csv_save_action_failure_reports_status(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "save-failure.sqlite", "Save Failure")
    save_one_pass(qtbot, window)
    service = window.event_service
    assert service is not None

    def failing_export(_path, profile_name="legacy"):
        raise RuntimeError("disk full")

    monkeypatch.setattr(service, "export_csv", failing_export)
    assert window.save_events_csv_now() is True
    wait_idle(
        qtbot,
        window,
        lambda: "Save failed: disk full" in window.statusBar().currentMessage(),
    )
    assert window._autosave_in_flight is False
    output = window.autosave_output_path()
    assert output is not None and output.exists() is False


def test_autosave_skips_empty_disabled_and_inflight_projects(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "empty.sqlite", "Empty")
    assert window.run_autosave_now() is False
    output = window.autosave_output_path()
    assert output is not None
    assert output.exists() is False
    window.apply_autosave_settings(False, 5)
    assert window.run_autosave_now() is False

    window.apply_autosave_settings(True, 5)
    save_one_pass(qtbot, window)
    service = window.event_service
    assert service is not None
    original = service.export_csv
    started = threading.Event()
    release = threading.Event()

    def blocking_export(path, profile_name="legacy"):
        started.set()
        release.wait(3.0)
        return original(path, profile_name=profile_name)

    monkeypatch.setattr(service, "export_csv", blocking_export)
    assert window.run_autosave_now() is True
    assert started.wait(2.0)
    assert window.run_autosave_now() is False
    release.set()
    wait_idle(qtbot, window)
    assert window._autosave_in_flight is False


def test_autosave_failure_updates_status_and_dialog(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "failure.sqlite", "Failure")
    save_one_pass(qtbot, window)
    service = window.event_service
    assert service is not None

    def failing_export(_path, profile_name="legacy"):
        raise RuntimeError("disk full")

    monkeypatch.setattr(service, "export_csv", failing_export)
    window.open_autosave_dialog()
    assert window.run_autosave_now() is True
    wait_idle(qtbot, window)
    assert window._autosave_in_flight is False
    assert "Auto-save failed: disk full" in window.statusBar().currentMessage()
    assert "Last auto-save failed: disk full" in window._autosave_last_status
    dialog = window._autosave_dialog
    assert dialog is not None
    assert "Last auto-save failed: disk full" in dialog.last_status_label.text()
    assert window.autosave_output_path().exists() is False


def test_autosave_timer_timeout_runs_background_export(
    qtbot, app_window: MainWindow, tmp_path: Path, monkeypatch
) -> None:
    window = app_window
    open_project(qtbot, window, tmp_path / "timer.sqlite", "Timer")
    save_one_pass(qtbot, window)
    calls: list[object] = []
    service = window.event_service
    assert service is not None
    original = service.export_csv

    def counting_export(path, profile_name="legacy"):
        calls.append(Path(path))
        return original(path, profile_name=profile_name)

    monkeypatch.setattr(service, "export_csv", counting_export)
    window._on_autosave_timeout()
    wait_idle(qtbot, window)
    output = window.autosave_output_path()
    assert calls == [output]
    assert output is not None and output.is_file()
