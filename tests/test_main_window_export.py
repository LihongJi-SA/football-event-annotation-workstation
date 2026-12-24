from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6.QtWidgets import QApplication

from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from tests.test_main_window_events import open_project, wait_idle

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


def import_two_events(qtbot, window: MainWindow, tmp_path: Path) -> Path:
    csv_path = tmp_path / "events.csv"
    csv_path.write_bytes(
        (HEADER + "1,15.2,2,7,17.5,34.9,11,40.5,22.1,pass,\r\n1,45,1,9,105,0,,,,shot,1\r\n").encode(
            "utf-8"
        )
    )
    service = window.event_service
    assert service is not None
    window.import_events_csv_path(csv_path)
    wait_idle(qtbot, window, lambda: service.event_count() == 2)
    return csv_path


def test_export_json_action_writes_schema_preserving_json(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.export_json_action.isEnabled() is False
    assert window.check_project_action.isEnabled() is False

    open_project(qtbot, window, tmp_path / "export_ui.sqlite", "Export UI")
    service = window.event_service
    assert service is not None
    assert window.export_json_action.isEnabled() is True
    assert window.check_project_action.isEnabled() is True

    empty_out = tmp_path / "empty.json"
    window.export_events_json_path(empty_out)
    QApplication.processEvents()
    assert "No events to export" in window.statusBar().currentMessage()
    assert not empty_out.exists()

    import_two_events(qtbot, window, tmp_path)
    export_path = tmp_path / "exported.json"
    window.export_events_json_path(export_path)
    wait_idle(
        qtbot,
        window,
        lambda: (
            export_path.exists()
            and "Exported 2 event(s) to exported.json." in window.statusBar().currentMessage()
        ),
    )
    document = json.loads(export_path.read_text(encoding="utf-8"))
    assert document["event_count"] == 2
    assert document["schema_version"] == service.schema.schema_version
    first, second = document["events"]
    assert first["event"] == "pass" and first["from"] == 7 and first["to"] == 11
    assert first["time"] == "15:20"
    assert first["template_snapshot"] is not None
    assert second["event"] == "shot" and second["score"] == 1

    with service.database.connect() as connection:
        connection.execute(
            "UPDATE events SET event_type = 'corner', score = 1 WHERE event_type = 'pass'"
        )
    failed_out = tmp_path / "failed.json"
    window.export_events_json_path(failed_out)
    wait_idle(
        qtbot,
        window,
        lambda: "Export failed" in window.statusBar().currentMessage(),
    )
    assert "only applies to" in window.statusBar().currentMessage()
    assert not failed_out.exists()
    assert not failed_out.with_name("failed.json.tmp").exists()


def test_check_project_action_reports_passed_and_failed_checks(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    window.show_integrity_dialogs = False
    open_project(qtbot, window, tmp_path / "check.sqlite", "Check UI")
    service = window.event_service
    assert service is not None
    import_two_events(qtbot, window, tmp_path)

    window.check_project_action.trigger()
    wait_idle(qtbot, window, lambda: window.last_integrity_report is not None)
    report = window.last_integrity_report
    assert report is not None and report.ok is True
    assert "Project check: All integrity checks passed." in window.statusBar().currentMessage()

    with service.database.connect() as connection:
        connection.execute(
            "UPDATE events SET event_type = 'corner', score = 1 WHERE event_type = 'pass'"
        )
    window.check_project_action.trigger()
    wait_idle(
        qtbot,
        window,
        lambda: window.last_integrity_report is not None and not window.last_integrity_report.ok,
    )
    failed = window.last_integrity_report
    assert failed is not None and failed.ok is False
    assert "integrity problem(s) found." in window.statusBar().currentMessage()
    assert any("only applies to" in issue for issue in failed.issues)
