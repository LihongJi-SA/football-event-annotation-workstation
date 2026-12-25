from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest
from PySide6.QtCore import QPoint, QPointF, Qt
from PySide6.QtGui import QWheelEvent
from PySide6.QtWidgets import QApplication

from app.annotation.event_service import EventService
from app.core.paths import CONFIG_DIR
from app.main_window import MainWindow
from app.project_config import (
    editable_config_path,
    find_project_config,
    load_editable_config,
    save_project_config,
)
from tests.test_main_window_events import open_project, wait_idle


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


def write_sample_config(root: Path) -> Path:
    config_path = root / "data" / "config.json"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    data = {
        "root": "E:/cc_data/C组/sample",
        "team_names": {"1": "阿坝", "2": "广元"},
        "formation": {
            "_hint": ["keep this hint"],
            "1": {"1": "GK", "26": "RB"},
            "2": {"30": "GK", "76": "LB"},
        },
        "language": 1,
        "report": {"_hint": ["keep"], "match_time": "2027年2月27日 14:30"},
        "shot_clips": {
            "_hint": ["keep"],
            "first_half": {"offset_seconds": 0.0},
            "second_half": {"offset_seconds": -3.0},
            "clip_seconds": 5.0,
        },
        "xthreat": {"pitch_tiles": {"x": 16, "y": 12}},
    }
    config_path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return config_path


def make_structured_root(tmp_path: Path) -> tuple[Path, Path]:
    root = tmp_path / "match"
    (root / "input" / "events").mkdir(parents=True)
    (root / "data").mkdir(parents=True)
    (root / "output").mkdir(parents=True)
    db_path = root / "data" / "project.sqlite"
    EventService.open(db_path, project_name="Match")
    return root, db_path


def test_project_config_round_trip_preserves_unknown_sections(tmp_path: Path) -> None:
    root, _ = make_structured_root(tmp_path)
    config_path = write_sample_config(root)
    path, data = load_editable_config(root)
    assert path == config_path
    data["team_names"]["1"] = "主队"
    data["formation"]["1"]["9"] = "CF"
    saved = save_project_config(config_path, data)
    assert Path(saved) == config_path
    reloaded = json.loads(config_path.read_text(encoding="utf-8"))
    assert reloaded["team_names"]["1"] == "主队"
    assert reloaded["team_names"]["2"] == "广元"
    assert reloaded["formation"]["1"]["9"] == "CF"
    assert reloaded["formation"]["_hint"] == ["keep this hint"]
    assert reloaded["shot_clips"]["_hint"] == ["keep"]
    assert reloaded["xthreat"] == {"pitch_tiles": {"x": 16, "y": 12}}
    assert list(config_path.parent.glob("*.tmp")) == []


def test_editable_config_path_defaults_for_flat_and_structured(tmp_path: Path) -> None:
    flat = tmp_path / "flat"
    flat.mkdir()
    assert editable_config_path(flat) == flat / "config.json"
    structured, _ = make_structured_root(tmp_path)
    assert editable_config_path(structured) == structured / "data" / "config.json"
    canonical_config = structured / "data" / "config.json"
    canonical_config.write_text('{"team_names": {"1": "Canonical"}}', encoding="utf-8")
    legacy_config = structured / "input" / "config.json"
    legacy_config.write_text('{"team_names": {"1": "Legacy"}}', encoding="utf-8")
    assert editable_config_path(structured) == canonical_config
    assert find_project_config(structured)[0] == canonical_config
    canonical_config.unlink()
    assert editable_config_path(structured) == legacy_config
    assert find_project_config(structured)[0] == legacy_config


def test_config_dialog_edits_and_saves_config_json(
    qtbot, app_window: MainWindow, tmp_path: Path
) -> None:
    window = app_window
    assert window.config_action.isEnabled() is False
    root, db_path = make_structured_root(tmp_path)
    config_path = write_sample_config(root)
    open_project(qtbot, window, db_path, "Match")
    wait_idle(qtbot, window, lambda: window.event_service is not None)
    assert window.config_action.isEnabled() is True

    window.config_action.trigger()
    dialog = window.config_dialog
    assert dialog is not None
    qtbot.waitUntil(lambda: dialog.save_button.isEnabled(), timeout=5000)
    assert dialog.config_path == config_path
    assert dialog.team_name_edits["1"].text() == "阿坝"
    assert dialog.team_name_edits["2"].text() == "广元"
    assert dialog.language_combo.currentData() == 1
    assert dialog.match_time_edit.text() == "2027年2月27日 14:30"
    assert dialog.offset_edits["first_half"].text() == "0.0"
    assert dialog.offset_edits["second_half"].text() == "-3.0"
    placeholder = dialog.offset_edits["first_half"].placeholderText()
    tooltip = dialog.offset_edits["first_half"].toolTip()
    assert "Signed seconds" in placeholder and "11" in placeholder and "-11" in placeholder
    assert "offset_seconds" in tooltip and "-11" in tooltip
    assert dialog.formation_rows("1") == [("1", "GK"), ("26", "RB")]
    assert dialog.formation_rows("2") == [("30", "GK"), ("76", "LB")]
    header = dialog.formation_tables["1"]
    assert [header.horizontalHeaderItem(i).text() for i in range(2)] == ["Player", "Pos"]
    assert header.columnCount() == 2
    pos_combo = dialog.formation_tables["1"].cellWidget(0, 1)
    pos_text = pos_combo.currentText()
    center = QPointF(pos_combo.rect().center())
    wheel = QWheelEvent(
        center,
        QPointF(pos_combo.mapToGlobal(pos_combo.rect().center())),
        QPoint(0, 0),
        QPoint(0, -120),
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
        Qt.ScrollPhase.NoScrollPhase,
        False,
    )
    QApplication.sendEvent(pos_combo, wheel)
    assert pos_combo.currentText() == pos_text
    pos_items = [pos_combo.itemText(i) for i in range(pos_combo.count())]
    assert pos_combo.count() == 26
    for code in ("LCM", "RCM", "RF", "LF"):
        assert code in pos_items
    assert "Role" not in [
        header.horizontalHeaderItem(i).text() for i in range(header.columnCount())
    ]

    dialog.offset_edits["first_half"].setText("not-a-number")
    dialog.save_button.click()
    assert "offset_seconds" in dialog.error_label.text()
    assert dialog.isVisible() is True
    dialog.offset_edits["first_half"].setText("3.5")

    dialog.add_formation_row("1", player_id="1", pos="CF")
    dialog.save_button.click()
    assert "duplicate player number 1" in dialog.error_label.text()
    dialog.formation_tables["1"].removeRow(dialog.formation_tables["1"].rowCount() - 1)
    dialog.add_formation_row("1", player_id="9", pos="CF")
    assert dialog.formation_rows("1")[-1] == ("9", "CF")
    dialog.add_formation_row("1", player_id="8")
    dialog.save_button.click()
    assert "position is required" in dialog.error_label.text()
    dialog.formation_tables["1"].removeRow(dialog.formation_tables["1"].rowCount() - 1)

    dialog.team_name_edits["1"].setText("主队")
    language_index = dialog.language_combo.findData(0)
    assert language_index >= 0
    dialog.language_combo.setCurrentIndex(language_index)
    dialog.match_time_edit.setText("2027-02-27 14:30")
    dialog.offset_edits["second_half"].setText("")
    dialog.save_button.click()
    qtbot.waitUntil(lambda: window.config_dialog is None, timeout=5000)
    wait_idle(qtbot, window, lambda: "Saved project config" in window.statusBar().currentMessage())
    assert "Saved project config to config.json" in window.statusBar().currentMessage()

    reloaded = json.loads(config_path.read_text(encoding="utf-8"))
    assert reloaded["team_names"] == {"1": "主队", "2": "广元"}
    assert reloaded["language"] == 0
    assert reloaded["report"]["match_time"] == "2027-02-27 14:30"
    assert reloaded["report"]["_hint"] == ["keep"]
    assert reloaded["formation"]["1"] == {"1": "GK", "26": "RB", "9": "CF"}
    assert reloaded["formation"]["2"] == {"30": "GK", "76": "LB"}
    assert reloaded["formation"]["_hint"] == ["keep this hint"]
    assert reloaded["shot_clips"]["first_half"]["offset_seconds"] == 3.5
    assert reloaded["shot_clips"]["second_half"]["offset_seconds"] == ""
    assert reloaded["shot_clips"]["clip_seconds"] == 5.0
    assert reloaded["xthreat"] == {"pitch_tiles": {"x": 16, "y": 12}}
    assert list(config_path.parent.glob("*.tmp")) == []
